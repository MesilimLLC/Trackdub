"""Private dev evaluation on short, synchronized 25 fps MP4s. No enrollment or reference input."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import onnxruntime as ort


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def session(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Unexpected model fingerprint: {path.name}")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])


def square(frame, cx, cy, side, size):
    # Bilinear sampling at pixel centers. Coordinates are in decoded display pixels.
    h, w = frame.shape[:2]
    axis = ((np.arange(size, dtype=np.float32) + .5) / size - .5) * side
    x, y = np.clip(cx + axis, 0, w - 1), np.clip(cy + axis, 0, h - 1)
    ix, iy = x.astype(int), y.astype(int)
    dx, dy = (x - ix).astype('f')[None, :, None], (y - iy).astype('f')[:, None, None]

    def line(row):
        return (frame[row[:, None], ix] * (1 - dx) +
                frame[row[:, None], np.minimum(ix + 1, w - 1)] * dx)

    return line(iy) * (1 - dy) + line(np.minimum(iy + 1, h - 1)) * dy


def nearby(a, b):
    return (np.linalg.norm(a[:2] - b[:2]) < .42 * min(a[2], b[2])
            and max(a[2], b[2]) < 1.7 * min(a[2], b[2]))


def detect(frame, detector):
    height, width = frame.shape[:2]
    side = min(width, height)
    # Overlap the search windows so faces on a window edge have a centered view.
    def starts(length):
        return np.linspace(0, length - side, 1 + int(np.ceil((length - side) / (.65 * side))))

    boxes = []
    for y in starts(height):
        for x in starts(width):
            pixels = square(frame, x + side / 2, y + side / 2, side, 192)
            reg, logits = detector.run(["reshaped_regressor_face_4", "reshaped_classifier_face_4"],
                                       {"input": (pixels / 127.5 - 1)[None]})
            for index in np.flatnonzero(logits.ravel() > 0):
                r = reg[0, index]
                cx = x + (4 * (index % 48) + 2 + r[0]) * side / 192
                cy = y + (4 * (index // 48) + 2 + r[1]) * side / 192
                extent = max(r[2], r[3]) * side / 192
                if extent >= 18:
                    boxes.append(np.array([cx, cy, extent, logits.ravel()[index]]))
    found = []
    for box in sorted(boxes, key=lambda b: -b[3]):
        if not any(nearby(box, other) for other in found):
            found.append(box)
    return sorted(found, key=lambda b: b[0])


def mouth(frame, box, mesh):
    cx, cy, extent = box[:3]
    side = 1.5 * extent
    pixels = square(frame, cx, cy, side, 256)
    coords, presence = mesh.run(["Identity", "Identity_1"], {"input_12": (pixels / 255)[None]})
    if not presence.item() > 0:
        return None
    lm = (coords.reshape(-1, 3)[:, :2] / 256 - .5) * side + [cx, cy]
    x, y = (lm[61] + lm[291]) / 2
    width = abs(lm[291, 0] - lm[61, 0])
    size = round(2.2 * width)
    h, w = frame.shape[:2]
    if size < 16 or min(x, y, w - x, h - y) <= size / 2:
        return None
    image = square(frame, x, y, size, 96)
    gray = np.rint(image @ np.array([.299, .587, .114], dtype='f')).astype('uint8')
    opening = float(np.linalg.norm(lm[13] - lm[14]) / width)
    return gray, opening


def frames(path):
    metadata = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height:frame=best_effort_timestamp_time", "-of", "json", str(path)]))
    stream = metadata["streams"][0]
    width, height = stream["width"], stream["height"]
    timestamps = [float(t["best_effort_timestamp_time"]) for t in metadata["frames"]]
    if not 1 <= len(timestamps) <= 750 or any(abs(t - i / 25) > .0001 for i, t in enumerate(timestamps)):
        raise ValueError("Expected a zero-origin 25 fps control up to 30 seconds")
    with subprocess.Popen(["ffmpeg", "-v", "error", "-nostdin", "-noautorotate", "-i", str(path),
                           "-map", "0:v:0", "-fps_mode", "passthrough", "-pix_fmt", "rgb24",
                           "-f", "rawvideo", "-"], stdout=subprocess.PIPE) as proc:
        frame_bytes = width * height * 3
        for index in range(len(timestamps)):
            data = proc.stdout.read(frame_bytes)
            if len(data) != frame_bytes:
                status = proc.wait()
                raise ValueError(f"Truncated RGB frame {index}: got {len(data)} of {frame_bytes} bytes "
                                 f"(ffmpeg exit {status})")
            yield np.frombuffer(data, np.uint8).reshape(height, width, 3)
        if proc.stdout.read(1) or proc.wait():
            raise ValueError("Frame count or decoder failure")


def analyze(path, output, detector, mesh):
    output.mkdir(parents=True, exist_ok=False)
    tracks = []
    previous = []
    for i, frame in enumerate(frames(path)):
        boxes = detect(frame, detector)
        current = []
        for box in boxes:
            matches = [(b, k) for b, k in previous if nearby(b, box)]
            if len(matches) == 1 and sum(nearby(matches[0][0], b) for b in boxes) == 1:
                index = matches[0][1]
            else:
                index = len(tracks)
                tracks.append(dict(start=i, boxes=[], apertures=[], crops=[]))
            current.append((box, index))
            info = tracks[index]
            info["boxes"].append(box[:3].tolist())
            sample = mouth(frame, box, mesh)
            if sample is not None:
                crop, aperture = sample
                info["apertures"].append(aperture)
                info["crops"].append(crop)
        previous = current
    count = i + 1
    for k, info in enumerate(tracks):
        crops = info.pop("crops")
        if len(crops) == len(info['boxes']) and len(crops) >= 50:
            file = output / f"track-{k}.npy"
            np.save(file, np.stack(crops), allow_pickle=False)
            info["sha256"] = digest(file)
        else:
            info["skip"] = "incomplete mouth evidence or less than two seconds"
    evidence = dict(videoSha256=digest(path), frames=count, width=frame.shape[1], tracks=tracks)
    (output / "tracks.json").write_text(json.dumps(evidence, indent=2), encoding="utf-8")
    print(path.name, [(k, len(t["boxes"]), len(t["apertures"])) for k, t in enumerate(tracks)
                      if len(t["boxes"]) >= 5], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("videos", type=Path, nargs="+")
    args = parser.parse_args()
    detector = session(args.models / "blaze-face-full-range/blaze_face_full_range.onnx",
                       "494c597f51002a1ccbdc3571cc3d02a60fea914a7ad8abf6968e31768adf422a")
    mesh = session(args.models / "face-landmarks-detector/face_landmarks_detector.onnx",
                   "7d6e82dee82a1dca5fbddb282b3cc74571833a530de317fc22ae325c3358beeb")
    for path in args.videos:
        analyze(path, args.output / path.stem, detector, mesh)


if __name__ == "__main__":
    main()
