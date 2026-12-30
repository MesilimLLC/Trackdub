"""Extract anonymous, review-only candidates from automatically measured mouth tracks."""
import argparse
import json
from pathlib import Path
import subprocess
import wave

import numpy as np

from automatic_av import digest, session


def extract(model, audio, crops):
    if len(crops) * 640 != len(audio) or len(crops) < 50 or crops.shape[1:] != (96, 96):
        raise ValueError("Invalid 25 fps mouth and 16 kHz audio alignment")
    if not np.isfinite(audio).all() or np.max(np.abs(audio)) < 1e-6:
        raise ValueError("Missing usable audio")
    audio = audio / np.max(np.abs(audio))
    u = np.clip((np.arange(112) + .5) * 96 / 112 - .5, 0, 95)
    lo = u.astype(int)
    hi = np.minimum(95, lo + 1)
    t = (u - lo).astype("f")
    a = crops[:, :, lo] * (1 - t) + crops[:, :, hi] * t
    a = a[:, lo, :] * (1 - t[:, None]) + a[:, hi, :] * t[:, None]
    a = (a / 255 - .4161) / .1688
    output = np.zeros_like(audio)
    for start in range(0, len(audio), 32000):
        clip = audio[start:start + 48000]
        frames = a[start // 640:start // 640 + 75]
        # Padding is confined to the model context beyond the observed interval.
        target = model.run(["target"], {
            "mix": np.pad(clip, (0, 48000 - len(clip)))[None],
            "mouth": np.pad(frames, ((0, 75 - len(frames)), (0, 0), (0, 0)), mode="edge")[None],
        })[0].reshape(48000)[:len(clip)]
        if not np.isfinite(target).all():
            raise ValueError("Invalid extraction")
        if start:
            ramp = np.arange(1, 16001) / 16001
            target[:16000] = target[:16000] * ramp + output[start:start + 16000] * (1 - ramp)
        output[start:start + len(clip)] = target
        if start + len(clip) == len(audio):
            break
    return output


def process(model, path, directory, output, partial_only=False):
    evidence = json.loads((directory / "tracks.json").read_text(encoding="utf-8"))
    if digest(path) != evidence["videoSha256"]:
        raise ValueError("Wrong media")
    count = evidence["frames"]
    audio = np.frombuffer(subprocess.check_output([
        "ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-vn", "-ar", "16000",
        "-ac", "1", "-f", "f32le", "-"]), np.float32)[:count * 640]
    if len(audio) != count * 640:
        raise ValueError("Audio is shorter than the video")
    output.mkdir(parents=True, exist_ok=False)
    np.save(output / "mixture.npy", audio)
    for index, track in enumerate(evidence["tracks"]):
        if "sha256" not in track:
            continue
        if partial_only and len(track["boxes"]) == count:
            continue
        stem = f"track-{index}"
        source = directory / (stem + ".npy")
        if digest(source) != track["sha256"]:
            raise ValueError("Changed crops")
        frames = np.load(source, allow_pickle=False)
        start = track["start"] * 640
        end = start + len(frames) * 640
        if len(frames) != len(track["boxes"]) or start < 0 or end > len(audio):
            raise ValueError("Invalid observation range")
        target = extract(model, audio[start:end], frames)
        peak = np.max(np.abs(target))
        if peak < 1e-8:
            raise ValueError("Silent candidate")
        np.save(output / (stem + ".npy"), target)
        with wave.open(str(output / (stem + ".wav")), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", ""))
            stream.writeframes((target * (29000 / peak)).astype("<i2").tobytes())
        print(path.name, stem, start / 16000, end / 16000, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial-only", action="store_true")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("videos", type=Path, nargs="+")
    args = parser.parse_args()
    model = session(args.model, "426e6fb5521869b9b2c16119f535ce7bff1280435099db8e5aacea6494d6e873")
    print("Session", model.get_providers(), flush=True)
    for video in args.videos:
        process(model, video, args.tracks / video.stem, args.output / video.stem, args.partial_only)


if __name__ == "__main__":
    main()
