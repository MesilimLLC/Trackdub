"""Build private synchronized video controls for the overlap-rescue spike.

Each source is a verified original video with its own exact audio interval.
A failed or ambiguous face crop is blocked, never filled with synthetic frames.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run(argv):
    subprocess.run(argv, check=True, capture_output=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fixture-dir", type=Path, required=True)
    p.add_argument("--source-videos", type=Path, required=True)
    p.add_argument("--face-model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((args.fixture_dir / "manifest.json").read_text(encoding="utf-8"))
    sources = json.loads(args.source_videos.read_text(encoding="utf-8-sig"))
    if len(sources) != len(manifest["sources"]):
        raise ValueError("Video sources do not match audio source count")
    evidence = []
    for i, (src, expected) in enumerate(zip(sources, manifest["sources"])):
        path = Path(src["path"])
        if src["fixtureId"] != expected["fixtureId"] or sha(path) != src["sha256"]:
            raise ValueError("Original video identity mismatch")
        clip = args.output / f"source-{i}.mp4"
        run(["ffmpeg", "-v", "error", "-nostdin", "-ss", str(expected["startSeconds"]),
             "-i", str(path), "-t", "4", "-an", "-vf",
             "fps=25,scale=640:360:force_original_aspect_ratio=decrease,pad=640:360:(ow-iw)/2:(oh-ih)/2",
             "-pix_fmt", "yuv420p", "-c:v", "libx264", "-preset", "fast", str(clip)])
        capture = cv2.VideoCapture(str(clip))
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(args.face_model)),
            running_mode=vision.RunningMode.VIDEO, num_faces=2)
        crops = []
        reason = None
        try:
            with vision.FaceLandmarker.create_from_options(options) as landmarker:
                for t in range(100):
                    ok, frame = capture.read()
                    if not ok:
                        reason = f"Missing frame {t}"
                        break
                    h, w = frame.shape[:2]
                    image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                     data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    result = landmarker.detect_for_video(image, t * 40)
                    if len(result.face_landmarks) != 1:
                        reason = f"Expected one face at frame {t}, got {len(result.face_landmarks)}"
                        break
                    lm = result.face_landmarks[0]
                    left, right = lm[61], lm[291]
                    x, y = (left.x + right.x) * w / 2, (left.y + right.y) * h / 2
                    size = 2.2 * abs((right.x - left.x) * w)
                    if size < 16 or x - size / 2 < 0 or x + size / 2 >= w or y - size / 2 < 0 or y + size / 2 >= h:
                        reason = f"Unusable mouth bounds at frame {t}"
                        break
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    crop = cv2.getRectSubPix(gray, (round(size), round(size)), (x, y))
                    crops.append(cv2.resize(crop, (96, 96), interpolation=cv2.INTER_LINEAR))
        finally:
            capture.release()
        row = {"sourceIndex": i, "originalSha256": src["sha256"], "clipSha256": sha(clip),
               "frames": len(crops), "status": "Blocked" if reason else "Prepared"}
        if reason:
            row["reason"] = reason
        else:
            mouth = args.output / f"mouth-{i}.npy"
            np.save(mouth, np.stack(crops), allow_pickle=False)
            row["mouthSha256"] = sha(mouth)
        evidence.append(row)
        print(json.dumps(row), flush=True)
    composites = []
    for entry in manifest["fixtures"]:
        indexes = entry["sourceIndexes"]
        dest = args.output / f"{entry['id']}.mp4"
        command = ["ffmpeg", "-v", "error", "-nostdin"]
        for idx in indexes:
            command += ["-i", str(args.output / f"source-{idx}.mp4")]
        command += ["-i", str(args.fixture_dir / entry["id"] / "mixture.wav"),
                    "-filter_complex", f"hstack=inputs={len(indexes)}[v]", "-map", "[v]",
                    "-map", f"{len(indexes)}:a", "-t", "4", "-c:v", "libx264", "-preset", "fast",
                    "-c:a", "aac", "-b:a", "128k", str(dest)]
        run(command)
        composites.append({"id": entry["id"], "sha256": sha(dest)})
    (args.output / "manifest.json").write_text(json.dumps({
        "faceModelSha256": sha(args.face_model), "audioManifestSha256": sha(args.fixture_dir / "manifest.json"),
        "sourceCrops": evidence, "composites": composites, "qualification": "controlled-dev-only"
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
