"""Measure independent blind channels for the short-control speaker synchrony check."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from automatic_av import digest, session


def measure(path, tracks, model):
    evidence = json.loads((tracks / path.stem / "tracks.json").read_text(encoding="utf-8"))
    if digest(path) != evidence["videoSha256"] or evidence["frames"] != 100:
        raise ValueError("Expected matching four-second video controls")
    pcm = subprocess.check_output(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path),
                                   "-vn", "-ar", "16000", "-ac", "1", "-f", "f32le", "-"])
    audio = np.frombuffer(pcm, np.float32)[:64000]
    if len(audio) != 64000:
        raise ValueError("Incomplete audio")
    channels = []
    for i, stem in enumerate(model.run(["source_0", "source_1"], {"mix": audio[None]})):
        rms = np.sqrt(np.mean(stem.reshape(100, 640).astype(float) ** 2, axis=1))
        channels.append(dict(Channel=f"blind-{i}", Rms=rms.tolist()))
    faces = [dict(Track=f"track-{k}", StartFrame=t["start"], Apertures=t["apertures"])
             for k, t in enumerate(evidence["tracks"]) if "sha256" in t]
    return dict(VideoSha256=evidence["videoSha256"], Name=path.stem, Tracks=faces, Channels=channels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tracks", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("videos", type=Path, nargs="+")
    args = parser.parse_args()
    model = session(args.model, "d1e5ed49b7cc09e2c5946ce710fec33692b13a69c9c40441b0b14120cb649553")
    results = [measure(video, args.tracks, model) for video in args.videos]
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, allow_nan=False)


if __name__ == "__main__":
    main()
