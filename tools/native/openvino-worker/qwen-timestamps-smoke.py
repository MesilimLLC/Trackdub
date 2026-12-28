"""Run a real Qwen ASR and forced aligner CPU smoke, with strict timing checks."""
import argparse
import json
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import wave


def normalize(text):
    return re.sub(r"[^\w]+", "", text.lower(), flags=re.UNICODE)


def write_oversized_wav(path):
    """Write a valid 16 kHz mono PCM16 WAV whose data chunk exceeds five minutes.

    The data payload is sparse zeros; only the RIFF/fmt/data headers are meaningful.
    """
    data_bytes = 300 * 32000 + 2  # just over the worker's 300 * 32000 byte limit
    fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, 16000, 32000, 2, 16)
    riff_size = 4 + len(fmt) + 8 + data_bytes
    with open(path, "wb") as out:
        out.write(struct.pack("<4sI4s", b"RIFF", riff_size, b"WAVE"))
        out.write(fmt)
        out.write(struct.pack("<4sI", b"data", data_bytes))
        out.truncate(8 + riff_size)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", type=Path, required=True)
    p.add_argument("--asr-dir", type=Path, required=True)
    p.add_argument("--aligner-dir", type=Path, required=True)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--language", default="en")
    p.add_argument("--reference")
    args = p.parse_args()
    prefix = [str(args.worker), "transcribe-qwen", str(args.asr_dir)]
    with tempfile.TemporaryDirectory() as tmp:
        oversized = Path(tmp) / "oversized.wav"
        write_oversized_wav(oversized)
        missing_aligner = args.aligner_dir.with_name(args.aligner_dir.name + "-missing")
        # Every negative case fails before any model is loaded.
        negative_cases = [
            # (wav, aligner_dir, device, language, expected stderr)
            (args.fixture, args.aligner_dir, "AUTO", args.language,
             "Requested direct OpenVINO device is unavailable"),
            (args.fixture, args.aligner_dir, "CPU", "ar",
             "Unsupported Qwen forced-alignment language"),
            (args.fixture, args.aligner_dir, "CPU", "nä",
             "Device and language arguments must be ASCII"),
            (args.fixture.with_suffix(".invalid"), args.aligner_dir, "CPU", args.language,
             "Cannot open WAV"),
            (args.fixture, missing_aligner, "CPU", args.language,
             "Forced aligner directory not found"),
            (oversized, args.aligner_dir, "CPU", args.language,
             "Invalid or oversized PCM data"),
        ]
        for location, aligner_dir, device, language, expected_err in negative_cases:
            failed = subprocess.run(prefix+[str(aligner_dir),str(location),device,language],
                                    capture_output=True, encoding="utf-8", timeout=30)
            assert failed.returncode != 0 and not failed.stdout.strip(), failed.stdout
            assert expected_err in failed.stderr, f"Expected '{expected_err}' in stderr, got: {failed.stderr}"
    run = subprocess.run(prefix+[str(args.aligner_dir),str(args.fixture),"CPU",args.language],
                         capture_output=True, encoding="utf-8", timeout=600)
    assert run.returncode == 0, run.stderr
    proof = json.loads(run.stdout)
    with wave.open(str(args.fixture), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
    assert proof["requestedDevice"] == "CPU" and proof["language"] == args.language
    assert proof["text"].strip() and proof["words"]
    assert "timestampsAdjusted" in proof
    previous = 0
    for word in proof["words"]:
        assert word["text"].strip() and 0 <= word["startSeconds"] <= word["endSeconds"] <= duration
        assert word["startSeconds"] + .001 >= previous
        previous = word["endSeconds"]
    assert normalize(" ".join(word["text"] for word in proof["words"])) == normalize(proof["text"])
    if args.reference:
        assert normalize(args.reference) == normalize(proof["text"]), proof["text"]
    print(json.dumps(proof, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
