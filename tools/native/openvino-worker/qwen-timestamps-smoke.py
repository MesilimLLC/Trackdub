"""Run a real Qwen ASR and forced aligner CPU smoke, with strict timing checks."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import wave


def normalize(text):
    return re.sub(r"[^\w]+", "", text.lower(), flags=re.UNICODE)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", type=Path, required=True)
    p.add_argument("--asr-dir", type=Path, required=True)
    p.add_argument("--aligner-dir", type=Path, required=True)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--language", default="en")
    p.add_argument("--reference")
    args = p.parse_args()
    prefix = [str(args.worker), "transcribe-qwen", str(args.asr_dir), str(args.aligner_dir)]
    negative_cases = [
        (args.fixture, "AUTO", args.language, "Requested direct OpenVINO device is unavailable"),
        (args.fixture, "CPU", "ar", "Unsupported Qwen forced-alignment language"),
        (args.fixture.with_suffix(".invalid"), "CPU", args.language, "Cannot open WAV"),
    ]
    for location, device, language, expected_err in negative_cases:
        failed = subprocess.run(prefix+[str(location),device,language],
                                capture_output=True, encoding="utf-8", timeout=30)
        assert failed.returncode != 0 and not failed.stdout.strip(), failed.stdout
        assert expected_err in failed.stderr, f"Expected '{expected_err}' in stderr, got: {failed.stderr}"
    run = subprocess.run(prefix+[str(args.fixture),"CPU",args.language],
                         capture_output=True, encoding="utf-8", timeout=600)
    assert run.returncode == 0, run.stderr
    proof = json.loads(run.stdout)
    with wave.open(str(args.fixture), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
    assert proof["requestedDevice"] == "CPU" and proof["language"] == args.language
    assert proof["text"].strip() and proof["words"]
    previous = 0
    for word in proof["words"]:
        assert word["text"].strip() and 0 <= word["startSeconds"] <= word["endSeconds"] <= duration + .08
        assert word["startSeconds"] + .001 >= previous
        previous = word["endSeconds"]
    assert normalize(" ".join(word["text"] for word in proof["words"])) == normalize(proof["text"])
    if args.reference:
        assert normalize(args.reference) == normalize(proof["text"]), proof["text"]
    print(json.dumps(proof, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
