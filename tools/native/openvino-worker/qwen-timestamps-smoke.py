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


def require(condition, message):
    if not condition:
        raise SystemExit(message)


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


def decode_stderr(value):
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return value


def invoke(command, timeout):
    try:
        return subprocess.run([str(part) for part in command], capture_output=True,
                              encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired as error:
        stderr = decode_stderr(error.stderr).strip()
        details = f": {stderr}" if stderr else ""
        raise SystemExit(f"worker timed out after {timeout} seconds{details}") from None


def parse_proof(result):
    require(result.returncode == 0, f"worker failed: {result.stderr.strip()}")
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise SystemExit(
            f"worker returned invalid JSON ({error}); stdout={result.stdout[:1000]!r}; "
            f"stderr={result.stderr[:1000]!r}"
        ) from None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", type=Path, required=True)
    p.add_argument("--asr-dir", type=Path, required=True)
    p.add_argument("--aligner-dir", type=Path, required=True)
    p.add_argument("--asr-pins", type=Path, required=True)
    p.add_argument("--aligner-pins", type=Path, required=True)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--language", default="en")
    p.add_argument("--reference")
    p.add_argument("--timeout", type=int, default=600,
                   help="maximum seconds for each worker invocation (default: 600)")
    args = p.parse_args()
    if args.timeout <= 0:
        p.error("--timeout must be a positive number of seconds")
    prefix = [str(args.worker), "transcribe-qwen", str(args.asr_dir)]
    pin_args = [str(args.asr_pins), str(args.aligner_pins)]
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
            failed = invoke(prefix + [str(aligner_dir), str(location), device, language] + pin_args,
                            args.timeout)
            require(failed.returncode != 0 and not failed.stdout.strip(),
                    f"Negative case unexpectedly succeeded: {failed.stdout}")
            require(expected_err in failed.stderr,
                    f"Expected '{expected_err}' in stderr, got: {failed.stderr}")
    run = invoke(prefix + [str(args.aligner_dir), str(args.fixture), "CPU", args.language] + pin_args,
                 args.timeout)
    proof = parse_proof(run)
    with wave.open(str(args.fixture), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
    require(proof.get("requestedDevice") == "CPU" and proof.get("language") == args.language,
            "worker returned the wrong device or language")
    require(proof.get("text", "").strip() and proof.get("words"),
            "worker returned no transcript or words")
    require("timestampsAdjusted" in proof, "worker omitted timestampsAdjusted")
    previous = 0
    for word in proof["words"]:
        require(word.get("text", "").strip() and
                0 <= word["startSeconds"] <= word["endSeconds"] <= duration,
                f"worker returned an invalid word span: {word}")
        require(word["startSeconds"] + .001 >= previous,
                "worker returned overlapping or non-monotonic word spans")
        previous = word["endSeconds"]
    require(normalize(" ".join(word["text"] for word in proof["words"])) == normalize(proof["text"]),
            "worker words do not cover the transcript")
    if args.reference:
        require(normalize(args.reference) == normalize(proof["text"]), proof["text"])
    print(json.dumps(proof, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
