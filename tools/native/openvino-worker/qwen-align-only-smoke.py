"""Smoke the native known-transcript route without loading ASR weights."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import wave

from qwen_timing_score import normalize, score


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def invoke(cmd, expected_error=None, timeout=600):
    try:
        result = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired as error:
        stderr = error.stderr or ""
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        details = f": {stderr.strip()}" if stderr.strip() else ""
        raise SystemExit(f"worker timed out after {timeout} seconds: {' '.join(cmd)}{details}") from None
    if expected_error is None:
        require(result.returncode == 0, f"worker failed: {result.stderr.strip()}")
        try:
            return json.loads(result.stdout)
        except json.JSONDecodeError as error:
            raise SystemExit(
                f"worker returned invalid JSON ({error}); stdout={result.stdout[:1000]!r}"
            ) from None
    require(result.returncode != 0, f"expected a failing exit code, got 0: {result.stdout.strip()}")
    require(not result.stdout.strip(), f"expected empty stdout, got {result.stdout.strip()!r}")
    require(expected_error in result.stderr,
            f"expected stderr to contain {expected_error!r}, got {result.stderr.strip()!r}")
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", type=Path, required=True)
    p.add_argument("--aligner-dir", type=Path, required=True)
    p.add_argument("--aligner-pins", type=Path, required=True)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--transcript", type=Path, required=True)
    p.add_argument("--language", default="en")
    p.add_argument("--cpu-threads", type=int)
    p.add_argument("--reference", type=Path)
    a = p.parse_args()
    prefix = [str(a.worker), "align-qwen", str(a.aligner_dir), str(a.fixture)]
    base = [*prefix, "CPU", a.language, str(a.transcript), str(a.aligner_pins)]
    for cmd, reason in [
        ([*prefix, "AUTO", a.language, str(a.transcript), str(a.aligner_pins)], "unavailable"),
        ([*prefix, "CPU", "ar", str(a.transcript), str(a.aligner_pins)], "Unsupported"),
        ([*base, "0"], "CPU threads"),
        ([*base, "257"], "CPU threads"),
        ([*base, "abc"], "Invalid CPU thread count"),
    ]:
        invoke(cmd, expected_error=reason, timeout=30)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for name, content, reason in [
            ("empty.txt", b"", "1-65536 bytes"),
            ("oversize.txt", b"a" * 65537, "1-65536 bytes"),
            ("nul.txt", b"hello\x00world", "embedded NUL"),
            ("punct.txt", b"...", "no alignable content"),
        ]:
            path = tmp / name
            path.write_bytes(content)
            invoke([*prefix, "CPU", a.language, str(path), str(a.aligner_pins)],
                   expected_error=reason, timeout=30)
    cmd = base + ([] if a.cpu_threads is None else [str(a.cpu_threads)])
    j = invoke(cmd)
    require(j["mode"] == "align-only" and j["asrMs"] is None, "expected align-only mode with asrMs null")
    require(j["requestedDevice"] == "CPU" and j["language"] == a.language, "device or language mismatch")
    require(j["cpuThreadsRequested"] == a.cpu_threads, "cpuThreadsRequested mismatch")
    require(isinstance(j.get("timestampsAdjusted"), bool), "missing timestampsAdjusted flag")
    transcript = a.transcript.read_text(encoding="utf-8-sig")
    require(normalize(j["text"]) == normalize(transcript), "transcript mismatch")
    with wave.open(str(a.fixture), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
    require(bool(j["words"]), "expected aligned words")
    previous = 0
    for word in j["words"]:
        begin, end = word["startSeconds"], word["endSeconds"]
        # The worker clamps every word end to the audio duration, so no end may
        # exceed it; the previous 80 ms slack would hide a clamping regression.
        require(word["text"].strip() and 0 <= begin <= end <= duration and begin + .001 >= previous,
                f"invalid word span: {word}")
        previous = end
    require(normalize(" ".join(w["text"] for w in j["words"])) == normalize(transcript),
            "aligned words do not cover the transcript")
    if j["timestampsAdjusted"]:
        require(any(w["endSeconds"] == duration for w in j["words"]),
                "timestampsAdjusted set but no word end equals the audio duration")
    if a.reference:
        j["quality"] = score(json.loads(a.reference.read_text(encoding="utf-8-sig")), j["words"],
                             hashlib.sha256(a.fixture.read_bytes()).hexdigest())
    print(json.dumps(j, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
