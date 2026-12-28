"""Smoke the native known-transcript route without loading ASR weights."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import wave

from qwen_timing_score import normalize, score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", type=Path, required=True)
    p.add_argument("--aligner-dir", type=Path, required=True)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--transcript", type=Path, required=True)
    p.add_argument("--language", default="en")
    p.add_argument("--cpu-threads", type=int)
    p.add_argument("--reference", type=Path)
    a = p.parse_args()
    prefix = [str(a.worker), "align-qwen", str(a.aligner_dir), str(a.fixture)]
    base = [*prefix, "CPU", a.language, str(a.transcript)]
    for cmd, reason in [
        ([*prefix, "AUTO", a.language, str(a.transcript)], "unavailable"),
        ([*prefix, "CPU", "ar", str(a.transcript)], "Unsupported"),
        ([*base, "0"], "CPU threads"),
        ([*base, "257"], "CPU threads"),
        ([*base, "abc"], "Invalid CPU thread count"),
    ]:
        failed = subprocess.run(cmd, capture_output=True, encoding="utf-8", timeout=30)
        assert failed.returncode and not failed.stdout.strip() and reason in failed.stderr, failed.stderr
    cmd = base + ([] if a.cpu_threads is None else [str(a.cpu_threads)])
    run = subprocess.run(cmd, capture_output=True, encoding="utf-8", timeout=600)
    assert run.returncode == 0, run.stderr
    j = json.loads(run.stdout)
    assert j["mode"] == "align-only" and j["asrMs"] is None
    assert j["requestedDevice"] == "CPU" and j["language"] == a.language
    assert j["cpuThreadsRequested"] == a.cpu_threads
    transcript = a.transcript.read_text(encoding="utf-8-sig")
    assert normalize(j["text"]) == normalize(transcript)
    with wave.open(str(a.fixture), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
    assert j["words"]
    previous = 0
    for word in j["words"]:
        begin, end = word["startSeconds"], word["endSeconds"]
        assert word["text"].strip() and 0 <= begin <= end <= duration + .08 and begin + .001 >= previous
        previous = end
    assert normalize(" ".join(w["text"] for w in j["words"])) == normalize(transcript)
    if a.reference:
        j["quality"] = score(json.loads(a.reference.read_text(encoding="utf-8-sig")), j["words"],
                             hashlib.sha256(a.fixture.read_bytes()).hexdigest())
    print(json.dumps(j, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()