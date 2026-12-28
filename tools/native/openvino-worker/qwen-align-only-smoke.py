"""Smoke the native known-transcript route without loading ASR weights."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import wave

from qwen_timing_score import normalize, score


def run_worker(cmd, timeout):
    try:
        return subprocess.run(cmd, capture_output=True, encoding="utf-8", timeout=timeout)
    except subprocess.TimeoutExpired as error:
        partial = error.stderr
        if isinstance(partial, bytes):
            partial = partial.decode("utf-8", "replace")
        raise SystemExit(f"Worker timed out after {timeout}s: {' '.join(cmd)}\n{partial or ''}")


def check(condition, message):
    if not condition:
        raise SystemExit(message)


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
        failed = run_worker(cmd, 30)
        check(failed.returncode and not failed.stdout.strip() and reason in failed.stderr,
              f"Negative case {cmd} expected nonzero exit, empty stdout and stderr containing {reason!r}; "
              f"got returncode={failed.returncode}\nstdout:\n{failed.stdout}\nstderr:\n{failed.stderr}")
    cmd = base + ([] if a.cpu_threads is None else [str(a.cpu_threads)])
    run = run_worker(cmd, 600)
    check(run.returncode == 0,
          f"Worker failed with returncode={run.returncode}\nstdout:\n{run.stdout}\nstderr:\n{run.stderr}")
    j = json.loads(run.stdout)
    check(j["mode"] == "align-only" and j["asrMs"] is None, f"Unexpected mode or asrMs: {j['mode']!r}, {j['asrMs']!r}")
    check(j["requestedDevice"] == "CPU" and j["language"] == a.language, "Unexpected requestedDevice or language")
    check(j["cpuThreadsRequested"] == a.cpu_threads, "Unexpected cpuThreadsRequested")
    transcript = a.transcript.read_text(encoding="utf-8-sig")
    check(normalize(j["text"]) == normalize(transcript), "Returned text does not match the transcript")
    with wave.open(str(a.fixture), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
    check(j["words"], "Worker returned no words")
    previous = 0
    for word in j["words"]:
        begin, end = word["startSeconds"], word["endSeconds"]
        check(word["text"].strip() and 0 <= begin <= end <= duration + .08 and begin + .001 >= previous,
              f"Invalid or nonmonotonic word span: {word!r}")
        previous = end
    check(normalize(" ".join(w["text"] for w in j["words"])) == normalize(transcript),
          "Joined word text does not match the transcript")
    if a.reference:
        j["quality"] = score(json.loads(a.reference.read_text(encoding="utf-8-sig")), j["words"],
                             hashlib.sha256(a.fixture.read_bytes()).hexdigest())
    print(json.dumps(j, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()