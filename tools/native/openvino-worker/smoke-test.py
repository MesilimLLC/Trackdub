import argparse
import json
from pathlib import Path
import re
import subprocess
import wave

def default_expected_text():
    evidence = json.loads(Path(__file__).with_name("whisper-cpu-smoke-evidence.json").read_text(encoding="utf-8-sig"))
    return evidence["fixture"]["reference"]

def normalize(text):
    return " ".join(re.sub(r"[^\w\s]", "", text.lower()).split())

def require(condition, message):
    if not condition:
        raise SystemExit(message)

def check_transcript(actual, expected):
    if normalize(actual) != normalize(expected):
        raise SystemExit(f"transcript mismatch: {actual!r}")

def invoke(exe, *args, expected_error=None, timeout=600):
    try:
        result = subprocess.run([str(exe), *map(str,args)], capture_output=True,
                                text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired as error:
        stderr = error.stderr or ""
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        details = f": {stderr.strip()}" if stderr.strip() else ""
        raise SystemExit(f"worker timed out after {timeout} seconds{details}") from None
    if expected_error is None:
        require(result.returncode == 0, f"worker failed: {result.stderr.strip()}")
        try:
            return json.loads(result.stdout)
        except json.JSONDecodeError as error:
            raise SystemExit(
                f"worker returned invalid JSON ({error}); stdout={result.stdout[:1000]!r}; "
                f"stderr={result.stderr[:1000]!r}"
            ) from None
    require(result.returncode == 1, f"expected exit code 1, got {result.returncode}: {result.stderr.strip()}")
    require(result.stderr.strip() == expected_error,
            f"expected stderr {expected_error!r}, got {result.stderr.strip()!r}")
    require(not result.stdout.strip(), f"expected empty stdout, got {result.stdout.strip()!r}")
    return None

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--reference", "--expected-text", dest="expected_text", default=None,
                   help="reference transcript (default: the sentence in whisper-cpu-smoke-evidence.json)")
    p.add_argument("--timeout", type=int, default=600,
                   help="maximum seconds for each worker invocation (default: 600)")
    args = p.parse_args()
    if args.timeout <= 0:
        p.error("--timeout must be a positive number of seconds")
    expected = args.expected_text if args.expected_text is not None else default_expected_text()
    probe = invoke(args.worker, "probe", timeout=args.timeout)
    cpu_devices = [device for device in probe.get("devices", []) if device.get("id") == "CPU"]
    require(probe.get("runtimeVersion") and cpu_devices,
            "probe did not report the CPU device")
    require(cpu_devices[0].get("nameResolved") is True and cpu_devices[0].get("name"),
            "probe could not resolve the CPU device name")
    invoke(args.worker, "transcribe", args.model_dir, args.fixture, "AUTO", "en",
           expected_error="Requested direct OpenVINO device is unavailable", timeout=args.timeout)
    invoke(args.worker, "transcribe", args.model_dir, args.fixture.with_suffix(".invalid"), "CPU", "en",
           expected_error="Cannot open WAV", timeout=args.timeout)
    result = invoke(args.worker, "transcribe", args.model_dir, args.fixture, "CPU", "en", timeout=args.timeout)
    with wave.open(str(args.fixture), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
    require(result.get("requestedDevice") == "CPU", "worker did not report the requested CPU device")
    require(result.get("deviceNameResolved") is True and result.get("deviceName"),
            "worker could not resolve the CPU device name")
    require(result.get("segments") and result.get("text", "").strip(), "worker returned no transcript or segments")
    check_transcript(result["text"], expected)
    require(all(0 <= x["startSeconds"] <= x["endSeconds"] <= duration + .08 for x in result["segments"]),
            "worker returned an out-of-range segment timestamp")
    print(json.dumps(result, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
