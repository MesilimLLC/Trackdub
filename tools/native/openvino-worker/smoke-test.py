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

def invoke(exe, *args, ok=True):
    result = subprocess.run([str(exe), *map(str,args)], capture_output=True, text=True, encoding="utf-8", timeout=180)
    if ok:
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)
    assert result.returncode == 1, f"expected exit code 1, got {result.returncode}"
    assert result.stderr.strip(), "expected a non-empty error message on stderr"
    assert not result.stdout.strip(), result.stdout
    return None

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--fixture", type=Path, required=True)
    p.add_argument("--expected-text", default=None,
                   help="reference transcript (default: the sentence in whisper-cpu-smoke-evidence.json)")
    args = p.parse_args()
    expected = args.expected_text if args.expected_text is not None else default_expected_text()
    probe = invoke(args.worker, "probe")
    assert probe["runtimeVersion"] and any(d["id"] == "CPU" for d in probe["devices"])
    invoke(args.worker, "transcribe", args.model_dir, args.fixture, "AUTO", "en", ok=False)
    invoke(args.worker, "transcribe", args.model_dir, args.fixture.with_suffix(".invalid"), "CPU", "en", ok=False)
    result = invoke(args.worker, "transcribe", args.model_dir, args.fixture, "CPU", "en")
    with wave.open(str(args.fixture), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
    assert result["requestedDevice"] == "CPU"
    assert result["segments"] and result["text"].strip()
    assert normalize(result["text"]) == normalize(expected), f"transcript mismatch: {result['text']!r}"
    assert all(0 <= x["startSeconds"] <= x["endSeconds"] <= duration + .08 for x in result["segments"])
    print(json.dumps(result, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
