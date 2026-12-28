import argparse
import json
from pathlib import Path
import subprocess
import wave

def invoke(exe, *args, ok=True):
    result = subprocess.run([str(exe), *map(str,args)], capture_output=True, text=True, encoding="utf-8", timeout=180)
    if ok:
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)
    assert result.returncode != 0, result.stdout
    assert not result.stdout.strip(), result.stdout
    return None

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", type=Path, required=True)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--fixture", type=Path, required=True)
    args = p.parse_args()
    probe = invoke(args.worker, "probe")
    assert probe["runtimeVersion"] and any(d["id"] == "CPU" for d in probe["devices"])
    invoke(args.worker, "transcribe", args.model_dir, args.fixture, "AUTO", "en", ok=False)
    invoke(args.worker, "transcribe", args.model_dir, args.fixture.with_suffix(".invalid"), "CPU", "en", ok=False)
    result = invoke(args.worker, "transcribe", args.model_dir, args.fixture, "CPU", "en")
    with wave.open(str(args.fixture), "rb") as wav:
        duration = wav.getnframes() / wav.getframerate()
    assert result["requestedDevice"] == "CPU"
    assert result["segments"] and result["text"].strip()
    assert all(0 <= x["startSeconds"] <= x["endSeconds"] <= duration + .08 for x in result["segments"])
    print(json.dumps(result, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
