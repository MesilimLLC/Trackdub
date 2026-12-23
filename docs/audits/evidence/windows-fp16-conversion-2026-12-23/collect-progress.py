import json
import pathlib
import shutil
import subprocess
import sys
import time

root = pathlib.Path(__file__).parent
evidence = pathlib.Path(
    r"D:\Dev\Trackdub_Workspace\Trackdub\docs\audits\evidence\windows-fp16-conversion-2026-12-23")
smokes = pathlib.Path(r"D:\Temp\td-fp16-smokes-schema-60d24d7d")
deadline = time.monotonic() + 7200
while True:
    subprocess.run([sys.executable, str(root / "summarize.py")],
                   check=True, stdout=subprocess.DEVNULL)
    shutil.copy2(root / "summary.json", evidence / "summary.json")
    for name in ("batch-v5.stdout.log",):
        shutil.copy2(root / name, evidence / name)
    outcomes = []
    for result in sorted(smokes.glob("*/*/result.json")):
        try:
            value = json.loads(result.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        target = evidence / "smokes" / result.relative_to(smokes)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(result, target)
        shutil.copy2(result.parent / "memcheck.log", target.parent / "memcheck.log")
        outcomes.append({
            key: value.get(key) for key in (
                "case", "phase", "exitCode", "elapsedSeconds", "timedOut",
                "sanitizerSummary", "executedProviderEvents")
        })
    (evidence / "smoke-summary.json").write_text(
        json.dumps({"complete": len(outcomes) == 12, "results": outcomes}, indent=2),
        encoding="utf-8")
    complete = json.loads((root / "summary.json").read_text(encoding="utf-8"))["complete"]
    if complete and len(outcomes) == 12:
        break
    if time.monotonic() >= deadline:
        break
    time.sleep(30)
