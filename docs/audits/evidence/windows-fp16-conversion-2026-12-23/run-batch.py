import pathlib
import os
import subprocess
import sys

root = pathlib.Path(__file__).parent
tag = os.environ.get("TD_FP16_BATCH_TAG", "batch-v5")
with (root / (tag + ".stdout.log")).open("w", encoding="utf-8") as stdout, \
        (root / (tag + ".stderr.log")).open("w", encoding="utf-8") as stderr:
    raise SystemExit(subprocess.call(
        [sys.executable, "-u", str(root / "convert.py"), *sys.argv[1:]],
        stdout=stdout, stderr=stderr, cwd=root))
