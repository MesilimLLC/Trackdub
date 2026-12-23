import collections
import hashlib
import json
import pathlib

root = pathlib.Path(__file__).parent
dest = pathlib.Path(r"D:\Trackdub\model-cache-fp16")
expected = hashlib.sha256(
    (root / "convert.py").read_bytes() + (root / "ort_schemas.py").read_bytes()).hexdigest()
rows = json.loads((root / "inventory.json").read_text(encoding="utf-8"))
failed = {}
log = root / "batch-v5.stdout.log"
if log.exists():
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if ": FAILED " in line:
            path_and_error = line.split(" ", 1)[1]
            path, error = path_and_error.split(": FAILED ", 1)
            failed[path] = error
records = []
for row in rows:
    metadata = dest / (row["path"] + ".conversion.json")
    record = {"path": row["path"], "status": "pending"}
    if metadata.is_file():
        try:
            value = json.loads(metadata.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            value = {}
        if value.get("converterSha256") == expected:
            record.update({k: v for k, v in value.items() if k != "externalRanges"})
            record["externalRangeCount"] = len(value.get("externalRanges", []))
    if record["status"] == "pending" and row["path"] in failed:
        record.update(status="conversion-failed", error=failed[row["path"]])
    records.append(record)
summary = {
    "converterSha256": expected,
    "sourceRoot": r"D:\Trackdub\model-cache",
    "destinationRoot": str(dest),
    "statusCounts": dict(collections.Counter(r["status"] for r in records)),
    "complete": all(r["status"] != "pending" for r in records),
    "graphs": records,
    "limitations": [
        "Public I/O types are preserved.",
        "Packed integer/quantized weights are preserved, not expanded to FP16.",
        "Schema validation is not inference or numerical quality validation.",
        "Original model cache and production routing are unchanged.",
    ],
}
(root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary["statusCounts"]))
