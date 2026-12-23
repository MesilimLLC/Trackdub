import hashlib
import importlib.util
import json
import os
import pathlib
import time

root = pathlib.Path(__file__).parent
models = pathlib.Path(r"D:\Trackdub\model-cache-fp16")
spec = importlib.util.spec_from_file_location(
    "smokes", r"D:\Temp\td-sanitizer-others-60d24d7d\run-others.py")
smokes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smokes)
smokes.ROOT = pathlib.Path(r"D:\Temp\td-fp16-smokes-schema-60d24d7d")
smokes.placement.MODELS = models
os.environ["TRACKDUB_AUDIT_SYNC_ALLOCATOR"] = "1"
expected = hashlib.sha256(
    (root / "convert.py").read_bytes() + (root / "ort_schemas.py").read_bytes()).hexdigest()
rows = json.loads((root / "inventory.json").read_text(encoding="utf-8"))
cases = [
    ("asr-qwen-0.6b", 600, 450),
    ("vad-silero", 180, 180),
    ("face-scrfd", 180, 120),
    ("face-2d106", 180, 120),
    ("overlap-sepformer", 240, 180),
    ("align-wav2vec2", 240, 180),
]
required_graphs = {
    "asr-qwen-0.6b": {"decoder_init.onnx", "decoder_step.onnx", "encoder.onnx"},
    "vad-silero": {"model.onnx"},
    "overlap-sepformer": {"sepformer.onnx", "osd.onnx"},
    "align-wav2vec2": {"model_fp16.onnx"},
    "face-scrfd": {"scrfd_500m.onnx"},
    "face-2d106": {"2d106det.onnx"},
}
for label, cold, warm in cases:
    refs = smokes.placement.match_refs(label)
    selected = [row for row in rows
                if any(row["path"].replace("\\", "/").startswith(ref + "/") for ref in refs)
                and pathlib.Path(row["path"]).name in required_graphs[label]]
    if {pathlib.Path(row["path"]).name for row in selected} != required_graphs[label]:
        raise RuntimeError("Incomplete inventory for " + label)
    deadline = time.monotonic() + 3600
    while True:
        ready = True
        for row in selected:
            metadata = models / (row["path"] + ".conversion.json")
            if not metadata.is_file() or json.loads(metadata.read_text(
                    encoding="utf-8")).get("converterSha256") != expected:
                ready = False
                break
        if ready:
            break
        if time.monotonic() > deadline:
            raise RuntimeError("Conversion did not complete for " + label)
        time.sleep(10)
    for phase, timeout in (("cold", cold), ("warm", warm)):
        smokes.run("fp16-schema-" + label, [label], phase, timeout)
