import collections
import gc
import hashlib
import json
import math
import os
import pathlib
import shutil
import subprocess
import sys
import time
import traceback
import uuid

import numpy as np
import onnx
from onnxconverter_common import float16
from inventory import ROOT, OUT, graph_tensors, model_tensors, nodes
import ort_schemas

ort_schemas.register()

DEST = pathlib.Path(r"D:\Trackdub\model-cache-fp16")
CHUNK = 8 * 1024 * 1024
RESERVE = 25 * 1024**3
ACTIVE_STAGE = None
CONVERTER_SHA256 = hashlib.sha256(
    pathlib.Path(__file__).read_bytes() + pathlib.Path(ort_schemas.__file__).read_bytes()).hexdigest()
# These operators have fixed FP32 boundaries or CPU-only floating kernels in this pipeline.
BLOCK = sorted(set(float16.DEFAULT_OP_BLOCK_LIST) | {
    "DynamicQuantizeLinear", "QuantizeLinear", "DequantizeLinear",
    "MatMulIntegerToFloat", "QAttention", "QGemm", "QLinearAdd", "QLinearMul",
    "STFT", "DFT", "MelWeightMatrix",
    "RandomNormal", "RandomNormalLike", "RandomUniform", "EyeLike",
})


def pool_free():
    command = ("Get-StoragePool -FriendlyName 'SSD Pool' | "
               "Select-Object Size,AllocatedSize | ConvertTo-Json -Compress")
    raw = subprocess.check_output(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command],
        text=True, encoding="utf-8")
    pool = json.loads(raw)
    return int(pool["Size"]) - int(pool["AllocatedSize"])


def external_fields(tensor):
    return {field.key: field.value for field in tensor.external_data}


def descriptor(tensor):
    fields = external_fields(tensor)
    count = math.prod(tensor.dims)
    bits = {
        onnx.TensorProto.FLOAT: 32, onnx.TensorProto.FLOAT16: 16,
        onnx.TensorProto.DOUBLE: 64, onnx.TensorProto.BFLOAT16: 16,
        onnx.TensorProto.INT64: 64, onnx.TensorProto.INT32: 32,
        onnx.TensorProto.UINT64: 64, onnx.TensorProto.UINT32: 32,
        onnx.TensorProto.UINT16: 16, onnx.TensorProto.INT16: 16,
        onnx.TensorProto.INT8: 8, onnx.TensorProto.UINT8: 8,
        onnx.TensorProto.BOOL: 8,
    }[tensor.data_type]
    return fields["location"], int(fields.get("offset", 0)), \
        int(fields.get("length", (count * bits + 7) // 8))


def source_external(model, source):
    records = {}
    for tensor in model_tensors(model):
        if tensor.data_location != onnx.TensorProto.EXTERNAL:
            continue
        key = descriptor(tensor)
        location, offset, length = key
        path = (source.parent / location).resolve()
        if not path.is_relative_to(ROOT.resolve()) or not path.is_file():
            raise ValueError(f"Invalid external data location: {location}")
        if offset < 0 or length < 0 or offset + length > path.stat().st_size:
            raise ValueError(f"Invalid external data span: {key}")
        previous = records.get(key)
        if previous and previous["dtype"] != tensor.data_type:
            raise ValueError(f"Ambiguous dtype for shared external data: {key}")
        records[key] = {"path": path, "dtype": tensor.data_type, "dims": list(tensor.dims)}
    return records


def integer_hashes(model):
    result = collections.Counter()
    floating = {onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16,
                onnx.TensorProto.DOUBLE, onnx.TensorProto.BFLOAT16}
    for tensor in model_tensors(model):
        if tensor.data_type in floating or tensor.data_location == onnx.TensorProto.EXTERNAL:
            continue
        payload = tensor.raw_data
        if not payload:
            payload = json.dumps([list(tensor.int32_data), list(tensor.int64_data),
                                  list(tensor.uint64_data), list(tensor.string_data)],
                                 default=str).encode()
        result[(tensor.data_type, tuple(tensor.dims),
                hashlib.sha256(payload).hexdigest())] += 1
    return result


def signatures(model):
    def shape(value):
        return value.type.SerializeToString().hex()
    return {
        "inputs": [(value.name, shape(value)) for value in model.graph.input],
        "outputs": [(value.name, shape(value)) for value in model.graph.output],
    }


def isolate_graph_outputs(model):
    graph = model.graph
    input_names = {value.name for value in graph.input}
    known = {name for node in nodes(graph) for name in [*node.input, *node.output]}

    def rename_captured(subgraph, old, new):
        local = {value.name for value in subgraph.input} | {t.name for t in subgraph.initializer}
        local.update(name for node in subgraph.node for name in node.output)
        if old in local:
            return
        for node in subgraph.node:
            for index, name in enumerate(node.input):
                if name == old:
                    node.input[index] = new
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    rename_captured(attr.g, old, new)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for child in attr.graphs:
                        rename_captured(child, old, new)

    for index, output in enumerate(graph.output):
        if output.type.tensor_type.elem_type != onnx.TensorProto.FLOAT or output.name in input_names:
            continue
        old = output.name
        new = f"td_fp16_internal_output_{index}"
        while new in known:
            new += "_"
        known.add(new)
        for tensor in graph.initializer:
            if tensor.name == old:
                tensor.name = new
        for value in graph.value_info:
            if value.name == old:
                value.name = new
        for node in graph.node:
            for names in (node.input, node.output):
                for slot, name in enumerate(names):
                    if name == old:
                        names[slot] = new
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    rename_captured(attr.g, old, new)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for child in attr.graphs:
                        rename_captured(child, old, new)
        if not any(value.name == new for value in graph.value_info):
            value = graph.value_info.add()
            value.CopyFrom(output)
            value.name = new
        graph.node.append(onnx.helper.make_node(
            "Identity", [new], [old], name=f"td_fp16_output_boundary_{index}"))


def normalize_double(model):
    def normalize_graph(graph):
        for value in [*graph.input, *graph.output, *graph.value_info]:
            if value.type.tensor_type.elem_type == onnx.TensorProto.DOUBLE:
                value.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
        for node in graph.node:
            if node.op_type == "Cast":
                for attr in node.attribute:
                    if attr.name == "to" and attr.i == onnx.TensorProto.DOUBLE:
                        attr.i = onnx.TensorProto.FLOAT
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    normalize_graph(attr.g)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for sub in attr.graphs:
                        normalize_graph(sub)
    normalize_graph(model.graph)
    for tensor in model_tensors(model):
        if tensor.data_type != onnx.TensorProto.DOUBLE:
            continue
        if tensor.data_location == onnx.TensorProto.EXTERNAL:
            tensor.data_type = onnx.TensorProto.FLOAT
        else:
            tensor.CopyFrom(onnx.numpy_helper.from_array(
                onnx.numpy_helper.to_array(tensor).astype(np.float32), name=tensor.name))


def write_external(model, sources, output):
    sidecar = output.with_name(output.name + ".fp16.data")
    written = {}
    records = []
    with sidecar.open("wb") as stream:
        for tensor in model_tensors(model):
            if tensor.data_location != onnx.TensorProto.EXTERNAL:
                continue
            fields = external_fields(tensor)
            # The converter changes dtype but leaves the original external spans intact.
            key = (fields["location"], int(fields.get("offset", 0)),
                   int(fields["length"]) if "length" in fields else None)
            if key[2] is None:
                candidates = [k for k in sources if k[:2] == key[:2]]
                if len(candidates) != 1:
                    raise ValueError(f"Ambiguous original span: {key}")
                key = candidates[0]
            original = sources[key]
            cache_key = (key, tensor.data_type)
            if cache_key not in written:
                offset = (stream.tell() + 4095) // 4096 * 4096
                stream.write(bytes(offset - stream.tell()))
                digest = hashlib.sha256()
                remaining = key[2]
                with original["path"].open("rb") as source:
                    source.seek(key[1])
                    while remaining:
                        data = source.read(min(CHUNK, remaining))
                        if not data:
                            raise EOFError(f"Truncated tensor: {key}")
                        remaining -= len(data)
                        if tensor.data_type == onnx.TensorProto.FLOAT16 \
                                and original["dtype"] != onnx.TensorProto.FLOAT16:
                            if original["dtype"] == onnx.TensorProto.FLOAT:
                                values = np.frombuffer(data, dtype="<f4")
                            elif original["dtype"] == onnx.TensorProto.DOUBLE:
                                values = np.frombuffer(data, dtype="<f8")
                            else:
                                raise ValueError(f"Unsupported floating conversion: {original['dtype']}")
                            # Match the converter's finite-value clipping, including tiny values.
                            data = float16.convert_np_to_float16(
                                values, min_positive_val=1e-7, max_finite_val=65504).tobytes()
                        elif tensor.data_type != original["dtype"]:
                            raise ValueError(f"Unexpected external dtype change: {key}")
                        digest.update(data)
                        stream.write(data)
                length = stream.tell() - offset
                written[cache_key] = (offset, length)
                records.append({"source": list(key), "sourceType": original["dtype"],
                                "outputType": tensor.data_type, "offset": offset,
                                "length": length, "sha256": digest.hexdigest()})
            offset, length = written[cache_key]
            tensor.ClearField("external_data")
            for name, value in (("location", sidecar.name), ("offset", str(offset)), ("length", str(length))):
                field = tensor.external_data.add()
                field.key, field.value = name, value
    if not written:
        sidecar.unlink()
    return records


def variance_epsilons(graph, base_dir):
    """Find Pow(2) -> ReduceMean -> Add(epsilon) -> Sqrt, keyed by the Sqrt output."""
    consumers, constants = {}, {t.name: t for t in graph.initializer}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
        if node.op_type == "Constant" and node.attribute[0].name == "value":
            constants[node.output[0]] = node.attribute[0].t

    def scalar(name):
        if name not in constants or math.prod(constants[name].dims) != 1:
            return None
        return float(onnx.numpy_helper.to_array(constants[name], str(base_dir)).reshape(-1)[0])

    def only_consumer(node, op_type):
        users = consumers.get(node.output[0], [])
        return users[0] if len(users) == 1 and users[0].op_type == op_type else None

    found = {}
    for power in graph.node:
        if power.op_type != "Pow" or scalar(power.input[1]) != 2:
            continue
        mean = only_consumer(power, "ReduceMean")
        add = mean and only_consumer(mean, "Add")
        root = add and only_consumer(add, "Sqrt")
        if root:
            slot = 1 if add.input[0] == mean.output[0] else 0
            epsilon = scalar(add.input[slot])
            if epsilon is not None:
                found[root.output[0]] = (power.output[0], mean.output[0], add.output[0], slot, epsilon)
    return found


def keep_variance_fp32(graph, found):
    """Squared activations can exceed FP16's 65,504, so compute layer norm variance in FP32.

    The converter's node_block_list is not used: it silently skips tensors without value_info.
    """
    producers = {name: node for node in graph.node for name in node.output}
    before, after, promoted = {}, {}, set()
    for index, (root_output, (squared, mean, stable, slot, epsilon)) in enumerate(found.items()):
        prefix = f"td_fp16_variance_{index}"
        power, add, root = producers[squared], producers[stable], producers[root_output]
        graph.initializer.extend([
            onnx.numpy_helper.from_array(np.array(2, np.float32), prefix + "_exponent"),
            onnx.numpy_helper.from_array(np.array(epsilon, np.float32), prefix + "_epsilon")])
        before[squared] = onnx.helper.make_node(
            "Cast", [power.input[0]], [prefix + "_input"], name=prefix + "_to_fp32", to=onnx.TensorProto.FLOAT)
        after[prefix + "_root"] = onnx.helper.make_node(
            "Cast", [prefix + "_root"], [root_output], name=prefix + "_to_fp16", to=onnx.TensorProto.FLOAT16)
        power.input[0], power.input[1] = prefix + "_input", prefix + "_exponent"
        add.input[slot] = prefix + "_epsilon"
        root.output[0] = prefix + "_root"
        promoted.update((squared, mean, stable))
    for value in graph.value_info:
        if value.name in promoted:
            value.type.tensor_type.elem_type = onnx.TensorProto.FLOAT
    ordered = []
    for node in graph.node:
        ordered += [n for n in (before.get(node.output[0]), node, after.get(node.output[0])) if n is not None]
    ordered = [onnx.NodeProto.FromString(node.SerializeToString()) for node in ordered]
    del graph.node[:]
    graph.node.extend(ordered)


def convert(relative):
    global ACTIVE_STAGE
    start = time.monotonic()
    source = (ROOT / relative).resolve()
    target = (DEST / relative).resolve()
    if not source.is_relative_to(ROOT.resolve()) or not target.is_relative_to(DEST.resolve()):
        raise ValueError("Path escapes the source or destination tree.")
    result_path = target.with_name(target.name + ".conversion.json")
    if result_path.exists():
        cached = json.loads(result_path.read_text(encoding="utf-8"))
        if cached.get("converterSha256") == CONVERTER_SHA256 and target.exists():
            return cached
    target.parent.mkdir(parents=True, exist_ok=True)
    model = onnx.load(source, load_external_data=False)
    source_signature = signatures(model)
    original_types = collections.Counter(
        onnx.TensorProto.DataType.Name(t.data_type) for t in model_tensors(model))
    if not original_types["FLOAT"] and not original_types["DOUBLE"]:
        if not target.exists():
            os.link(source, target)
        result = {"path": relative, "status": "already-fp16-or-nonfloating",
                  "sourceTensorTypes": dict(original_types), "elapsedSeconds": round(time.monotonic()-start, 3)}
    else:
        staging = target.parent / (".fp16-stage-" + uuid.uuid4().hex)
        staging.mkdir()
        ACTIVE_STAGE = staging
        staged_target = staging / target.name
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        sources = source_external(model, source)
        integers_before = integer_hashes(model)
        if original_types["DOUBLE"]:
            normalize_double(model)
        isolate_graph_outputs(model)
        statistics_nodes = []
        for index, node in enumerate(nodes(model.graph)):
            if node.op_type == "SimplifiedLayerNormalization" and len(node.output) > 1:
                # Saved normalization statistics use stash_type (FP32/FP64), not the activation type.
                if not node.name:
                    node.name = f"td_fp16_stashed_norm_{index}"
                statistics_nodes.append(node.name)
        # The converter changes tensor/value-info types but leaves existing Cast targets intact.
        for node in nodes(model.graph):
            if node.op_type == "Cast":
                for attr in node.attribute:
                    if attr.name == "to" and attr.i == onnx.TensorProto.FLOAT:
                        attr.i = onnx.TensorProto.FLOAT16
        variances = variance_epsilons(model.graph, source.parent)
        model = float16.convert_float_to_float16(
            model, keep_io_types=True, disable_shape_infer=True, check_fp16_ready=False,
            min_positive_val=1e-7, max_finite_val=65504, op_block_list=BLOCK,
            node_block_list=statistics_nodes)
        keep_variance_fp32(model.graph, variances)
        if signatures(model) != source_signature:
            raise ValueError("Conversion changed the model I/O contract.")
        if integers_before - integer_hashes(model):
            raise ValueError("Conversion changed or removed original integer tensor data.")
        ranges = write_external(model, sources, staged_target)
        onnx.save_model(model, staged_target)
        after_types = collections.Counter(
            onnx.TensorProto.DataType.Name(t.data_type) for t in model_tensors(model))
        gc.collect()
        onnx.checker.check_model(str(staged_target), full_check=True)
        staged_sidecar = staged_target.with_name(staged_target.name + ".fp16.data")
        if staged_sidecar.exists():
            os.replace(staged_sidecar, target.with_name(target.name + ".fp16.data"))
        os.replace(staged_target, target)
        staging.rmdir()
        ACTIVE_STAGE = None
        result = {
            "path": relative, "status": "converted-and-checked",
            "sourceSha256": source_hash, "sourceTensorTypes": dict(original_types),
            "outputTensorTypes": dict(after_types), "keepIoTypes": True,
            "integerTensorDataPreserved": True, "externalRanges": ranges,
            "outputGraphBytes": target.stat().st_size,
            "outputSidecarBytes": sum(p.stat().st_size for p in target.parent.glob(target.name + ".fp16.data")),
            "onnxVersion": onnx.__version__, "converterVersion": "1.16.0",
            "varianceStepsKeptFp32": len(variances),
            "checkerFullCheck": True, "checkerSchemaSource": ort_schemas.SOURCE,
            "elapsedSeconds": round(time.monotonic()-start, 3),
        }
    result["converterSha256"] = CONVERTER_SHA256
    result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    del model
    gc.collect()
    return result


def mirror_auxiliary(rows):
    tensor_files = set()
    for row in rows:
        parent = pathlib.Path(row["path"]).parent
        for location in row.get("externalLocations", []):
            tensor_files.add((ROOT / parent / location).resolve())
    for path in ROOT.rglob("*"):
        if not path.is_file() or path.suffix == ".onnx" or path.resolve() in tensor_files:
            continue
        relative = path.relative_to(ROOT)
        if any(".epc" in part or part == "benchmark-reports" for part in relative.parts):
            continue
        if path.name == "model-cache-records.json":
            continue
        target = DEST / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            os.link(path, target)
    # Already-half graphs retain their original external data without copying bytes.
    for row in rows:
        if row["tensorCounts"].get("FLOAT", 0) or row["tensorCounts"].get("DOUBLE", 0):
            continue
        for location in row.get("externalLocations", []):
            source = ROOT / pathlib.Path(row["path"]).parent / location
            target = DEST / pathlib.Path(row["path"]).parent / location
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                os.link(source, target)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    rows = json.loads((OUT / "inventory.json").read_text(encoding="utf-8"))
    mirror_auxiliary(rows)
    selected = sys.argv[1:]
    if selected:
        rows = [row for row in rows if any(token.lower() in row["path"].lower() for token in selected)]
    # Qualify the failing quantized aligner and large TTS bundles first.
    priority = ["qwen3-forced-aligner", "Qwen3-TTS-12Hz-1.7B", "qwen3-asr", "silero-vad"]
    rows.sort(key=lambda row: next((i for i, text in enumerate(priority) if text.lower() in row["path"].lower()), len(priority)))
    for i, row in enumerate(rows, 1):
        if i == 1 or i % 10 == 0:
            headroom = pool_free()
            if headroom < RESERVE:
                raise SystemExit(f"Storage pool reserve reached: {headroom} bytes free.")
        try:
            print(f"{i}/{len(rows)} START {row['path']}", flush=True)
            result = convert(row["path"])
            print(f"{i}/{len(rows)} {row['path']}: {result['status']} {result['elapsedSeconds']}s", flush=True)
        except Exception as exc:
            error = {"path": row["path"], "status": "conversion-failed",
                     "error": str(exc), "traceback": traceback.format_exc()}
            (OUT / ("error-" + hashlib.sha256(row["path"].encode()).hexdigest()[:12] + ".json")).write_text(
                json.dumps(error, indent=2), encoding="utf-8")
            if ACTIVE_STAGE is not None:
                stage = ACTIVE_STAGE.resolve()
                assert stage.is_relative_to(DEST.resolve()) and stage.name.startswith(".fp16-stage-")
                for generated in stage.iterdir():
                    assert generated.is_file() and generated.resolve().is_relative_to(stage)
                    generated.unlink()
                stage.rmdir()
                ACTIVE_STAGE = None
            print(f"{i}/{len(rows)} {row['path']}: FAILED {exc}", flush=True)
