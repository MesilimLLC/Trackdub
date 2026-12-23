import collections
import gc
import json
import pathlib
import time
import onnx

ROOT = pathlib.Path(r"D:\Trackdub\model-cache")
OUT = pathlib.Path(r"D:\Temp\td-fp16-conversion-60d24d7d")


def graph_tensors(graph):
    yield from graph.initializer
    for sparse in graph.sparse_initializer:
        yield sparse.values
        yield sparse.indices
    for node in graph.node:
        yield from node_tensors(node)


def node_tensors(node):
    for attr in node.attribute:
        if attr.type == onnx.AttributeProto.TENSOR:
            yield attr.t
        elif attr.type == onnx.AttributeProto.TENSORS:
            yield from attr.tensors
        elif attr.type == onnx.AttributeProto.SPARSE_TENSOR:
            yield attr.sparse_tensor.values
            yield attr.sparse_tensor.indices
        elif attr.type == onnx.AttributeProto.SPARSE_TENSORS:
            for sparse in attr.sparse_tensors:
                yield sparse.values
                yield sparse.indices
        elif attr.type == onnx.AttributeProto.GRAPH:
            yield from graph_tensors(attr.g)
        elif attr.type == onnx.AttributeProto.GRAPHS:
            for subgraph in attr.graphs:
                yield from graph_tensors(subgraph)


def model_tensors(model):
    yield from graph_tensors(model.graph)
    for function in model.functions:
        for node in function.node:
            yield from node_tensors(node)


def nodes(graph):
    for node in graph.node:
        yield node
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                yield from nodes(attr.g)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for subgraph in attr.graphs:
                    yield from nodes(subgraph)


def inspect(path):
    start = time.monotonic()
    model = onnx.load(path, load_external_data=False)
    counts = collections.Counter()
    elements = collections.Counter()
    external = []
    external_bytes = 0
    for tensor in model_tensors(model):
        dtype = onnx.TensorProto.DataType.Name(tensor.data_type)
        counts[dtype] += 1
        count = 1
        for dim in tensor.dims:
            count *= dim
        elements[dtype] += count
        if tensor.data_location == onnx.TensorProto.EXTERNAL:
            fields = {p.key: p.value for p in tensor.external_data}
            location = fields["location"]
            resolved = (path.parent / location).resolve()
            if not resolved.is_relative_to(ROOT.resolve()):
                raise ValueError(f"External data escapes cache: {location}")
            if not resolved.is_file():
                raise FileNotFoundError(resolved)
            external.append(location)
            external_bytes += int(fields.get("length", resolved.stat().st_size))
    result = {
        "path": str(path.relative_to(ROOT)),
        "graphBytes": path.stat().st_size,
        "tensorCounts": dict(counts),
        "elementCounts": dict(elements),
        "externalLocations": sorted(set(external)),
        "referencedExternalBytes": external_bytes,
        "functions": len(model.functions),
        "customOps": sorted(set(f"{n.domain}:{n.op_type}" for n in nodes(model.graph) if n.domain not in ("", "ai.onnx"))),
        "estimatedFloatBytesSaved": elements["FLOAT"] * 2,
        "elapsedSeconds": round(time.monotonic()-start, 3),
    }
    del model
    gc.collect()
    return result


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    files = sorted(p for p in ROOT.rglob("*.onnx")
                   if "benchmark-reports" not in p.parts
                   and not any(".epc" in part for part in p.relative_to(ROOT).parts))
    rows = []
    for i, path in enumerate(files, 1):
        try:
            row = inspect(path)
        except Exception as exc:
            row = {"path": str(path.relative_to(ROOT)), "error": str(exc)}
        rows.append(row)
        (OUT / "inventory.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"{i}/{len(files)} {row['path']} floats={row.get('tensorCounts',{}).get('FLOAT',0)} "
              f"half={row.get('tensorCounts',{}).get('FLOAT16',0)} error={row.get('error','')}", flush=True)
