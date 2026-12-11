"""List the distinct external-data locations of the ONNX graph at argv[1].

Other modes:
  --rewrite OLD NEW [OLD NEW ...]  rewrite external-data locations in place, so a graph
                                   staged at a different depth points at its staged sidecars.
  --precision-report               print every reason the graph is not plain fp32: non-fp32
                                   floating-point element types (weights, inputs, outputs,
                                   value_info, subgraphs) and quantization operators.
"""
import sys

import onnx

ATTR = onnx.AttributeProto
TENSOR = onnx.TensorProto

QUANTIZATION_OPS = {
    "QuantizeLinear", "DequantizeLinear", "DynamicQuantizeLinear", "MatMulInteger",
    "ConvInteger", "MatMulNBits", "GatherBlockQuantized", "QAttention", "QGemm",
    "DynamicQuantizeMatMul",
}
FLOATING_TYPES = {
    getattr(TENSOR, name): name.lower()
    for name in ("FLOAT16", "BFLOAT16", "DOUBLE", "FLOAT8E4M3FN", "FLOAT8E4M3FNUZ",
                 "FLOAT8E5M2", "FLOAT8E5M2FNUZ", "FLOAT4E2M1")
    if hasattr(TENSOR, name)
}


def sparse_tensors(sparse):
    yield sparse.values
    yield sparse.indices


def sparse_list_tensors(sparses):
    for sparse in sparses:
        yield from sparse_tensors(sparse)


def subgraph_list_tensors(graphs):
    for sub in graphs:
        yield from graph_tensors(sub)


def graph_tensors(graph):
    # Weights can also live in sparse initializers, Constant/attribute tensors and in
    # If/Loop/Scan subgraphs.
    yield from graph.initializer
    yield from sparse_list_tensors(graph.sparse_initializer)
    for node in graph.node:
        for attr in node.attribute:
            yield from attribute_tensors(attr)


ATTRIBUTE_TENSORS = {
    ATTR.TENSOR: lambda attr: [attr.t],
    ATTR.TENSORS: lambda attr: attr.tensors,
    ATTR.SPARSE_TENSOR: lambda attr: sparse_tensors(attr.sparse_tensor),
    ATTR.SPARSE_TENSORS: lambda attr: sparse_list_tensors(attr.sparse_tensors),
    ATTR.GRAPH: lambda attr: graph_tensors(attr.g),
    ATTR.GRAPHS: lambda attr: subgraph_list_tensors(attr.graphs),
}


def attribute_tensors(attr):
    walk = ATTRIBUTE_TENSORS.get(attr.type)
    if walk is not None:
        yield from walk(attr)


def all_graphs(graph):
    yield graph
    for node in graph.node:
        for attr in node.attribute:
            subgraphs = [attr.g] if attr.type == ATTR.GRAPH else list(attr.graphs)
            for sub in subgraphs:
                yield from all_graphs(sub)


def location_entries(tensor):
    return [entry for entry in tensor.external_data if entry.key == "location"]


def list_locations(model):
    seen = []
    for tensor in graph_tensors(model.graph):
        for entry in location_entries(tensor):
            if entry.value and entry.value not in seen:
                seen.append(entry.value)
                print(entry.value)


def rewrite_locations(model, path, values):
    # Old and new locations travel as separate arguments: a location may itself contain "=".
    if len(values) % 2:
        raise SystemExit("--rewrite needs OLD NEW pairs")
    mapping = dict(zip(values[::2], values[1::2]))
    for tensor in graph_tensors(model.graph):
        for entry in location_entries(tensor):
            entry.value = mapping.get(entry.value, entry.value)
    onnx.save(model, path)


def value_info_types(graph):
    for info in [*graph.input, *graph.output, *graph.value_info]:
        if info.type.HasField("tensor_type"):
            yield info.type.tensor_type.elem_type


def element_types(model):
    for tensor in graph_tensors(model.graph):
        yield tensor.data_type
    for graph in all_graphs(model.graph):
        yield from value_info_types(graph)


def quantization_ops(model):
    for graph in all_graphs(model.graph):
        for node in graph.node:
            if node.op_type in QUANTIZATION_OPS or node.op_type.startswith("QLinear"):
                yield node.op_type


def precision_report(model):
    findings = {FLOATING_TYPES[t] for t in element_types(model) if t in FLOATING_TYPES}
    findings.update(f"quantization-op:{op}" for op in quantization_ops(model))
    for finding in sorted(findings):
        print(finding)


graph_path = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else ""
loaded = onnx.load(graph_path, load_external_data=False)
if mode == "--rewrite":
    rewrite_locations(loaded, graph_path, sys.argv[3:])
elif mode == "--precision-report":
    precision_report(loaded)
else:
    list_locations(loaded)
