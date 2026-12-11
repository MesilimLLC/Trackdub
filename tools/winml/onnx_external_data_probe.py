"""List the distinct external-data locations of the ONNX graph at argv[1].

With ``--rewrite OLD=NEW ...`` the graph's external-data locations are rewritten in place
instead, so a graph staged at a different depth keeps pointing at its staged sidecars.
With ``--float-types`` the distinct floating-point tensor element types are printed.
"""
import sys

import onnx

ATTR = onnx.AttributeProto


def sparse_tensors(sparse):
    yield sparse.values
    yield sparse.indices


def graph_tensors(graph):
    # Weights can also live in sparse initializers, Constant/attribute tensors and in
    # If/Loop/Scan subgraphs.
    yield from graph.initializer
    for sparse in graph.sparse_initializer:
        yield from sparse_tensors(sparse)
    for node in graph.node:
        for attr in node.attribute:
            yield from attribute_tensors(attr)


def sparse_list_tensors(sparses):
    for sparse in sparses:
        yield from sparse_tensors(sparse)


def subgraph_list_tensors(graphs):
    for sub in graphs:
        yield from graph_tensors(sub)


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


def location_entries(tensor):
    return [entry for entry in tensor.external_data if entry.key == "location"]


def list_locations(model):
    seen = []
    for tensor in graph_tensors(model.graph):
        for entry in location_entries(tensor):
            if entry.value and entry.value not in seen:
                seen.append(entry.value)
                print(entry.value)


def rewrite_locations(model, path, pairs):
    mapping = dict(pair.split("=", 1) for pair in pairs)
    for tensor in graph_tensors(model.graph):
        for entry in location_entries(tensor):
            entry.value = mapping.get(entry.value, entry.value)
    onnx.save(model, path)


FLOAT_TYPES = {
    onnx.TensorProto.FLOAT: "float32",
    onnx.TensorProto.FLOAT16: "float16",
    onnx.TensorProto.BFLOAT16: "bfloat16",
    onnx.TensorProto.DOUBLE: "float64",
}


def list_float_types(model):
    found = {FLOAT_TYPES[t.data_type] for t in graph_tensors(model.graph) if t.data_type in FLOAT_TYPES}
    for name in sorted(found):
        print(name)


graph_path = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else ""
loaded = onnx.load(graph_path, load_external_data=False)
if mode == "--rewrite":
    rewrite_locations(loaded, graph_path, sys.argv[3:])
elif mode == "--float-types":
    list_float_types(loaded)
else:
    list_locations(loaded)
