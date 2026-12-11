"""Print each distinct external-data location referenced by the ONNX graph at argv[1]."""
import sys

import onnx

ATTR = onnx.AttributeProto


def graph_tensors(graph):
    # Weights can also live in Constant/attribute tensors and in If/Loop/Scan subgraphs.
    yield from graph.initializer
    for node in graph.node:
        for attr in node.attribute:
            yield from attribute_tensors(attr)


def attribute_tensors(attr):
    if attr.type == ATTR.TENSOR:
        yield attr.t
    elif attr.type == ATTR.TENSORS:
        yield from attr.tensors
    elif attr.type == ATTR.GRAPH:
        yield from graph_tensors(attr.g)
    elif attr.type == ATTR.GRAPHS:
        for sub in attr.graphs:
            yield from graph_tensors(sub)


def location(tensor):
    return next((entry.value for entry in tensor.external_data if entry.key == "location"), "")


model = onnx.load(sys.argv[1], load_external_data=False)
seen = []
for tensor in graph_tensors(model.graph):
    loc = location(tensor)
    if loc and loc not in seen:
        seen.append(loc)
        print(loc)
