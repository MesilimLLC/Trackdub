"""Exit 2 when any ONNX graph under argv[1] contains an EPContext node."""
import pathlib
import sys

try:
    import onnx
except ImportError:
    print("the onnx Python package is required", file=sys.stderr)
    sys.exit(3)


def subgraphs(node):
    for attr in node.attribute:
        if attr.type == onnx.AttributeProto.GRAPH:
            yield attr.g
        elif attr.type == onnx.AttributeProto.GRAPHS:
            yield from attr.graphs


def walk(nodes):
    # EPContext can sit inside If/Loop/Scan subgraphs or local functions, not only at top level.
    pending = list(nodes)
    while pending:
        node = pending.pop()
        yield node
        for graph in subgraphs(node):
            pending.extend(graph.node)


def has_epcontext(model):
    node_lists = [model.graph.node] + [function.node for function in model.functions]
    return any(node.op_type == "EPContext" for nodes in node_lists for node in walk(nodes))


for path in pathlib.Path(sys.argv[1]).rglob("*.onnx"):
    if has_epcontext(onnx.load(str(path), load_external_data=False)):
        print(f"EPContext node found in {path.name}")
        sys.exit(2)
