"""Specialize the pinned Silero VAD export for Trackdub's 16 kHz stream.

Usage: python specialize-silero-vad-rtx.py source.onnx model_windows_rtx.onnx
Requires onnx==1.20.1.
"""

import argparse
import hashlib
from pathlib import Path

import onnx
from onnx import helper


SOURCE_SHA256 = "a4a068cd6cf1ea8355b84327595838ca748ec29a25bc91fc82e6c299ccdc5808"
BRANCHES = {
    "If_0": "then_branch",
    "If_0_then_branch__Inline_0__/If": "then_branch",
    "If_0_then_branch__Inline_0__/If_1": "else_branch",
    "If_0_then_branch__Inline_0__/If_2": "else_branch",
    "If_0_then_branch__Inline_0__/If_5": "else_branch",
    "If_0_then_branch__Inline_0__/If_11": "then_branch",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve() == args.source.resolve():
        parser.error("Output must be different from the source graph.")
    if hashlib.sha256(args.source.read_bytes()).hexdigest() != SOURCE_SHA256:
        parser.error("The source SHA-256 does not match the pinned Silero export.")

    model = onnx.load(args.source)
    graph = model.graph
    for value, shape in zip(graph.input[:2], [(1, 512), (2, 1, 128)], strict=True):
        for dimension, size in zip(value.type.tensor_type.shape.dim, shape, strict=True):
            dimension.dim_value = size

    # Each choice is fixed by the 16 kHz sample rate and the single-stream dimensions.
    while any(node.op_type == "If" for node in graph.node):
        nodes = []
        for node in graph.node:
            if node.op_type != "If":
                nodes.append(node)
                continue
            branch = next(attr.g for attr in node.attribute if attr.name == BRANCHES[node.name])
            graph.initializer.extend(branch.initializer)
            nodes.extend(branch.node)
            for branch_output, output_name in zip(branch.output, node.output, strict=True):
                nodes.append(helper.make_node("Identity", [branch_output.name], [output_name]))
        del graph.node[:]
        graph.node.extend(nodes)

    live = {value.name for value in graph.output}
    reachable = []
    for node in reversed(graph.node):
        if live.intersection(node.output):
            reachable.append(node)
            live.update(node.input)
    del graph.node[:]
    graph.node.extend(reversed(reachable))
    del graph.value_info[:]

    # Keep the input name and rank passed by the Trackdub Silero adapter.
    graph.input[2].type.tensor_type.shape.dim.add().dim_value = 1
    onnx.checker.check_model(model, full_check=True)
    onnx.save_model(model, args.output)


if __name__ == "__main__":
    main()
