#!/usr/bin/env python3
"""Promote decomposed FP16 LayerNorm subgraphs (ReduceMean -> Sub -> Pow -> ReduceMean
-> Add -> Sqrt -> Div) to FP32 inside an existing FP16 ONNX model WITHOUT touching
external weight files (.onnx_data).

Usage:
    python Repair-Fp16LayerNormPrecision.py <path/to/model.onnx> [...]
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def _scalar_tensor(
    name: str,
    init_by_name: Dict[str, onnx.TensorProto],
    producers: Dict[str, onnx.NodeProto],
):
    """Return the small inline tensor behind an initializer or Constant output, else None."""
    tensor = init_by_name.get(name)
    if tensor is None:
        node = producers.get(name)
        if node is None or node.op_type != "Constant":
            return None
        tensor = next((a.t for a in node.attribute if a.name == "value"), None)
    if tensor is None or tensor.data_location == TensorProto.EXTERNAL:
        return None
    if tensor.data_type not in (TensorProto.FLOAT16, TensorProto.FLOAT):
        return None
    return tensor if numpy_helper.to_array(tensor).size <= 16 else None


def _find_layernorm_chains(graph: onnx.GraphProto) -> List[Tuple[onnx.NodeProto, ...]]:
    """Find decomposed LayerNorm chains:
    r1=ReduceMean(x), sub=Sub(x, r1), p=Pow(sub, exp), r2=ReduceMean(p),
    add=Add(r2, eps), sq=Sqrt(add), div=Div(sub, sq).
    """
    producers: Dict[str, onnx.NodeProto] = {}
    consumers: Dict[str, List[onnx.NodeProto]] = {}
    for n in graph.node:
        for out in n.output:
            if out:
                producers[out] = n
        for inp in n.input:
            if inp:
                consumers.setdefault(inp, []).append(n)

    chains: List[Tuple[onnx.NodeProto, ...]] = []
    for sub in graph.node:
        if sub.op_type != "Sub" or len(sub.input) < 2 or len(sub.output) < 1:
            continue
        x_name, r1_out = sub.input[0], sub.input[1]
        r1 = producers.get(r1_out)
        if r1 is None or r1.op_type != "ReduceMean" or len(r1.input) < 1 or r1.input[0] != x_name:
            continue

        # Follow Sub -> Pow
        pow_node = next((c for c in consumers.get(sub.output[0], []) if c.op_type == "Pow"), None)
        if pow_node is None or len(pow_node.output) < 1:
            continue

        # Follow Pow -> ReduceMean
        r2 = next((c for c in consumers.get(pow_node.output[0], []) if c.op_type == "ReduceMean"), None)
        if r2 is None or len(r2.output) < 1:
            continue

        # Follow ReduceMean -> Add
        add_node = next((c for c in consumers.get(r2.output[0], []) if c.op_type == "Add"), None)
        if add_node is None or len(add_node.output) < 1:
            continue

        # Follow Add -> Sqrt
        sq_node = next((c for c in consumers.get(add_node.output[0], []) if c.op_type == "Sqrt"), None)
        if sq_node is None or len(sq_node.output) < 1:
            continue

        # Follow Sqrt -> Div(sub, sq)
        div_node = next(
            (
                c
                for c in consumers.get(sq_node.output[0], [])
                if c.op_type == "Div" and len(c.input) >= 2 and c.input[0] == sub.output[0] and c.input[1] == sq_node.output[0]
            ),
            None,
        )
        if div_node is None or len(div_node.output) < 1:
            continue

        chains.append((r1, sub, pow_node, r2, add_node, sq_node, div_node))
    return chains


def repair_model(path: Path) -> int:
    model = onnx.load(str(path), load_external_data=False)
    graph = model.graph

    init_by_name: Dict[str, onnx.TensorProto] = {init.name: init for init in graph.initializer}
    producers: Dict[str, onnx.NodeProto] = {}
    consumers: Dict[str, List[onnx.NodeProto]] = {}
    for n in graph.node:
        for out in n.output:
            if out:
                producers[out] = n
        for inp in n.input:
            if inp:
                consumers.setdefault(inp, []).append(n)
    graph_outputs = {o.name for o in graph.output}

    chains = _find_layernorm_chains(graph)
    if not chains:
        print(f"SKIP (no decomposed LayerNorm chains): {path}")
        return 0

    # Collect edges to remove stale value_info for and track already-created Cast-to-FP32 nodes.
    edges_to_clear: Set[str] = set()
    cast_to_fp32_by_input: Dict[str, str] = {}
    repaired = 0
    new_nodes: List[onnx.NodeProto] = []
    insert_before: Dict[int, List[onnx.NodeProto]] = {}
    insert_after: Dict[int, List[onnx.NodeProto]] = {}
    node_index: Dict[int, int] = {id(n): i for i, n in enumerate(graph.node)}

    for r1, sub, pow_node, r2, add_node, sq_node, div_node in chains:
        x_name = r1.input[0]

        # A consumer outside the chain would silently start receiving FP32.
        chain_outputs = {n.output[0] for n in (r1, sub, pow_node, r2, add_node, sq_node, div_node)}
        intermediates = [n.output[0] for n in (r1, sub, pow_node, r2, add_node, sq_node)]
        if any(
            edge in graph_outputs or any(c.output[0] not in chain_outputs for c in consumers.get(edge, []))
            for edge in intermediates
        ):
            continue

        eps_slot = 1 if add_node.input[0] == r2.output[0] else 0
        exponent = _scalar_tensor(pow_node.input[1], init_by_name, producers)
        epsilon = _scalar_tensor(add_node.input[eps_slot], init_by_name, producers)
        # Add requires matching types, so a non-FP16 epsilon means the chain is not FP16.
        if exponent is None or epsilon is None or epsilon.data_type != TensorProto.FLOAT16:
            continue

        # The originals may be shared with FP16 operators, so give this chain its own FP32 copies.
        for node, slot, tensor, label in ((pow_node, 1, exponent, "exp"), (add_node, eps_slot, epsilon, "eps")):
            name = f"ln_{label}_fp32_{repaired}"
            graph.initializer.append(
                numpy_helper.from_array(numpy_helper.to_array(tensor).astype(np.float32), name=name)
            )
            node.input[slot] = name

        # Reuse or insert Cast(x -> FP32) right before r1.
        cast_in_out = cast_to_fp32_by_input.get(x_name)
        if cast_in_out is None:
            cast_in_out = f"{x_name}_ln_fp32_{repaired}"
            cast_in_node = helper.make_node(
                "Cast",
                inputs=[x_name],
                outputs=[cast_in_out],
                to=TensorProto.FLOAT,
                name=f"Cast_ln_in_fp32_{repaired}",
            )
            insert_before.setdefault(node_index[id(r1)], []).append(cast_in_node)
            cast_to_fp32_by_input[x_name] = cast_in_out

        r1.input[0] = cast_in_out
        sub.input[0] = cast_in_out

        # Move div output to an FP32 intermediate and cast back to FP16 on the original name.
        orig_div_out = div_node.output[0]
        fp32_div_out = f"{orig_div_out}_ln_fp32_{repaired}"
        div_node.output[0] = fp32_div_out
        cast_out_node = helper.make_node(
            "Cast",
            inputs=[fp32_div_out],
            outputs=[orig_div_out],
            to=TensorProto.FLOAT16,
            name=f"Cast_ln_out_fp16_{repaired}",
        )
        insert_after.setdefault(node_index[id(div_node)], []).append(cast_out_node)

        for edge in (r1.output[0], sub.output[0], pow_node.output[0], r2.output[0], add_node.output[0], sq_node.output[0]):
            edges_to_clear.add(edge)

        repaired += 1

    if repaired == 0:
        print(f"SKIP (already FP32 or unchanged): {path}")
        return 0

    for i, node in enumerate(graph.node):
        if i in insert_before:
            new_nodes.extend(insert_before[i])
        new_nodes.append(node)
        if i in insert_after:
            new_nodes.extend(insert_after[i])

    del graph.node[:]
    graph.node.extend(new_nodes)

    kept_vi = [vi for vi in graph.value_info if vi.name not in edges_to_clear]
    del graph.value_info[:]
    graph.value_info.extend(kept_vi)

    # Write ONLY the .onnx graph protobuf — external .onnx_data files remain untouched.
    onnx.save(model, str(path))
    print(f"REPAIRED {repaired} LayerNorm chain(s) -> FP32: {path}")
    return repaired


def main(argv: List[str]) -> int:
    if len(argv) < 2:
        print("Usage: Repair-Fp16LayerNormPrecision.py <model.onnx> [...]", file=sys.stderr)
        return 2
    total = 0
    for arg in argv[1:]:
        p = Path(arg)
        if not p.is_file():
            print(f"MISSING: {p}", file=sys.stderr)
            continue
        total += repair_model(p)
    print(f"TOTAL_REPAIRED_CHAINS={total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
