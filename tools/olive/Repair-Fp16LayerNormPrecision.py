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
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def _is_fp16_dtype(dtype: int) -> bool:
    return dtype == TensorProto.FLOAT16


def _promote_scalar_initializer(
    graph: onnx.GraphProto,
    tensor_name: str,
    init_by_name: Dict[str, onnx.TensorProto],
    promoted_inits: Set[str],
) -> bool:
    """Promote an inline FP16 scalar/small initializer used by Pow/Add inside LayerNorm to FP32."""
    init = init_by_name.get(tensor_name)
    if init is None or tensor_name in promoted_inits:
        return init is not None and init.data_type == TensorProto.FLOAT
    if init.data_type == TensorProto.FLOAT:
        return True
    if init.data_type != TensorProto.FLOAT16:
        return False
    # Never mutate external-data tensors in place.
    if init.data_location == TensorProto.EXTERNAL:
        return False
    arr = numpy_helper.to_array(init)
    if arr.size > 16:
        return False
    arr32 = arr.astype(np.float32)
    new_init = numpy_helper.from_array(arr32, name=init.name)
    idx = list(graph.initializer).index(init)
    graph.initializer[idx].CopyFrom(new_init)
    init_by_name[tensor_name] = graph.initializer[idx]
    promoted_inits.add(tensor_name)
    return True


def _promote_constant_node_to_fp32(
    node: onnx.NodeProto,
) -> bool:
    for attr in node.attribute:
        if attr.name == "value" and attr.type == onnx.AttributeProto.TENSOR:
            t = attr.t
            if t.data_type == TensorProto.FLOAT:
                return True
            if t.data_type == TensorProto.FLOAT16 and t.data_location != TensorProto.EXTERNAL:
                arr = numpy_helper.to_array(t)
                if arr.size <= 16:
                    t.CopyFrom(numpy_helper.from_array(arr.astype(np.float32), name=t.name))
                    return True
    return False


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

    # Skip if graph already has no FP16 LayerNorm chains or uses fused LayerNormalization.
    init_by_name: Dict[str, onnx.TensorProto] = {init.name: init for init in graph.initializer}
    producers: Dict[str, onnx.NodeProto] = {}
    value_info_types: Dict[str, int] = {}
    for vi in list(graph.input) + list(graph.value_info) + list(graph.output):
        if vi.type.HasField("tensor_type"):
            value_info_types[vi.name] = vi.type.tensor_type.elem_type
    for n in graph.node:
        for out in n.output:
            if out:
                producers[out] = n

    chains = _find_layernorm_chains(graph)
    if not chains:
        print(f"SKIP (no decomposed LayerNorm chains): {path}")
        return 0

    # Collect edges to remove stale value_info for and track already-created Cast-to-FP32 nodes.
    edges_to_clear: Set[str] = set()
    cast_to_fp32_by_input: Dict[str, str] = {}
    promoted_inits: Set[str] = set()
    repaired = 0
    new_nodes: List[onnx.NodeProto] = []
    insert_before: Dict[int, List[onnx.NodeProto]] = {}
    insert_after: Dict[int, List[onnx.NodeProto]] = {}
    node_index: Dict[int, int] = {id(n): i for i, n in enumerate(graph.node)}

    for r1, sub, pow_node, r2, add_node, sq_node, div_node in chains:
        x_name = r1.input[0]
        # Skip chains already running in FP32.
        if value_info_types.get(pow_node.output[0]) == TensorProto.FLOAT:
            continue
        if value_info_types.get(r1.output[0]) == TensorProto.FLOAT:
            continue

        # Check Pow exponent & Add epsilon can be promoted to FP32 cleanly.
        exp_name = pow_node.input[1] if len(pow_node.input) >= 2 else ""
        eps_name = add_node.input[1] if len(add_node.input) >= 2 else ""

        def ensure_scalar_fp32(sname: str) -> bool:
            if sname in init_by_name:
                return _promote_scalar_initializer(graph, sname, init_by_name, promoted_inits)
            p = producers.get(sname)
            if p is not None and p.op_type == "Constant":
                ok = _promote_constant_node_to_fp32(p)
                if ok:
                    edges_to_clear.add(sname)
                return ok
            return True  # Non-initializer edge (handled only if already scalar FP32)

        if not ensure_scalar_fp32(exp_name) or not ensure_scalar_fp32(eps_name):
            continue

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
