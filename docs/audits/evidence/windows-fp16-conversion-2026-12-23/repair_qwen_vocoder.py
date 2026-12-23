"""Repair the rotary frequencies in the first published Qwen3-TTS 1.7B CustomVoice vocoder.

The result is published as revision 35ee83c8c801698777eb5fbfc4fd889a5c098b68.

Usage: repair_qwen_vocoder.py <published vocoder.onnx> <repaired vocoder.onnx>
"""
import hashlib
import pathlib
import sys

import numpy as np
import onnx

PUBLISHED_SHA256 = "3c78ec93a259bdbbbee9b9486247e3447e84aa2dad47819d85eb0000a664b577"
CONSTANT = "onnx::Expand_551"


def rotary_frequencies(dim=64, theta=10000.0):
    return (1 / theta ** (np.arange(0, dim, 2, dtype=np.float32) / dim)).astype(np.float32)


def repair(model, name=CONSTANT):
    tensors = [t for t in model.graph.initializer if t.name == name]
    tensors += [n.attribute[0].t for n in model.graph.node if n.op_type == "Constant" and n.output[0] == name]
    if len(tensors) != 1 or list(tensors[0].dims) != [1, 32, 1]:
        raise ValueError(f"Expected one [1, 32, 1] constant named {name}.")
    expected = rotary_frequencies().reshape(1, 32, 1)
    if np.array_equal(onnx.numpy_helper.to_array(tensors[0]), expected):
        raise ValueError("The rotary frequencies are already correct.")
    tensors[0].CopyFrom(onnx.numpy_helper.from_array(expected, tensors[0].name))


if __name__ == "__main__":
    source, target = map(pathlib.Path, sys.argv[1:])
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != PUBLISHED_SHA256:
        raise SystemExit("The source is not the published vocoder this repair was written for.")
    if target.exists():
        raise SystemExit(f"{target} already exists.")
    model = onnx.load_from_string(data)
    repair(model)
    target.write_bytes(model.SerializeToString())
    print(hashlib.sha256(target.read_bytes()).hexdigest())
