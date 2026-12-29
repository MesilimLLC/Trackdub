"""Local developer FP16 candidate conversion. Not a shipping approval."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import onnx
from onnx import TensorProto, helper
from onnxconverter_common import float16


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def repair_narrowing_casts(graph):
    """Keep the original FP32 Cast operation then explicitly narrow when annotated FP16.

    onnxconverter_common may change value_info to FLOAT16 while leaving a source
    Cast's 'to' attribute at FLOAT. ORT rejects that inconsistency. Restrict the
    repair to this precise mismatch; leave integer/control flow casts alone.
    """
    metadata = {
        value.name: value
        for value in [*graph.graph.value_info, *graph.graph.input, *graph.graph.output]
    }
    nodes = []
    repaired = []
    names = {name for node in graph.graph.node for name in [*node.input, *node.output]}
    names.update(metadata)
    for node in graph.graph.node:
        if node.op_type == "Cast" and len(node.output) == 1:
            target = next((a for a in node.attribute if a.name == "to"), None)
            original = node.output[0]
            value = metadata.get(original)
            if (target is not None and target.i == TensorProto.FLOAT and value is not None
                    and value.type.tensor_type.elem_type == TensorProto.FLOAT16):
                intermediate = original + "__fp32_before_narrowing"
                if intermediate in names:
                    raise ValueError(f"Cast repair tensor name already exists: {intermediate}")
                names.add(intermediate)
                old_type = copy.deepcopy(value)
                old_type.name = intermediate
                old_type.type.tensor_type.elem_type = TensorProto.FLOAT
                graph.graph.value_info.append(old_type)
                node.output[0] = intermediate
                nodes.append(node)
                nodes.append(helper.make_node("Cast", [intermediate], [original],
                    name=node.name + "__narrow_fp16", to=TensorProto.FLOAT16))
                repaired.append(node.name)
                continue
        nodes.append(node)
    del graph.graph.node[:]
    graph.graph.node.extend(nodes)
    return repaired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    source = args.model.resolve(strict=True)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    # Infer shapes before loading external raw data to avoid serializing a multi-GB proto.
    model = onnx.load(str(source), load_external_data=False)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=False, data_prop=False)
    # ONNX itself verifies external path safety (including hardlinks); use an
    # independent verified staging copy rather than bypassing that check.
    onnx.external_data_helper.load_external_data_for_model(model, str(source.parent))
    onnx.external_data_helper.convert_model_from_external_data(model)
    blocked = list(dict.fromkeys(float16.DEFAULT_OP_BLOCK_LIST
                                + ["LayerNormalization", "InstanceNormalization"]))
    model = float16.convert_float_to_float16(
        model, keep_io_types=True, disable_shape_infer=True,
        op_block_list=blocked, max_finite_val=65504.0)
    casts = repair_narrowing_casts(model)
    target = output / "unet_fp16.onnx"
    data = output / "unet_fp16.data"
    onnx.save_model(model, str(target), save_as_external_data=True,
                    all_tensors_to_one_file=True, location=data.name,
                    size_threshold=1024, convert_attribute=False)
    onnx.checker.check_model(str(target))
    report = {
        "sourceGraphSha256": digest(source), "graphSha256": digest(target),
        "dataSha256": digest(data), "dataBytes": data.stat().st_size,
        "repairedCastCount": len(casts), "repairedCasts": casts,
        "blockedOps": blocked, "productionQualified": False,
    }
    (output / "fp16-conversion.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "repairedCasts"}))


if __name__ == "__main__":
    main()
