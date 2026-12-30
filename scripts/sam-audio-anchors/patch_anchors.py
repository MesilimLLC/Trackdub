"""Expose the existing trained SAM-Audio anchor branch, without changing weights."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper, external_data_helper

if not __debug__:
    raise RuntimeError("Do not disable verification assertions.")

PINS = {
    "small": {
        "revision": "8741c36ed6a9775607723d7e74e192ddee96edb2",
        "checkpoint": "8c44fda9821fd9f2ec8977304e3c0f55290d9eacb6bbf25b4b8fb1f69c2a8c06",
        "graph": "2295a3a618e52474374501d3f801702074b7c95143b38fc5a10970b470b4b170",
        "data": "4007801ebf897540d2e7cf726a026dbde301b012179fc67d0cfbf7c6927629fa",
        "batch": "batch",
        "alignment": "mul_18",
        "projection": "val_101",
        "old_inputs": ["noisy", "features", "text", "time"],
    },
    "small-tv": {
        "revision": "a59ae1adc45df4d93d4ad38c7706574702897e3e",
        "checkpoint": "1a9693b235efc3176986664dac349eb64022c7468cf8d4195954490a2457e6a9",
        "graph": "a619572c0aab763de0bf556ecaab1df97cbfaadf4293c54f44e60ffb747d1f5f",
        "data": "9d07d9864faf710dcafdeea47f386f277e137acab98e4d2044e75417f5d4beaf",
        "batch": 1,
        "alignment": "zeros_like",
        "projection": "val_31",
        "old_inputs": ["noisy", "features", "text", "attention_mask", "video", "time"],
    },
}

def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()

def one(items):
    result=list(items)
    if len(result)!=1:
        raise ValueError(f"expected exactly one, got {len(result)}")
    return result[0]

def load_initializer(m, source, name):
    ini=one(x for x in m.graph.initializer if x.name ==name)
    if ini.data_location == TensorProto.EXTERNAL:
        external_data_helper.load_external_data_for_tensor(ini, str(source))
    return numpy_helper.to_array(ini)

def verified_checkpoint(m, folder, checkpoint, projection_name):
    import torch
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    embed = state["embed_anchors.embed.weight"].float().numpy()
    projection = state["embed_anchors.proj.weight"].float().numpy().T
    gate = state["embed_anchors.gate"].float().tanh().numpy()
    source_embed=load_initializer(m, folder, "model.embed_anchors.embed.weight")
    source_proj=load_initializer(m, folder, projection_name)
    source_gate=load_initializer(m, folder, "tanh_1")
    np.testing.assert_array_equal(source_embed, embed)
    np.testing.assert_array_equal(source_proj, projection)
    np.testing.assert_allclose(source_gate, gate, rtol=1e-7, atol=1e-7)
    assert np.count_nonzero(source_embed[3])==0, "padding row must be exactly zero"
    result = {
      "checkpoint_sha256": sha(checkpoint),
      "embedding_shape": list(embed.shape),
      "projection_shape": list(projection.shape),
      "tanh_gate": float(source_gate[0]),
      "null_pos_neg_l2": [float(np.linalg.norm(emb)) for emb in embed],
      "projection_max_abs_delta":float(np.max(np.abs(source_proj-projection))),
      "gate_max_abs_delta":float(np.max(np.abs(source_gate-gate))),
      "embed_max_abs_delta":float(np.max(np.abs(source_embed-embed))),
    }
    return result

def patch(variant, source, checkpoint, out):
    pin=PINS[variant]
    graph=source/"dit_step.onnx"
    data=source/"dit_step.onnx.data"
    source_hashes={"graph":sha(graph),"data":sha(data)}
    print(variant,"source hashes",source_hashes,flush=True)
    assert all(pin[k]==source_hashes[k] for k in source_hashes), "unrecognized source graph or data"
    if sha(checkpoint)!=pin["checkpoint"]:
        raise ValueError("Unrecognized Meta checkpoint")
    m = onnx.load(graph, load_external_data=False)
    expected_inputs=pin["old_inputs"]
    assert [v.name for v in m.graph.input]==expected_inputs
    assert [v.name for v in m.graph.output]==["velocity"]
    # Verify exact pinned branch and source-trained embedding/projection.
    gather=one(n for n in m.graph.node if n.op_type=="GatherElements" and list(n.input)==["stack",pin["alignment"]] and list(n.output)==["gather"])
    assert [(a.name,a.i) for a in gather.attribute]==[("axis",1)]
    one(n for n in m.graph.node if n.op_type=="Gather" and list(n.input)==["model.embed_anchors.embed.weight","gather"] and list(n.output)==["embedding"])
    one(n for n in m.graph.node if n.op_type=="MatMul" and list(n.input)==["embedding",pin["projection"]] and list(n.output)==["linear_1"])
    one(n for n in m.graph.node if n.op_type=="Mul" and list(n.input)==["tanh_1","linear_1"])
    onnx.checker.check_model(str(graph))
    # Separate load for checkpoint comparisons so the patch never embeds external data in the graph.
    evidence=verified_checkpoint(onnx.load(graph,load_external_data=False),source,checkpoint,pin["projection"])
    print(variant,"trained branch evidence",evidence,flush=True)
    # Only rewire the existing dynamic GatherElements. Leave all learned nodes, native masks,
    # quantization and external tensors untouched.
    gather.input[0]="anchor_ids"
    gather.input[1]="anchor_alignment"
    m.graph.input.extend([
       helper.make_tensor_value_info("anchor_ids",TensorProto.INT64,[pin["batch"],"anchors"]),
       helper.make_tensor_value_info("anchor_alignment",TensorProto.INT64,[pin["batch"],"frames"]),
    ])
    out.mkdir(parents=True,exist_ok=False)
    shutil.copyfile(data,out/data.name)
    patched=out/graph.name
    onnx.save(m,patched)
    onnx.checker.check_model(str(patched))
    original=onnx.load(graph,load_external_data=False)
    # Force structural proof: reverse two edits and compare all raw protobuf fields.
    check=onnx.load(patched,load_external_data=False)
    changed=one(n for n in check.graph.node if n.op_type=="GatherElements" and list(n.input)==["anchor_ids","anchor_alignment"])
    changed.input[0]="stack"; changed.input[1]=pin["alignment"]
    del check.graph.input[-2:]
    assert check.SerializeToString()==original.SerializeToString(), "unexpected graph modifications"
    result={
        "variant": variant,
        "source_revision":pin["revision"],
        "meta_source_revision":"bb4c6999d2677c7402360e426afc01ddfad6dce0",
        "source_sha256":source_hashes,
        "export_sha256":{"graph":sha(patched),"data":sha(out/data.name)},
        "checkpoint_verification":evidence,
        "graph_inputs": [v.name for v in m.graph.input],
        "anchor_ids":{"dtype":"int64","shape":[pin["batch"],"anchors"],"values":{"null":0,"positive":1,"negative":2,"padding":3}},
        "anchor_alignment":{"dtype":"int64","shape":[pin["batch"],"frames"],"values":"index into anchor_ids","hop_samples":1920,"sample_rate":48000},
        "unanchored":{"anchor_ids":[0,3],"anchor_alignment":"all zeros"},
        "other_graph_bytes_unchanged":True,
        "external_data_unchanged":sha(out/data.name)==source_hashes["data"],
        "onnx_checker_pass":True,
    }
    (out/"patch-evidence.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("variant",choices=PINS)
    p.add_argument("source",type=Path)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    patch(args.variant,args.source,args.checkpoint,args.out)
