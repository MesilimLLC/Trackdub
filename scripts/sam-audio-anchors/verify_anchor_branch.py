"""Exact extracted anchor subgraph tests. Not full DiT or separation quality."""
from pathlib import Path
import argparse
import json
import hashlib
import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper,TensorProto
from patch_anchors import load_initializer, PINS

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def extract(source, destination, variant):
    path=source/"dit_step.onnx"
    model=onnx.load(path,load_external_data=False)
    nodes=list(model.graph.node)
    producers={o:n for n in nodes for o in n.output if o}
    initializers={t.name:t for t in model.graph.initializer}
    inputs={v.name:v for v in model.graph.input}
    output=next(n.output[0] for n in nodes if n.op_type=="Mul" and list(n.input)==["tanh_1","linear_1"])
    required=set()
    def collect(value):
        if value in required:
            return
        required.add(value)
        if value in producers:
            for v in producers[value].input:
                if v: collect(v)
        elif value not in initializers and value not in inputs:
            raise RuntimeError(f"no source for {value}")
    collect(output)
    selected_nodes=[n for n in nodes if any(o in required for o in n.output)]
    selected_inputs=[v for v in model.graph.input if v.name in required]
    selected_initializers=[]
    for t in model.graph.initializer:
        if t.name in required:
            arr=load_initializer(model,source,t.name)
            selected_initializers.append(onnx.numpy_helper.from_array(arr,name=t.name))
    pin=PINS[variant]
    graph=helper.make_graph(selected_nodes,"trained_anchor_slice",selected_inputs,
      [helper.make_tensor_value_info(output,TensorProto.FLOAT,[pin["batch"],"frames",1536])],
      selected_initializers)
    mini=helper.make_model(graph,opset_imports=list(model.opset_import),ir_version=model.ir_version)
    onnx.checker.check_model(mini)
    onnx.save(mini,destination)
    return [n.name for n in selected_nodes]

def check(variant, source, patched, out):
    out.mkdir(exist_ok=True,parents=True)
    o=out/"original-anchor-branch.onnx"
    p=out/"patched-anchor-branch.onnx"
    old_nodes=extract(source,o,variant)
    new_nodes=extract(patched,p,variant)
    options=ort.SessionOptions()
    options.intra_op_num_threads=1
    options.inter_op_num_threads=1
    old=ort.InferenceSession(str(o),options,providers=["CPUExecutionProvider"])
    new=ort.InferenceSession(str(p),options,providers=["CPUExecutionProvider"])
    evidence=[]
    for frames in [8,25,37,73]:
        f=np.random.default_rng(frames).normal(size=(1,frames,128)).astype(np.float32)
        ids=np.array([[0,3]],np.int64); alignment=np.zeros((1,frames),np.int64)
        before=old.run(None,{"features":f})[0]
        after=new.run(None,{"anchor_ids":ids,"anchor_alignment":alignment})[0]
        assert np.array_equal(before,after)
        span_ids=np.array([[0,3,1,2]],np.int64)
        span_align=alignment.copy()
        span_align[:,1:3]=2
        span_align[:,4:6]=3
        span_align[:,-1:]=1
        anchored=new.run(None,{"anchor_ids":span_ids,"anchor_alignment":span_align})[0]
        # Empty/unchanged frames equal null; final padding row contributes exactly zero.
        np.testing.assert_array_equal(anchored[:,[0,3]],before[:,[0,3]])
        assert np.count_nonzero(anchored[:,-1])==0
        assert np.linalg.norm(anchored[:,1]-before[:,1])>0
        assert np.linalg.norm(anchored[:,4]-before[:,4])>0
        # Input contract is ID lookup, not frame-local integer directly. Reorder anchor IDs, remap alignment.
        perm_ids=np.array([[3,2,0,1]],np.int64)
        perm_align=np.array([2,0,3,1],np.int64)[span_align]
        perm=new.run(None,{"anchor_ids":perm_ids,"anchor_alignment":perm_align})[0]
        np.testing.assert_array_equal(anchored,perm)
        evidence.append({
          "frames":frames,"null_bit_exact":True,
          "null_max_abs_delta":float(np.max(np.abs(before-after))),
          "positive_l2_delta":float(np.linalg.norm(anchored[:,1]-before[:,1])),
          "negative_l2_delta":float(np.linalg.norm(anchored[:,4]-before[:,4])),
          "pad_l2":float(np.linalg.norm(anchored[:,-1])),
          "anchor_id_permutation_bit_exact":True
        })
    result={"scope":"extracted trained anchor subgraph only; not full DiT or waveform",
      "variant":variant,"provider":old.get_providers(),"original_nodes":old_nodes,"patched_nodes":new_nodes,
      "original_branch_sha256":sha(o),"patched_branch_sha256":sha(p),
      "cases":evidence}
    (out/"anchor-branch-parity.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("variant",choices=PINS)
    p.add_argument("source",type=Path)
    p.add_argument("patched",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args(); check(a.variant,a.source,a.patched,a.out)
