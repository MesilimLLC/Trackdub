"""Sequential full-graph ONNX CPU verification, optional only when safe RAM headroom exists."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import onnxruntime as ort

def get_inputs(variant, frames):
    rng=np.random.default_rng(12030+frames)
    tokens=3
    result={
        "noisy":rng.standard_normal((1,frames,256)).astype(np.float32),
        "features":rng.standard_normal((1,frames,128)).astype(np.float32),
        "text":rng.standard_normal((1,tokens,768)).astype(np.float32),
        "time":np.array([0.5],np.float32),
    }
    if variant=="small-tv":
        result.update(attention_mask=np.array([[1,1,0]],np.int64),
                      video=rng.standard_normal((1,1024,frames)).astype(np.float32))
    return result

def run(args):
    options=ort.SessionOptions()
    options.intra_op_num_threads=args.threads
    options.inter_op_num_threads=1
    options.enable_cpu_mem_arena=False
    options.enable_mem_pattern=False
    options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.add_session_config_entry("session.disable_prepacking","1")
    start=time.perf_counter()
    session=ort.InferenceSession(str(args.graph), options, providers=["CPUExecutionProvider"])
    print("session ready",time.perf_counter()-start,session.get_providers(),flush=True)
    results={}
    for frames in args.frames:
        inputs=get_inputs(args.variant,frames)
        for mode in ["null"] if args.stage=="original" else ["null","anchored","padding"]:
            if args.stage=="patched":
                ids=np.array([[0,3,1,2]],np.int64)
                alignment=np.zeros((1,frames),np.int64)
                if mode=="anchored":
                    alignment[:,1:frames//2]=2
                    alignment[:,frames//2:-1]=3
                if mode=="padding":
                    alignment[:,-1:]=1
                inputs.update(anchor_ids=ids,anchor_alignment=alignment)
            t=time.perf_counter()
            output=session.run(["velocity"],inputs)[0]
            assert output.shape==(1,frames,256)
            assert np.isfinite(output).all()
            results[f"{mode}_{frames}"]=output
            print(mode,frames,time.perf_counter()-t,flush=True)
    np.savez_compressed(args.out,**results)

def compare(args):
    original=np.load(args.original)
    patched=np.load(args.patched)
    evidence=[]
    for frames in args.frames:
        ref=original[f"null_{frames}"]
        same=patched[f"null_{frames}"]
        p=patched[f"padding_{frames}"]
        a=patched[f"anchored_{frames}"]
        np.testing.assert_allclose(ref,same,rtol=1e-6,atol=1e-6)
        assert np.linalg.norm(a-ref)>0
        assert np.linalg.norm(p-ref)>0
        evidence.append({"frames":frames,"null_bit_exact":bool(np.array_equal(ref,same)),
                         "null_max_abs_delta":float(np.max(np.abs(ref-same))),
                         "anchor_velocity_l2_delta":float(np.linalg.norm(a-ref)),
                         "padding_velocity_l2_delta":float(np.linalg.norm(p-ref))})
    result={"scope":"full DiT step, seeded synthetic inputs (not decoded waveform quality)","cases":evidence,
            "onnxruntime":ort.__version__,"provider":"CPUExecutionProvider"}
    args.out.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="stage",required=True)
    for stage in ["original","patched"]:
        p=sub.add_parser(stage)
        p.add_argument("variant",choices=["small","small-tv"])
        p.add_argument("graph",type=Path)
        p.add_argument("out",type=Path)
        p.add_argument("--frames",nargs="+",type=int,default=[8,25])
        p.add_argument("--threads",type=int,default=2)
    p=sub.add_parser("compare")
    p.add_argument("original",type=Path)
    p.add_argument("patched",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--frames",nargs="+",type=int,default=[8,25])
    args=parser.parse_args()
    if args.stage=="compare": compare(args)
    else: run(args)
