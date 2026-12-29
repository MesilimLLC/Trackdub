"""Developer-only static contract audit; does NOT qualify a provider or video repair."""
import argparse
import hashlib
import json
from pathlib import Path

import onnx
from onnx import TensorProto


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def shape(value):
    tensor = value.type.tensor_type
    return {
        "type": TensorProto.DataType.Name(tensor.elem_type),
        "shape": [
            d.dim_value if d.HasField("dim_value") else d.dim_param or None
            for d in tensor.shape.dim
        ],
    }


def tensor_contract(dtype, *dims):
    return {"type": dtype, "shape": list(dims)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--profile", choices=("1.5", "1.6"), required=True)
    parser.add_argument("--frames", type=int, default=16, choices=range(1, 17))
    parser.add_argument("--unet-file", default="unet.onnx", choices=("unet.onnx", "unet_int8.onnx", "unet_fp16.onnx"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-runtime-mask", action="store_true",
                        help="Require the exact-size decoded byte mask used by the staged runtime.")
    args = parser.parse_args()
    bundle = args.bundle.resolve(strict=True)
    face = 256 if args.profile == "1.5" else 512
    latent = face // 8
    frames = args.frames
    f32 = "FLOAT"
    contracts = {
        args.unet_file: (
            {"sample": tensor_contract(f32, 2, 13, frames, latent, latent),
             "timestep": tensor_contract("INT64", 2),
             "encoder_hidden_states": tensor_contract(f32, 2 * frames, 50, 384)},
            {"out_sample": tensor_contract(f32, 2, 4, frames, latent, latent)},
        ),
        "vae_encoder.onnx": (
            {"sample": tensor_contract(f32, 1, 3, face, face)},
            {"latent_mean": tensor_contract(f32, 1, 4, latent, latent),
             "latent_logvar": tensor_contract(f32, 1, 4, latent, latent)},
        ),
        "vae_decoder.onnx": (
            {"latent_sample": tensor_contract(f32, 1, 4, latent, latent)},
            {"sample": tensor_contract(f32, 1, 3, face, face)},
        ),
        "whisper_encoder.onnx": (
            {"input_features": tensor_contract(f32, 1, 80, 3000)},
            {"encoder_embeddings": tensor_contract(f32, 1, 1500, 5, 384)},
        ),
    }
    findings = []
    reports = {}
    for filename, (required_inputs, required_outputs) in contracts.items():
        path = bundle / filename
        if not path.is_file():
            findings.append(f"Missing component: {filename}")
            continue
        try:
            graph = onnx.load(str(path), load_external_data=False)
        except Exception as exc:
            findings.append(f"Cannot parse {filename}: {type(exc).__name__}: {exc}")
            continue
        inputs = {v.name: shape(v) for v in graph.graph.input}
        outputs = {v.name: shape(v) for v in graph.graph.output}
        locations = {
            item.value
            for initializer in graph.graph.initializer
            for item in initializer.external_data
            if item.key == "location"
        }
        missing = []
        for location in sorted(locations):
            relative = Path(location)
            target = (bundle / relative).resolve()
            if relative.is_absolute() or not target.is_relative_to(bundle) or not target.is_file():
                missing.append(location)
        if missing:
            findings.append(f"{filename}: missing/unsafe external data ({len(missing)} files)")
        if inputs != required_inputs:
            findings.append(f"{filename}: input tensor contract mismatch")
        if outputs != required_outputs:
            findings.append(f"{filename}: output tensor contract mismatch")
        reports[filename] = {
            "sha256": sha256(path), "actualInputs": inputs, "requiredInputs": required_inputs,
            "actualOutputs": outputs, "requiredOutputs": required_outputs,
            "externalDataFileCount": len(locations), "missingOrUnsafeExternalData": missing,
        }

    config_path = bundle / "model-config.json"
    mask_path = bundle / "mask.png"
    keep_mask_path = bundle / "keep-mask.bin"
    required_config = {
        "schema_version": 2,
        "model_id": f"ByteDance/LatentSync-{args.profile}",
        "face_resolution": face,
        "frames_per_batch": frames,
        "latent_resolution": latent,
        "whisper_encoder_states": 5,
        "whisper_embedding_dim": 384,
        "whisper_feature_layout": "batch,time,state,hidden",
        "audio_context_tokens": 50,
        "video_frame_rate": 25,
        "audio_sample_rate_hz": 16000,
    }
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or any(config.get(k) != v for k, v in required_config.items()):
            findings.append("Versioned model config does not match temporal graph contract.")
    except (OSError, ValueError):
        findings.append("Missing or invalid model-config.json")
    if not mask_path.is_file() or not mask_path.stat().st_size:
        findings.append("Missing or empty mask.png")
    if args.require_runtime_mask and (not keep_mask_path.is_file() or keep_mask_path.stat().st_size != face * face):
        findings.append("Missing or invalid staged runtime keep-mask.bin")
    report = {
        "schemaVersion": 1, "profile": args.profile,
        "framesPerBatch": frames, "staticContract": "Rejected" if findings else "Pass",
        "productionQualified": False,
        "qualificationRequired": ["runtime/provider execution", "temporal video and mask parity", "quality and license review"],
        "findings": findings, "components": reports,
        "maskSha256": sha256(mask_path) if mask_path.is_file() else None,
        "configSha256": sha256(config_path) if config_path.is_file() else None,
        "runtimeMaskSha256": sha256(keep_mask_path) if keep_mask_path.is_file() else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"staticContract": report["staticContract"], "findings": findings}))
    return 2 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
