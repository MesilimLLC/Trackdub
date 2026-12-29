"""Independent PyTorch reference candidates for overlap rescue (developer-only)."""
from __future__ import annotations
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.io import wavfile
from scipy.signal import resample_poly


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


common = load_module("overlap_campaign", Path(__file__).with_name("overlap-rescue-campaign.py"))


def load_libri3(args):
    common.require_model_governance("libri3", args.weights)
    from hyperpyyaml import load_hyperpyyaml
    with (args.weights / "hyperparams.yaml").open() as stream:
        hparams = load_hyperpyyaml(stream)
    components = hparams["modules"]
    files = [args.weights / "hyperparams.yaml"]
    for name, module in components.items():
        checkpoint = args.weights / f"{name}.ckpt"
        module.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
        module.eval().to(args.device)
        files.append(checkpoint)

    @torch.inference_mode()
    def infer(mixture, entry):
        mix8 = torch.from_numpy(resample_poly(mixture, 1, 2).astype(np.float32))[None].to(args.device)
        encoded = components["encoder"](mix8)
        masks = components["masknet"](encoded)
        decoded = [components["decoder"](encoded * mask).reshape(-1) for mask in masks]
        return [resample_poly(stem.float().cpu().numpy(), 2, 1)[:len(mixture)] for stem in decoded]
    return infer, files, False, {3}


def load_falcon(args):
    common.require_model_governance("falcon", args.weights)
    studio = args.source / "studio"
    sys.path.insert(0, str(studio))
    from falcon_runtime import FalconRuntime
    from infer_file import extract
    config = studio / "configs" / "Falcon.yml"
    checkpoint = args.weights / "falcon.pt"
    runtime = FalconRuntime("small", checkpoint).load(args.device)
    if runtime.device != args.device:
        raise RuntimeError("Unexpected Falcon device")
    video_manifest = json.loads((args.video_dir / "manifest.json").read_text(encoding="utf-8"))
    if video_manifest["audioManifestSha256"] != common.digest(args.fixtures / "manifest.json"):
        raise ValueError("Video controls do not match audio")
    mouths = {}
    for row in video_manifest["sourceCrops"]:
        if row["status"] == "Prepared":
            path = args.video_dir / f"mouth-{row['sourceIndex']}.npy"
            if common.digest(path) != row["mouthSha256"]:
                raise ValueError("Corrupt mouth track")
            mouths[row["sourceIndex"]] = np.load(path, allow_pickle=False)

    def infer(mixture, entry):
        return [extract(runtime, mixture, mouths[i]) if i in mouths else None for i in entry["sourceIndexes"]]
    return infer, [checkpoint, config, args.video_dir / "manifest.json"], True, {2, 3, 4, 5}


def load_mossformer(args):
    common.require_model_governance("mossformer", args.weights)
    from types import SimpleNamespace
    import cv2
    import yaml
    package = args.source / "clearvoice"
    sys.path.insert(0, str(package))
    from clearvoice.models.av_mossformer2_tse.av_mossformer2 import AV_MossFormer2_TSE_16K
    config = package / "clearvoice" / "config" / "inference" / "AV_MossFormer2_TSE_16K.yaml"
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    settings = SimpleNamespace(**raw)
    settings.network_audio = SimpleNamespace(**raw["network_audio"])
    settings.network_reference = SimpleNamespace(**raw["network_reference"])
    checkpoint = args.weights / "last_best_checkpoint.pt"
    model = AV_MossFormer2_TSE_16K(settings).model
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = state.get("model", state)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    model.eval().to(args.device)
    video_manifest = json.loads((args.video_dir / "manifest.json").read_text(encoding="utf-8"))
    if video_manifest["audioManifestSha256"] != common.digest(args.fixtures / "manifest.json"):
        raise ValueError("Video controls do not match audio")
    mouths = {}
    for row in video_manifest["sourceCrops"]:
        if row["status"] == "Prepared":
            path = args.video_dir / f"mouth-{row['sourceIndex']}.npy"
            if common.digest(path) != row["mouthSha256"]:
                raise ValueError("Corrupt mouth track")
            # Diagnostic: reuse tracked 96px mouth crop, resize to upstream 112px.
            # Not equivalent to the upstream face-alignment crop pipeline.
            crops = np.load(path, allow_pickle=False)
            mouths[row["sourceIndex"]] = np.stack([cv2.resize(f, (112, 112)) for f in crops])

    @torch.inference_mode()
    def infer(mixture, entry):
        mix = torch.from_numpy(mixture.copy())[None].to(args.device)
        mix = mix / mix.abs().max().clamp_min(1e-6)
        outputs = []
        for i in entry["sourceIndexes"]:
            if i not in mouths:
                outputs.append(None)
                continue
            frames = torch.from_numpy((mouths[i].astype(np.float32) / 255 - 0.4161) / 0.1688)[None].to(args.device)
            # Two 3s windows with a center switch in the 2s overlap.
            left = model(mix[:, :48000], frames[:, :75]).reshape(-1)
            right = model(mix[:, -48000:], frames[:, -75:]).reshape(-1)
            combined = torch.cat([left[:32000], right[-32000:]])
            outputs.append(combined.float().cpu().numpy())
        return outputs
    return infer, [checkpoint, config, args.video_dir / "manifest.json"], True, {2, 3, 4, 5}


def load_trelis(args):
    common.require_model_governance("trelis", args.weights)
    from safetensors.torch import load_file
    from transformers import AutoModelForAudioFrameClassification, AutoProcessor, SeamlessM4TFeatureExtractor
    sep = load_module("separator", args.source / "separator.py")
    vae_mod = load_module("audiovae", args.source / "audiovae.py")
    cfg = json.loads((args.weights / "config.json").read_text(encoding="utf-8"))
    sep_model = sep.SpeakerSeparator(cfg)
    # Record strict load outcome rather than accepting missing or unexpected keys.
    sep_model.load_state_dict(load_file(str(args.weights / "model.safetensors")), strict=True)
    sep_model.eval().to(args.device)
    vae_cfg = vae_mod.AudioVAEConfig(**json.loads((args.weights / "audiovae_config.json").read_text(encoding="utf-8")))
    vae = vae_mod.AudioVAE(vae_cfg)
    vae.load_state_dict(load_file(str(args.weights / "audiovae.safetensors")), strict=True)
    vae.eval().to(args.device)
    # Local directories only (no Hugging Face Hub download); verify they exist before loading.
    encoder_path = args.weights / "encoder-preprocessor"
    diar_path = args.weights / "diarizer"
    if not encoder_path.is_dir() or not diar_path.is_dir():
        raise FileNotFoundError("Required local Trelis preprocessor/diarizer directories missing")
    fe = SeamlessM4TFeatureExtractor.from_pretrained(encoder_path, local_files_only=True)  # nosec B615
    diar_proc = AutoProcessor.from_pretrained(diar_path, local_files_only=True)  # nosec B615
    diar_model = AutoModelForAudioFrameClassification.from_pretrained(diar_path, local_files_only=True).eval().to(args.device)  # nosec B615

    @torch.inference_mode()
    def infer(mixture, entry):
        wav = torch.from_numpy(mixture.copy())
        if wav.abs().max() > 0:
            wav = wav / wav.abs().max() * 0.9
        inputs = diar_proc(wav.numpy(), sampling_rate=16000).to(args.device, dtype=diar_model.dtype)
        logits = diar_model(**inputs).logits[0].float()
        probs = logits.sigmoid()
        if probs.shape[0] >= 8:
            probs = probs[:probs.shape[0] // 8 * 8].reshape(-1, 8, probs.shape[-1]).mean(1)
        keep = [k for k in range(probs.shape[1]) if (probs[:, k] > .5).sum().item() * .08 >= .4]
        if not keep:
            return []
        stno = sep.stno_from_probs(probs[:, keep])
        features = fe(wav.numpy(), sampling_rate=16000, return_tensors="pt")["input_features"].to(args.device)
        latents = sep_model.separate(features, stno, steps=4, seed=0)
        return [resample_poly(vae.decode(latents[i:i+1].float())[0, 0, :len(mixture)*3].float().cpu().numpy(), 1, 3)
                [:len(mixture)] for i in range(latents.shape[0])]
    files = [args.weights / f for f in ("config.json", "audiovae_config.json", "model.safetensors", "audiovae.safetensors")]
    files += list(diar_path.glob("*.json")) + [diar_path / "model.safetensors"]
    files += [args.weights / "encoder-preprocessor" / "preprocessor_config.json", args.source / "separator.py", args.source / "audiovae.py"]
    return infer, files, False, {2, 3, 4, 5}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["libri3", "falcon", "trelis", "mossformer"], required=True)
    p.add_argument("--fixtures", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--video-dir", type=Path)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    common.require_model_governance(args.model, args.weights)
    if args.model in {"falcon", "mossformer"} and (not args.source or not args.video_dir):
        p.error(f"{args.model} needs --source checkout and verified --video-dir controls")
    if args.model == "trelis" and not args.source:
        p.error("Trelis needs pinned reference source")
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable, refusing fallback")
        free, total = torch.cuda.mem_get_info()
        if free < 4 * 1024**3:
            raise RuntimeError("Insufficient free CUDA memory")
        # Prevent this allocator from filling the whole 12 GB desktop adapter.
        torch.cuda.set_per_process_memory_fraction(min(0.75, 0.80 * free / total))
    else:
        torch.set_num_threads(4)
    manifest_path = args.fixtures / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    infer, artifacts, targeted, supported = {
        "libri3": load_libri3, "falcon": load_falcon, "trelis": load_trelis, "mossformer": load_mossformer}[args.model](args)
    init = time.perf_counter() - start
    rows, seen = [], set()
    for entry in manifest["fixtures"]:
        key = tuple(sorted(entry["sourceIndexes"]))
        if key in seen:
            continue
        seen.add(key)
        count = entry["sourceCount"]
        if count not in supported:
            rows.append({"fixture": entry["id"], "sourceCount": count, "status": "UnsupportedCount"})
            continue
        if args.limit is not None and sum(r["status"] != "UnsupportedCount" for r in rows) >= args.limit:
            break
        folder = args.fixtures / entry["id"]
        for filename, expected in entry["files"].items():
            if common.digest(folder / filename) != expected:
                raise ValueError("Fixture integrity mismatch")
        mix = common.read(folder / "mixture.wav")
        refs = [common.read(folder / f"ref-{n}.wav") for n in range(count)]
        try:
            if args.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            t = time.perf_counter()
            estimates = infer(mix, entry)
            if args.device == "cuda":
                torch.cuda.synchronize()
            duration = time.perf_counter() - t
            target_rows = None
            if targeted and any(stem is None for stem in estimates):
                target_rows = []
                for n, stem in enumerate(estimates):
                    if stem is None:
                        target_rows.append({"target": n, "status": "Blocked", "reason": "Missing unambiguous mouth crop"})
                    else:
                        target_rows.append({"target": n, **common.score([stem], [refs[n]], mix, True)})
                stats = {"status": "PartialCoverage", "targets": target_rows,
                         "measuredTargets": sum(r["status"] == "Measured" for r in target_rows),
                         "expectedTargets": count}
            else:
                stats = common.score(estimates, refs, mix, targeted)
            dest = args.output / entry["id"]
            if stats["status"] == "Measured":
                dest.mkdir()
                for n, samples in enumerate(estimates):
                    wavfile.write(dest / f"out-{n}.wav", common.SR, samples.astype(np.float32))
            elif stats["status"] == "PartialCoverage" and stats["measuredTargets"] > 0 and target_rows is not None:
                dest.mkdir()
                for n, samples in enumerate(estimates):
                    if samples is not None and target_rows[n]["status"] == "Measured":
                        wavfile.write(dest / f"out-{n}.wav", common.SR, samples.astype(np.float32))
            row = {"fixture": entry["id"], "sourceCount": count, "elapsedSeconds": duration,
                   "rtf": duration / (len(mix) / common.SR), **stats}
            if args.device == "cuda":
                row["torchPeakAllocatedBytes"] = torch.cuda.max_memory_allocated()
                row["torchPeakReservedBytes"] = torch.cuda.max_memory_reserved()
        except Exception as exc:
            row = {"fixture": entry["id"], "sourceCount": count, "status": "Blocked" if str(exc).startswith("Blocked:") else "Failed", "error": str(exc)}
        rows.append(row)
        print(json.dumps(row), flush=True)
        (args.output / "partial-results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    report = {"model": args.model, "provider": args.device, "runtimeVersion": torch.__version__,
              "engineScope": "developer-reference-not-product-pipeline",
              "fixtureManifestSha256": common.digest(manifest_path), "initializationSeconds": init,
              "artifacts": {str(i): {"name": path.name, "sha256": common.digest(path)} for i, path in enumerate(artifacts)},
              "results": rows}
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
