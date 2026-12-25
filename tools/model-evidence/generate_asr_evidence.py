#!/usr/bin/env python3
"""Regenerate asr-model-evidence.json from the committed Whisper benchmark reports.

Run from any directory: python tools/model-evidence/generate_asr_evidence.py
"""

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "src/Trackdub.Inference/Runtime/ModelManifest/asr-model-evidence.json"
EVIDENCE = ROOT / "docs/benchmarks/evidence"
# Oldest first: a later run of the same model, clip and decoding replaces an earlier one.
REPORT_DIRS = [
    EVIDENCE / "portable-cpu-2026-12-24/raw",
    EVIDENCE / "rtx5070-2026-12-24/raw",
    EVIDENCE / "whisper-genai-decoding-2026-12-24/beam5-penalty1.2/raw",
    EVIDENCE / "whisper-genai-decoding-2026-12-24/model-config/raw",
    EVIDENCE / "whisper-genai-cpu-2026-12-25/raw",
    EVIDENCE / "whisper-onnx-cpu-2026-12-25/raw",
]

# The decoding the shipped engine uses for each model.
CURRENT_DECODING = {
    "openai/whisper-tiny": "beam5-penalty1.2",
    "openai/whisper-base": "beam5-penalty1.2",
    "openai/whisper-small": "model-config",
    "openai/whisper-medium": "model-config",
    "openai/whisper-large-v3": "model-config",
}

CLIPS = {
    "16352ac556": "en-6s",
    "75b228817f": "es-24s",
    "eab94c9029": "es-101s",
}

# Reports keep --provider as typed, so this follows every alias in ExecutionProviderTokens.
PROVIDERS = {
    "cpu": "Cpu",
    "dnnl": "Dnnl", "onednn": "Dnnl", "onnxruntime-dnnl": "Dnnl",
    "dml": "DirectMl", "directml": "DirectMl",
    "cuda": "Cuda",
    "tensorrt": "TensorRt",
    "trt-rtx": "TensorRTRtx", "tensorrt-rtx": "TensorRTRtx",
    "migraphx": "Migraphx", "rocm": "Migraphx",
    "openvino": "OpenVino",
    "openvino-catalog": "OpenVinoCatalog",
    "qnn": "Qnn",
    "amdgpu": "AmdGpu",
    "vitisai": "VitisAi",
    "coreml": "CoreMl",
    "vulkan": "Vulkan",
}

# Refusals by app policy say nothing about whether the hardware can run the model.
POLICY_REFUSALS = ("is not allowed for", "host policy disabled", "admission budget")

# The CUDA reports list no GPU; these runs were all made on the machine of the RTX 5070 study.
RTX_GPU = "NVIDIA GeForce RTX 5070"
CPU = "AMD Ryzen 7 5700X3D 8-Core Processor"
CUDA_POLICY_NOTE = "Native CUDA is off by default on Windows."

CLIP_NAMES = {"en-6s": "English 6 s clip", "es-24s": "Spanish 24 s clip", "es-101s": "Spanish 101 s clip"}

# Results recorded outside the benchmark kit: (model id, provider, status, detail, source, hardware).
CURATED_PROVIDERS = [
    *[
        (model, "Cuda", "Failed", "Process crashed (0xC0000005) on Windows, ORT GenAI 0.20.0.",
         "docs/benchmarks/whisper-rtx5070-and-genai-accuracy.md", RTX_GPU)
        for model in ("openai/whisper-tiny", "openai/whisper-medium")
    ],
    *[
        ("onnx-community/whisper-small", provider, "Passed", "Full pipeline run; same words on CPU and TensorRT-RTX.",
         "docs/audits/evidence/windows-production-smoke-2026-12-23/summary.json",
         CPU if provider == "Cpu" else RTX_GPU)
        for provider in ("Cpu", "TensorRTRtx")
    ],
    ("Xenova/whisper-large-v3", "TensorRTRtx", "Passed", "Load-and-run smoke test only; no transcript was scored.",
     "docs/audits/evidence/windows-provider-smoke-fixes-2026-12-23/whisper-retest/trt-rtx/asr-whisper-large-v3-onnx/warm/result.json", RTX_GPU),
]


def load_reports():
    for directory in REPORT_DIRS:
        for path in sorted(directory.glob("*whisper*.json")):
            yield path, json.loads(path.read_text(encoding="utf-8-sig"))


def decoding_profile(report):
    if report["modelIdentity"]["family"] != "whisper-genai":
        return None
    detail = report["hardwareRuntime"].get("bootstrapDetail") or ""
    return "model-config" if "genai_config.json decoding defaults" in detail else "beam5-penalty1.2"


def hardware_name(report, provider, path):
    hardware = report["hardwareRuntime"]
    if provider == "Cpu":
        return hardware["cpuModel"]
    gpus = [device["name"] for device in hardware.get("devices") or [] if device["kind"] == "DiscreteGpu"]
    if gpus:
        return gpus[0]
    if path.parent == EVIDENCE / "rtx5070-2026-12-24/raw" and path.name.startswith("cuda-"):
        return RTX_GPU
    raise ValueError(f"No discrete GPU recorded in {path.relative_to(ROOT).as_posix()}.")


def failure_reason(report):
    message = report.get("failureReason") or ""
    clip = CLIP_NAMES[CLIPS[report["fixtureIdentity"]["sha256"][:10]]]
    if "0x8007000E" in message:
        return "Ran out of GPU memory on the 12 GB card (0x8007000E)."
    if "could not be honored" in message:
        return f"The {clip} failed: the runtime selected CPU instead."
    raise ValueError(f"Summarise this failure in failure_reason: {message[:200]}")


def benchmark_run(path, report):
    fixture = report["fixtureIdentity"]
    summary = report["performance"]["summary"]
    quality = report.get("quality") or {}
    warm_runs = summary.get("warmSampleCount") or 0
    return {
        "modelId": report["modelIdentity"]["modelId"],
        "clip": CLIPS[fixture["sha256"][:10]],
        "language": fixture["sourceLanguage"],
        "audioSeconds": fixture["durationSeconds"],
        "provider": "Cpu",
        "hardware": report["hardwareRuntime"]["cpuModel"],
        "decodingProfile": decoding_profile(report),
        "wordErrorRate": quality.get("wordErrorRate"),
        "characterErrorRate": quality.get("characterErrorRate"),
        "coldMilliseconds": summary["coldMs"],
        "warmMedianMilliseconds": summary.get("medianMs") if warm_runs else None,
        "warmRunCount": warm_runs,
        "warmMinMilliseconds": summary.get("minMs") if warm_runs else None,
        "warmMaxMilliseconds": summary.get("maxMs") if warm_runs else None,
        "peakWorkingSetBytes": report["memory"]["peakWorkingSetBytes"],
        "source": path.relative_to(ROOT).as_posix(),
    }


def main():
    runs = {}
    outcomes = defaultdict(list)
    for path, report in load_reports():
        requested = report["hardwareRuntime"]["requestedProvider"]
        model_id = report["modelIdentity"]["modelId"]
        passed = report["outcome"] == "Pass"
        if not passed and any(text in (report.get("failureReason") or "") for text in POLICY_REFUSALS):
            continue
        provider = PROVIDERS.get(requested.strip().lower())
        if provider is None:
            raise ValueError(f"Unknown provider '{requested}' in {path.relative_to(ROOT).as_posix()}.")
        outcomes[(model_id, provider)].append({
            "passed": passed,
            "source": path.relative_to(ROOT).as_posix(),
            "hardware": hardware_name(report, provider, path),
            "reason": None if passed else failure_reason(report),
        })
        # Docker reports ran in a Linux container, so their timings are not comparable with the host runs.
        if passed and provider == "Cpu" and not path.name.startswith("docker-"):
            run = benchmark_run(path, report)
            if run["decodingProfile"] and run["modelId"] not in CURRENT_DECODING:
                raise ValueError(f"Add {run['modelId']} to CURRENT_DECODING.")
            runs[(run["modelId"], run["clip"], run["decodingProfile"] or "")] = run

    providers = []
    for (model_id, provider), results in sorted(outcomes.items()):
        failures = [result for result in results if not result["passed"]]
        passes = len(results) - len(failures)
        status = "Passed" if not failures else "Failed" if passes == 0 else "Partial"
        notes = [f"{passes} of {len(results)} benchmark runs passed."]
        notes += dict.fromkeys(result["reason"] for result in failures)
        if provider == "Cuda" and passes:
            notes.append(CUDA_POLICY_NOTE)
        # Cite a failing report when there is one, so the claim can be checked against it.
        cited = failures[0] if failures else results[-1]
        providers.append((model_id, provider, status, " ".join(notes), cited["source"], cited["hardware"]))
    providers.extend(CURATED_PROVIDERS)

    runs = sorted(runs.values(), key=lambda r: (r["modelId"], r["decodingProfile"] or "", r["clip"]))
    document = {
        "schemaVersion": 1,
        "currentDecoding": CURRENT_DECODING,
        "runs": runs,
        "providers": [
            dict(zip(("modelId", "provider", "status", "detail", "source", "hardware"), entry))
            for entry in sorted(providers, key=lambda entry: entry[:2])
        ],
    }
    OUTPUT.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(runs)} runs, {len(providers)} provider results -> {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
