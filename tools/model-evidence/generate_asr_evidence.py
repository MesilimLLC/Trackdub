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
REPORT_DIRS = [
    EVIDENCE / "portable-cpu-2026-12-24/raw",
    EVIDENCE / "rtx5070-2026-12-24/raw",
    EVIDENCE / "whisper-genai-decoding-2026-12-24/beam5-penalty1.2/raw",
    EVIDENCE / "whisper-genai-decoding-2026-12-24/model-config/raw",
]

# The decoding the shipped engine uses. Change to "model-config" when core PR 857 lands.
CURRENT_DECODING = {"whisper-genai": "beam5-penalty1.2"}

CLIPS = {
    "16352ac556": "en-6s",
    "75b228817f": "es-24s",
    "eab94c9029": "es-101s",
}

PROVIDERS = {"cpu": "Cpu", "cuda": "Cuda", "directml": "DirectMl", "trt-rtx": "TensorRTRtx"}

# Refusals by app policy say nothing about whether the hardware can run the model.
POLICY_REFUSALS = ("is not allowed for", "host policy disabled", "admission budget")

# Results recorded outside the benchmark kit: (model id, provider, status, detail, source).
CURATED_PROVIDERS = [
    *[
        (model, "Cuda", "Failed", "Process crashed (0xC0000005) on Windows, ORT GenAI 0.20.0.",
         "docs/benchmarks/whisper-rtx5070-and-genai-accuracy.md")
        for model in ("openai/whisper-tiny", "openai/whisper-medium")
    ],
    *[
        ("onnx-community/whisper-small", provider, "Passed", "Full pipeline run; same words on CPU and TensorRT-RTX.",
         "docs/audits/evidence/windows-production-smoke-2026-12-23/summary.json")
        for provider in ("Cpu", "TensorRTRtx")
    ],
    ("Xenova/whisper-large-v3", "TensorRTRtx", "Passed", "Load-and-run smoke test only; no transcript was scored.",
     "docs/audits/evidence/windows-provider-smoke-fixes-2026-12-23/whisper-retest/trt-rtx/asr-whisper-large-v3-onnx/warm/result.json"),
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
        "decodingProfile": decoding_profile(report),
        "wordErrorRate": quality.get("wordErrorRate"),
        "characterErrorRate": quality.get("characterErrorRate"),
        "coldMilliseconds": summary["coldMs"],
        "warmMedianMilliseconds": summary.get("medianMs") if warm_runs else None,
        "warmRunCount": warm_runs,
        "peakWorkingSetBytes": report["memory"]["peakWorkingSetBytes"],
        "source": path.relative_to(ROOT).as_posix(),
    }


def main():
    runs = []
    outcomes = defaultdict(list)
    for path, report in load_reports():
        requested = report["hardwareRuntime"]["requestedProvider"]
        model_id = report["modelIdentity"]["modelId"]
        passed = report["outcome"] == "Pass"
        if not passed and any(text in (report.get("failureReason") or "") for text in POLICY_REFUSALS):
            continue
        outcomes[(model_id, PROVIDERS[requested])].append((passed, path.relative_to(ROOT).as_posix()))
        # Docker reports ran in a Linux container, so their timings are not comparable with the host runs.
        if passed and requested == "cpu" and not path.name.startswith("docker-"):
            runs.append(benchmark_run(path, report))

    providers = []
    for (model_id, provider), results in sorted(outcomes.items()):
        passes = sum(passed for passed, _ in results)
        status = "Passed" if passes == len(results) else "Failed" if passes == 0 else "Partial"
        detail = f"{passes} of {len(results)} benchmark runs passed."
        source = next((source for passed, source in results if not passed), results[0][1])
        providers.append((model_id, provider, status, detail, source))
    providers.extend(CURATED_PROVIDERS)

    runs.sort(key=lambda r: (r["modelId"], r["decodingProfile"] or "", r["clip"]))
    document = {
        "schemaVersion": 1,
        "currentDecoding": CURRENT_DECODING,
        "runs": runs,
        "providers": [
            dict(zip(("modelId", "provider", "status", "detail", "source"), entry))
            for entry in sorted(providers)
        ],
    }
    OUTPUT.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(runs)} runs, {len(providers)} provider results -> {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
