# Whisper CPU Benchmark: ONNX vs ONNX Runtime GenAI

Measured with the standalone portable benchmark kit (`Trackdub.Benchmarks.DevHost asr-bench`, no source checkout or .NET SDK required) on **2026-12-24** against commit `e5ff8e10`.

All 14 sanitized, path-free raw JSON reports and the generated compatibility matrix are retained in:
- [`docs/benchmarks/evidence/portable-cpu-2026-12-24/raw/`](evidence/portable-cpu-2026-12-24/raw/)
- [`docs/benchmarks/evidence/portable-cpu-2026-12-24/compatibility-matrix.md`](evidence/portable-cpu-2026-12-24/compatibility-matrix.md)
- Local durable storage: `D:\Trackdub\benchmark-evidence\portable-cpu-2026-12-24\` (initial pre-transcript run archived under `initial-run-20261224\`).
- r9 translation/separation qualification status: [`r9-quality-evidence.md`](evidence/portable-cpu-2026-12-24/r9-quality-evidence.md).

## Build & Runtime Environment

| Field | Windows Standalone | CPU Docker Container (`linux/amd64`) |
| --- | --- | --- |
| Kit version | `20261224-e5ff8e10` | `20261224-4307e53c` |
| Host CPU | AMD Ryzen 7 5700X3D 8-Core Processor | AMD Ryzen 7 5700X3D 8-Core Processor (8 vCPU) |
| System RAM | 65,438 MB | 32,049 MB (WSL2/Docker limit) |
| OS | Microsoft Windows 10.0.26300 (`win-x64`) | Ubuntu 24.04.5 LTS (`linux-x64`, 591 MB image) |
| .NET Runtime | 11.0.1 (SDK 11.0.101 build) | 11.0.1 (SDK 11.0.100 build) |
| ONNX Runtime | `1.32.0` (CPU) | `1.32.0` (CPU) |
| ONNX Runtime GenAI | `0.20.0` (CPU) | `0.20.0` (CPU) |

## Pinned Fixtures & Verified Reference Transcripts

| Tier | Fixture | Lang | Duration | SHA-256 | Reference Eval Set |
| --- | --- | --- | ---: | --- | --- |
| Tier 1 (smoke) | `source.wav` | `en` | 6.34 s | `16352ac5560f521531351ab44febc794b9f937e73b10725b0306cf5c6addf5a7` | `cloud-poc-en-v1` (CC0) |
| Tier 2 (quick) | `multi-speaker-clip-16k.wav` (24.5 s Cosmonaut excerpt) | `es` | 24.50 s | `75b228817faed90a7fad943cf6805c99446ee591d6ebed2bf833c33eb1573080` | `cosmonaut-es-v1` (`tests/Fixtures/quality-eval/cosmonaut-es-v1.json`) |
| Tier 3 (full) | `cosmonaut-16k.wav` (full Cosmonaut video) | `es` | 101.10 s | `eab94c90290b7a563404137bf158aaa7ae8274f4eb3fbd7fb8058bad2a9ac4d8` | `cosmonaut-es-v1` (`tests/Fixtures/quality-eval/cosmonaut-es-v1.json`) |

All runs passed strict provider verification (`cpu → cpu`, `fallbackOccurred: false`, `outcome: Pass`).

## Tier 1 — Deterministic Smoke (`source.wav`, 6.34 s, `en`, FP32, `smoke`)

| Host | Model | Cold ms | RTF | Peak RAM (MB) | Download ms | WER | CER |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Windows | `whisper-tiny` (ONNX) | 2,398.5 | 0.378 | 523.7 | `null` | 0.1250 | 0.0500 |
| Windows | `whisper-tiny-genai` (GenAI) | 3,208.7 | 0.506 | 844.6 | `null` | **0.0625** | **0.0125** |
| Windows | `whisper-medium` (ONNX) | 35,435.2 | 5.592 | 7,285.4 | `null` | **0.0000** | **0.0000** |
| Windows | `whisper-medium-genai` (GenAI) | 49,616.1 | 7.829 | 5,759.8 | `null` | 0.0625 | 0.0500 |
| Docker (`linux-x64`) | `whisper-tiny` (ONNX) | 32,661.6 | 5.154 | 663.5 | 15,425.1 | 0.1250 | 0.0500 |
| Docker (`linux-x64`) | `whisper-tiny-genai` (GenAI) | 21,594.4 | 3.408 | 968.1 | 18,591.4 | **0.0625** | **0.0125** |

## Tier 2 — Representative Quick (`multi-speaker-clip-16k.wav`, 24.50 s, `es`, FP32)

| Model | Mode (Warm) | Cold ms | Warm Median ms | Min–Max ms | RTF | Peak RAM (MB) | WER | CER |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `whisper-tiny` (ONNX) | `quick` (3) | 7,740.1 | 3,778.2 | 3,467.0–3,912.0 | 0.154 | 740.8 | 0.3816 | 0.1517 |
| `whisper-tiny-genai` (GenAI) | `quick` (3) | 2,964.0 | **2,658.4** | 2,443.2–3,421.3 | **0.109** | 951.9 | **0.3553** | **0.1379** |
| `whisper-medium` (ONNX) | `quick` (3) | 80,613.8 | 91,636.1 | 88,151.0–101,408.8 | 3.742 | 7,849.2 | **0.0132** | **0.0115** |
| `whisper-medium-genai` (GenAI) | `quick` (3) | 44,898.9 | **31,456.8** | 31,329.9–31,913.7 | **1.285** | 6,706.9 | 0.0789 | 0.0276 |

## Tier 3 — Full Cosmonaut (`cosmonaut-16k.wav`, 101.10 s, `es`, FP32)

| Model | Mode (Warm) | Cold ms | Warm Median ms | Min–Max ms | RTF | Peak RAM (MB) | WER | CER |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `whisper-tiny` (ONNX) | `quick` (3) | 17,665.7 | 15,726.8 | 15,431.2–18,194.2 | 0.156 | 786.6 | **0.3872** | **0.1757** |
| `whisper-tiny-genai` (GenAI) | `quick` (3) | 9,663.9 | **8,166.0** | 7,749.5–8,183.8 | **0.081** | 1,009.0 | 0.4007 | 0.1840 |
| `whisper-medium` (ONNX) | `smoke` (0) | 272,090.0 | `null` | `null` | 2.691 | 7,884.0 | **0.0404** | **0.0184** |
| `whisper-medium-genai` (GenAI) | `smoke` (0) | **133,389.8** | `null` | `null` | **1.319** | 6,698.5 | 0.1414 | 0.0588 |

## Summary Takeaways

- **Speed favors GenAI on realistic speech (24.5 s and 101.1 s):**
  - `whisper-tiny`: **1.42x faster warm** on 24.5 s `es` (`2.66 s` vs `3.78 s`) and **1.93x faster warm** on full 101.1 s `es` (`8.17 s` vs `15.73 s`).
  - `whisper-medium`: **2.91x faster warm** on 24.5 s `es` (`31.46 s` vs `91.64 s`) and **2.04x faster cold** on full 101.1 s `es` (`133.39 s` vs `272.09 s`).
- **Accuracy strongly favors ONNX for `whisper-medium`:**
  - `source.wav` (`en`): ONNX WER **`0.0000`** vs GenAI `0.0625`.
  - `multi speaker clip` (24.5 s, `es`): ONNX WER **`0.0132`** (CER `0.0115`) vs GenAI `0.0789` (CER `0.0276`).
  - `cosmonaut` full (101.1 s, `es`): ONNX WER **`0.0404`** (CER `0.0184`) vs GenAI `0.1414` (CER `0.0588`).
  - **Recommendation:** Do **not** flip the recommended default from ONNX to GenAI yet. Investigate why `WhisperGenAiAudioTranscriptionEngine` has higher WER on Spanish long-form audio (decoder beam/search parameters and chunking differ from `WhisperOnnxAudioTranscriptionEngine`) before reconsidering the default.
- **Memory trade-off:** GenAI used ~210–220 MB more peak RAM for `tiny`, but **~1.1–1.2 GB less peak RAM** for `medium`.
- **Caveats:**
  - All `p95Ms` values are `null` (`< 10` warm samples).
  - Earlier initial runs forced `--source-language en` on the Spanish Cosmonaut clips and are archived separately under `D:\Trackdub\benchmark-evidence\portable-cpu-2026-12-24\initial-run-20261224\`; the tables above use the corrected `--source-language es`.
