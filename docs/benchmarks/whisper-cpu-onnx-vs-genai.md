# Whisper CPU Benchmark: ONNX vs ONNX Runtime GenAI

Measured with the standalone portable benchmark kit (`Trackdub.Benchmarks.DevHost asr-bench`, no source checkout or .NET SDK required) on **2026-12-24**.

## Build & Runtime Environment

| Field | Windows Standalone | CPU Docker Container (`linux/amd64`) |
| --- | --- | --- |
| Kit version | `20261224-4307e53c` | `20261224-4307e53c` |
| Git base revision | `4307e53c4a5acfefba2a0c51a229034d404ebdf5` | `4307e53c4a5acfefba2a0c51a229034d404ebdf5` |
| Host CPU | AMD Ryzen 7 5700X3D 8-Core Processor | AMD Ryzen 7 5700X3D 8-Core Processor (8 vCPU) |
| System RAM | 65,438 MB | 32,049 MB (WSL2/Docker limit) |
| OS | Microsoft Windows 10.0.26300 (`win-x64`) | Ubuntu 24.04.5 LTS (`linux-x64`, 591 MB image) |
| .NET Runtime | 11.0.1 (SDK 11.0.101 build) | 11.0.1 (SDK 11.0.100 build) |
| ONNX Runtime | `1.32.0` (CPU) | `1.32.0` (CPU) |
| ONNX Runtime GenAI | `0.20.0` (CPU) | `0.20.0` (CPU) |

## Pinned Fixtures

| Tier | Fixture | Duration | Extraction | SHA-256 | Ground Truth |
| --- | --- | ---: | --- | --- | --- |
| Tier 1 (smoke) | `source.wav` | 6.34 s | Checked-in CC0 fixture | `16352ac5560f521531351ab44febc794b9f937e73b10725b0306cf5c6addf5a7` | `cloud-poc-en-v1` |
| Tier 2 (quick) | `multi-speaker-clip-16k.wav` (24.5 s Cosmonaut excerpt) | 24.50 s | `ffmpeg -vn -ac 1 -ar 16000 -c:a pcm_s16le` | `75b228817faed90a7fad943cf6805c99446ee591d6ebed2bf833c33eb1573080` | None (`WER`/`CER` = `null`) |
| Tier 3 (full) | `cosmonaut-16k.wav` (full Cosmonaut video) | 101.10 s | `ffmpeg -vn -ac 1 -ar 16000 -c:a pcm_s16le` | `eab94c90290b7a563404137bf158aaa7ae8274f4eb3fbd7fb8058bad2a9ac4d8` | None (`WER`/`CER` = `null`) |

All runs passed strict provider verification (`cpu → cpu`, `fallbackOccurred: false`, `outcome: Pass`). Missing/unscored fields stay `null`.

## Tier 1 — Deterministic Smoke (`source.wav`, 6.34 s, FP32, `smoke`)

| Host | Model | Cold ms | RTF | Peak RAM (MB) | Download ms | WER | CER |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Windows | `whisper-tiny` (ONNX) | 3,739.4 | 0.590 | 524.7 | `null` | 0.1250 | 0.0500 |
| Windows | `whisper-tiny-genai` (GenAI) | 14,803.8 | 2.336 | 845.6 | `null` | 0.0625 | 0.0125 |
| Windows | `whisper-medium` (ONNX) | 131,688.6 | 20.780 | 7,279.4 | `null` | 0.0000 | 0.0000 |
| Windows | `whisper-medium-genai` (GenAI) | 218,981.9 | 34.555 | 5,786.1 | `null` | 0.0625 | 0.0500 |
| Docker (`linux-x64`) | `whisper-tiny` (ONNX) | 32,661.6 | 5.154 | 663.5 | 15,425.1 | 0.1250 | 0.0500 |
| Docker (`linux-x64`) | `whisper-tiny-genai` (GenAI) | 21,594.4 | 3.408 | 968.1 | 18,591.4 | 0.0625 | 0.0125 |

## Tier 2 — Representative Quick (`multi-speaker-clip-16k.wav`, 24.50 s, FP32)

| Model | Mode (Warm) | Cold ms | Warm Median ms | Min–Max ms | RTF | Peak RAM (MB) | WER / CER |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| `whisper-tiny` (ONNX) | `quick` (3) | 8,359.3 | 4,223.3 | 4,204.0–4,970.6 | 0.172 | 709.3 | `null` / `null` |
| `whisper-tiny-genai` (GenAI) | `quick` (3) | 3,659.1 | **1,186.9** | 1,129.9–1,387.9 | **0.048** | 901.4 | `null` / `null` |
| `whisper-medium` (ONNX) | `quick` (1) | 93,487.2 | 77,172.2 | 77,172.2 | 3.151 | 7,738.8 | `null` / `null` |
| `whisper-medium-genai` (GenAI) | `quick` (1) | 59,438.7 | **43,823.5** | 43,823.5 | **1.790** | 6,658.5 | `null` / `null` |

## Tier 3 — Full Cosmonaut (`cosmonaut-16k.wav`, 101.10 s, FP32)

| Model | Mode (Warm) | Cold ms | Warm Median ms | Min–Max ms | RTF | Peak RAM (MB) | WER / CER |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| `whisper-tiny` (ONNX) | `quick` (3) | 21,505.3 | 15,005.7 | 14,165.2–18,755.4 | 0.148 | 755.8 | `null` / `null` |
| `whisper-tiny-genai` (GenAI) | `quick` (3) | 12,030.1 | **10,039.8** | 9,478.8–11,377.5 | **0.099** | 970.0 | `null` / `null` |
| `whisper-medium` (ONNX) | `smoke` (0) | 372,284.9 | `null` | `null` | 3.682 | 7,785.2 | `null` / `null` |
| `whisper-medium-genai` (GenAI) | `smoke` (0) | **173,101.2** | `null` | `null` | **1.712** | 6,664.2 | `null` / `null` |

## Summary Takeaways

- **On realistic speech (24.5 s and 101.1 s), Whisper GenAI FP32 is consistently faster than Whisper ONNX FP32 on CPU:**
  - `whisper-tiny`: **3.56x faster warm** on 24.5 s clip (`1.19 s` vs `4.22 s`) and **1.49x faster warm** on full 101.1 s Cosmonaut (`10.04 s` vs `15.01 s`).
  - `whisper-medium`: **1.76x faster warm** on 24.5 s clip (`43.82 s` vs `77.17 s`) and **2.15x faster cold** on full 101.1 s Cosmonaut (`173.10 s` vs `372.28 s`).
- **Memory trade-off:** GenAI used ~190–215 MB more peak RAM for `tiny`, but **~1.1 GB less peak RAM** for `medium` (`6.66 GB` vs `7.79 GB`).
- **Caveats:**
  - All `p95Ms` values are `null` because fewer than 10 warm samples were collected (`smoke` = 0, `quick` = 1 or 3).
  - Tier 1 (`source.wav`) cold timings include one-time first-run OS/runtime warm-up noise on a short 6.3 s clip.
  - `multi speaker clip.mp4` and `cosmonaut.mp4` do not yet have verified ground-truth transcripts in the eval manifest, so their WER/CER values remain `null`.
  - Decoding configs differ slightly by engine (`genai_config.json` defaults vs manual ONNX decoder loop).
  - Both engines received one identical full-clip region (`[0, durationSeconds]`) so clips >= 30 s ran deterministically without VAD.
