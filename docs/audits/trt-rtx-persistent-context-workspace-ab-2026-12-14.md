# TensorRT-RTX `nv_persistent_context_memory` & `nv_max_workspace_size` A/B Audit (RTX 5070)

**Date:** 2026-12-14  
**Hardware:** NVIDIA GeForce RTX 5070 (Blackwell SM 12.0, 12227 MiB VRAM, driver `32.0.16.2147`)  
**Provider:** TensorRT-RTX EP ABI plugin `0.5.0` (`cu13\win-x64\onnxruntime_providers_nv_tensorrt_rtx.dll`)  
**Tool:** `Trackdub.Benchmarks.DevHost --provider trt-rtx --io-mode device-bound --cuda-graphs on --runs 50 --format console`

## Summary

This branch wires opt-in environment-variable controls for two TensorRT-RTX EP session options:

- `TRACKDUB_TRT_RTX_PERSISTENT_CONTEXT_MEMORY=1` → `nv_persistent_context_memory=1` (excluded from `EpContextArtifact.BuildCompileOptionsIdentity` because it is a runtime execution preference, not a compiled engine artifact setting).
- `TRACKDUB_TRT_RTX_MAX_WORKSPACE_MB=<MB>` → `nv_max_workspace_size=<bytes>` (included in `BuildCompileOptionsIdentity` because workspace limits constrain tactic selection during engine compilation).

Per the gating rule (adopt as default only where a >= 5% latency win is measured without regressions), **neither option is enabled globally by default** because:

1. `nv_persistent_context_memory=1` delivers a **-53.8% p50 / -41.7% p95** latency win on Parakeet `decoder_joint-model.onnx`, is neutral on `whisper-tiny` decoder, and **regresses all three DeepFilterNet3 sub-models** (+6.6% to +77.3% p50).
2. `nv_max_workspace_size=512 MiB` causes **`OutOfMemory` engine-build failures** on graphs without explicit `nv_profile_*` bounds (`decoder_joint-model.onnx` requested `609,384,984` bytes; `enc.onnx` requested `538,805,248` bytes) and offers no win on `whisper-tiny` decoder.

## Measured A/B Results

| Model | Config | Cold Load (ms) | p50 (ms) | p95 (ms) | Throughput (passes/s) | Outcome |
|---|---|---:|---:|---:|---:|---|
| `parakeet-tdt-0.6b-v3-onnx\decoder_joint-model.onnx` | Baseline (`0` / `0`) | 5205.12 | 2.53 | 6.38 | 329.71 | Baseline |
| `parakeet-tdt-0.6b-v3-onnx\decoder_joint-model.onnx` | `persistent=1` | 3092.28 | **1.17 (-53.8%)** | **3.72 (-41.7%)** | **552.73 (+67.6%)** | **Win** |
| `parakeet-tdt-0.6b-v3-onnx\decoder_joint-model.onnx` | `ws=512 MiB` | n/a | n/a | n/a | n/a | Failed (`OOM: 609,384,984 B requested`) |
| `parakeet-tdt-0.6b-v3-onnx\decoder_joint-model.onnx` | `persistent=1, ws=512 MiB` | n/a | n/a | n/a | n/a | Failed (`OOM: 609,384,984 B requested`) |
| `DeepFilterNet3\enc.onnx` | Baseline (`0` / `0`) | 6323.00 | **1.70** | **6.25** | **306.04** | Baseline |
| `DeepFilterNet3\enc.onnx` | `persistent=1` | 2034.16 | 2.82 (+65.9%) | 9.93 | 277.27 | Regression |
| `DeepFilterNet3\enc.onnx` | `ws=512 MiB` / combined | n/a | n/a | n/a | n/a | Failed (`OOM: 538,805,248 B requested`) |
| `DeepFilterNet3\erb_dec.onnx` | Baseline (`0` / `0`) | 1499.82 | **1.37** | **2.88** | **584.72** | Baseline |
| `DeepFilterNet3\erb_dec.onnx` | `persistent=1` | 1446.58 | 1.46 (+6.6%) | 3.05 | 542.77 | Regression |
| `DeepFilterNet3\erb_dec.onnx` | `ws=512 MiB` / combined | n/a | n/a | n/a | n/a | Failed (`OOM`) |
| `DeepFilterNet3\df_dec.onnx` | Baseline (`0` / `0`) | 825.27 | **1.10** | **1.84** | **833.30** | Baseline |
| `DeepFilterNet3\df_dec.onnx` | `persistent=1` | 1407.15 | 1.95 (+77.3%) | 5.27 | 420.24 | Regression |
| `DeepFilterNet3\df_dec.onnx` | `ws=512 MiB` / combined | n/a | n/a | n/a | n/a | Failed (`OOM`) |
| `whisper-tiny\decoder_model.onnx` | Baseline (`0` / `0`) | 7884.41 | 0.62 | **0.86** | **1470.03** | Baseline |
| `whisper-tiny\decoder_model.onnx` | `persistent=1` | 5434.31 | 0.61 (-1.6%) | 1.02 | 1440.89 | Neutral/Noise |
| `whisper-tiny\decoder_model.onnx` | `ws=512 MiB` | 4719.74 | 0.64 (+3.2%) | 0.96 | 1433.24 | Slight regression |
| `whisper-tiny\decoder_model.onnx` | `persistent=1, ws=512 MiB` | 5223.35 | 0.74 (+19.4%) | 1.73 | 1069.60 | Regression |
| `madlad400-3b-mt\decoder_model_quantized.onnx` | All 4 configs | 13.4s–33.2s | n/a | n/a | n/a | Failed (`DynamicQuantizeLinear` / `MatMulInteger` unsupported by TRT-RTX parser) |

## Recommendation

- Keep `TRACKDUB_TRT_RTX_PERSISTENT_CONTEXT_MEMORY` and `TRACKDUB_TRT_RTX_MAX_WORKSPACE_MB` as opt-in runtime controls.
- Once per-model `decoder_joint` TRT options are merged (PR #775), `nv_persistent_context_memory=1` is a strong candidate specifically for Parakeet `decoder_joint-model.onnx` after end-to-end ASR parity validation.
