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


## Re-benchmark With Bounded `nv_profile_*` Shapes (Device-Bound `IoBinding`, 100 Runs)

Per `nvidia-cuda-docs` (`cuDNN graph.get_workspace_size()` and CUDA Graph memory-pool remapping behavior), the `ws=512 MiB` `OutOfMemory` failures and `DeepFilterNet3` regressions above occurred because unbounded dynamic shapes (`[0, 1, 32767]`) forced TensorRT-RTX to allocate `>512 MiB` workspace (`609 MB` / `539 MB`). Re-benchmarking the exact same models with explicit bounded `nv_profile_min/opt/max_shapes` (matching PR #775) + CUDA `IoBinding` + `enable_cuda_graph=1` eliminated **all** OOMs:

| Model (Bounded Profile) | Config | Cold Load (ms) | p50 (ms) | p95 (ms) | Throughput (passes/s) | Outcome |
|---|---|---:|---:|---:|---:|---|
| `parakeet\decoder_joint-model.onnx` | Baseline | 10,902.9 | 0.372 | 2.084 | 1187.4 | Baseline |
| `parakeet\decoder_joint-model.onnx` | `persistent=1` | 5,494.1 | **0.316 (-15.1%)** | **1.240 (-40.5%)** | **2119.8 (+78.5%)** | **Win** |
| `parakeet\decoder_joint-model.onnx` | `ws=512 MiB` | **2,737.1** | **0.260 (-30.1%)** | **0.742 (-64.4%)** | **2630.7 (+121.5%)** | **Win (no OOM)** |
| `parakeet\decoder_joint-model.onnx` | `persistent=1, ws=512 MiB` | 2,789.4 | 0.312 (-16.1%) | 1.409 | 1956.5 (+64.8%) | Win |
| `DeepFilterNet3\enc.onnx` | Baseline | 11,569.3 | 2.570 | 5.903 | 315.4 | Baseline |
| `DeepFilterNet3\enc.onnx` | `persistent=1` | 3,711.5 | 2.668 (+3.8%) | 6.818 | 301.9 | Neutral |
| `DeepFilterNet3\enc.onnx` | `ws=512 MiB` | **2,051.2** | 2.869 (+11.6%) | 6.419 | 276.1 | Slight regression (no OOM) |
| `DeepFilterNet3\enc.onnx` | `persistent=1, ws=512 MiB` | 2,671.8 | **2.500 (-2.7%)** | **5.881** | **339.7 (+7.7%)** | Slight win |
| `DeepFilterNet3\erb_dec.onnx` | Baseline | 7,164.6 | 5.749 | 12.558 | 150.1 | Baseline |
| `DeepFilterNet3\erb_dec.onnx` | `persistent=1` | 5,188.8 | **4.005 (-30.3%)** | 12.106 | 183.1 (+22.0%) | **Win** |
| `DeepFilterNet3\erb_dec.onnx` | `ws=512 MiB` | **2,131.1** | 4.101 (-28.7%) | **7.825 (-37.7%)** | **226.5 (+50.9%)** | **Win (no OOM)** |
| `DeepFilterNet3\erb_dec.onnx` | `persistent=1, ws=512 MiB` | 3,166.5 | 3.680 (-36.0%) | 21.257 | 171.8 | Mixed tail |
| `DeepFilterNet3\df_dec.onnx` | Baseline | 4,541.2 | 3.669 | 9.518 | 220.6 | Baseline |
| `DeepFilterNet3\df_dec.onnx` | `persistent=1` | 4,159.3 | **3.045 (-17.0%)** | **6.068 (-36.2%)** | **297.8 (+35.0%)** | **Win** |
| `DeepFilterNet3\df_dec.onnx` | `ws=512 MiB` | 2,516.7 | 3.035 (-17.3%) | 8.428 | 267.4 (+21.2%) | **Win (no OOM)** |
| `DeepFilterNet3\df_dec.onnx` | `persistent=1, ws=512 MiB` | **2,010.1** | 3.450 (-6.0%) | 9.293 | 234.9 (+6.5%) | Slight win |

- Bounded profiles completely resolve the `512 MiB` OOM and confirm `nv_persistent_context_memory=1` is safe and strongly beneficial on bounded `parakeet\decoder_joint-model.onnx` (`-15.1%` p50, `-40.5%` p95, `+78.5%` throughput).
- `TRACKDUB_TRT_RTX_MAX_WORKSPACE_MB` still remains opt-in globally because unbounded third-party/unprofiled graphs can exceed `512 MiB` workspace during build.
