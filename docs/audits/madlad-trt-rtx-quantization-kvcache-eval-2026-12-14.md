# TensorRT-RTX Weight Streaming & MADLAD-400 Quantization / Static KV-Cache Evaluation

**Date:** 2026-12-14  
**Hardware:** NVIDIA GeForce RTX 5070 (Blackwell SM 12.0, 12227 MiB VRAM, driver `32.0.16.2147`)  
**Provider:** TensorRT-RTX EP ABI plugin `0.5.0` (`cu13\win-x64\onnxruntime_providers_nv_tensorrt_rtx.dll`)  
**Tools:** `Trackdub.Benchmarks.DevHost --provider trt-rtx --io-mode device-bound --cuda-graphs on`, custom ORT dynamic-options harness, `nvidia-modelopt 0.46.1`, `onnxruntime 1.30.0` (`MatMulNBitsQuantizer`)

---

## Part A — Dynamic Weight Streaming (`nv_weight_streaming_budget` via `SetEpDynamicOptions`)

### Implementation Summary
- Moved `OrtEpDynamicOptions` from `WindowsMl/` to `src/Trackdub.Inference.Onnx/OrtEpDynamicOptions.cs` (namespace `Trackdub.Inference.Onnx`), removed the Windows-only platform restriction, refactored `TrySetOption(...)`, and added `TrySetWeightStreamingBudget(InferenceSession, string budget, out string? error)`. Verified `OrtEpDynamicOptionsTests` passes on **both** `net11.0` and `net11.0-windows10.0.19041.0` (14/14 passed).
- Added `TRACKDUB_TRT_RTX_WEIGHT_STREAMING` in `TrackdubEnvironmentVariables` and `OnnxExecutionSessionFactory.TensorRtOptions.cs` (`1`/`true`/`on` → `"100%"`, `0`/`false`/`off` → `"0"`, explicit size/percentage passthrough).
- Added `nv_weight_streaming_budget = "100%"` to `MadladTrtProfiles` (`Encoder` / `Decoder`; omitted from Classic TRT profiles).
- Wired `SessionPoolKey.SupportsWeightStreaming` and `InferenceSessionPool` shrink-before-evict (`TryShrinkLruIdle` calls `setWeightStreamingBudget(session, "1")` and reduces pool reservation before evicting) + restore-on-lease to the configured weight-streaming budget. Restoration reserves the additional admission delta first; if admission cannot fit it, the session remains usable at its reduced budget. Eviction remains the fallback when shrinking fails or is insufficient.

### Live RTX 5070 Gate Measurements (`whisper-medium\onnx\decoder_model.onnx`, 1743.0 MB)

#### 1. Steady-state overhead (`100%` streamable vs non-streamable, `DevHost`, 30 runs)
| Mode | `TRACKDUB_TRT_RTX_WEIGHT_STREAMING` | Cold Load (ms) | p50 (ms) | p95 (ms) | Throughput (passes/s) |
|---|---|---:|---:|---:|---:|
| Non-streamable baseline | *(unset)* | 26,202.80 | 4.94 | 5.31 | 200.56 |
| Streamable (100% resident) | `100%` | **22,998.67** | **4.62** | **5.08** | **212.48** |
| Streamable (1 MB budget) | `1M` | 23,751.29 | 87.25 | 89.35 | 11.49 |

Streamable `100%` exhibits **no steady-state throughput regression** versus non-streamable (`4.62 ms` vs `4.94 ms` p50).

#### 2. Dynamic shrink (`"1"`) → restore (`"100%"`) cycle with `enable_cuda_graph=1`
| Phase | Latency (ms) | Adapter VRAM (`nvidia-smi`) | Output vs Baseline |
|---|---:|---:|---|
| Loaded + Warm (`100%`) | 30.75 | 4855 MiB | Reference (`51,865` logits) |
| After `TrySetWeightStreamingBudget("1")` | 333.35 | **2908 MiB (-1947 MiB)** | identical |
| After `TrySetWeightStreamingBudget("100%")` pass #1 (reloading weights) | 265.97 | 5264 MiB | **bit_diffs = 0 / 51,865 (`max_abs_diff = 0`)** |
| After `TrySetWeightStreamingBudget("100%")` pass #2 (steady state) | **25.82** | 5264 MiB | bit-identical |

Shrinking an idle 1.74 GB decoder with `nv_weight_streaming_budget = "1"` released **1,947 MiB VRAM immediately** without session disposal, and restoring `"100%"` under `enable_cuda_graph=1` returned **bit-identical** logits and full execution speed.

---

## Part B — MADLAD-400 Quantization & Static KV-Cache Evaluation

Since only CPU `DynamicQuantizeLinear`/`MatMulInteger` ONNX artifacts (`madlad400-3b-mt`) were present locally (not `trt_rtx_mixed_fp16_fp32`), we evaluated a faithful **4-layer T5 decoder slice** matching `madlad400-3b-mt/config.json` (`d_model=1024`, `d_ff=8192`, `num_heads=16`, `d_kv=128`, `VOCAB_SLICE=32000`, `MAX_SEQ=512`) across quantization formats and KV-cache layouts under TensorRT-RTX 0.5.0 on RTX 5070.

### 1. Quantization Format Comparison (Uncached S=1 step, `DevHost`, 50 runs)
| Variant | Tool / Ops | Disk (MB) | Process VRAM Delta (MiB) | Cold Load (ms) | p50 (ms) | p95 (ms) | Throughput (passes/s) | Cosine vs FP16 | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Cached `decoder_model_quantized.onnx`** | `DynamicQuantizeLinear` + `MatMulInteger` | 1782.4 | n/a | 13,433–33,163 | n/a | n/a | n/a | n/a | **Rejected** (`No graph will run on TRT`) |
| **FP16 baseline** | Native FP16 | 382.5 | 544 | **5,911.94** | 1.06 | **1.44** | 907.14 | 1.000000 | Works cleanly |
| **FP8 Q/DQ** | `nvidia-modelopt 0.46.1` (`quantize_mode="fp8"`, `Float8E4M3FN`) | 383.6 | **329 (-39.5%)** | 11,597.26 | **1.00 (-5.7%)** | 1.46 | **934.90** | **0.994886** | **Works; -39.5% VRAM** |
| **INT4 WoQ (DQ->MatMul)** | `nvidia-modelopt 0.46.1` (`int4`, `rtn_dq`, opset 21) | 101.7 | n/a | n/a | n/a | n/a | n/a | n/a | **Failed** (`MyelinCheckException: cuDNN no valid engine configs`) |
| **INT4 `MatMulNBits`** | `onnxruntime.quantization.MatMulNBitsQuantizer` | **98.7 (-74.2%)** | 515 | 9,928.29 | 1.42 (+34.0%) | 2.98 | 625.06 | 0.987792 | Runs, but **slower (+34%) & 515 MiB VRAM** |
| **NVFP4** | `nvidia-modelopt 0.46.1` (`quantize_mode="nvfp4"`) | n/a | n/a | n/a | n/a | n/a | n/a | n/a | **Unsupported** (`Invalid quantization mode choice: nvfp4`) |

#### Quantization Takeaways for MADLAD-400
1. **Existing `DynamicQuantizeLinear` (`_quantized.onnx`)** cannot run on TensorRT-RTX 0.5.0.
2. **ModelOpt opset-21 INT4 WoQ (`rtn_dq`)** fails Myelin/cuDNN compilation on TRT-RTX 0.5.0 + Blackwell SM 12.0.
3. **`com.microsoft::MatMulNBits`** compiles with 3.88x smaller disk size (`98.7 MB` vs `382.5 MB`), keeps runtime VRAM close to FP16 (`515 MiB` vs `544 MiB`), and **regresses step latency by +34%** (`1.42 ms` vs `1.06 ms`).
4. **On the tested four-layer decoder slice**, FP8 Q/DQ (`Float8E4M3FN`) reduced VRAM by **39.5% (`329 MiB` vs `544 MiB`)** and met the `0.99` cosine target for the measured `S=1` run (`0.9949`), with slightly faster decode latency (`1.00 ms` vs `1.06 ms`) at ~2x longer cold compile (`11.6 s` vs `5.9 s`, mitigated by `.epc` caching). `MatMulNBits` also runs, but was slower and kept runtime VRAM close to FP16 in this slice. This does not establish full-model viability: the later `S=256` FP8 result had `0.959175` cosine, below the `0.99` target. To realize disk savings alongside VRAM savings on a full 3B export, externalized FP8 weight initializers must avoid keeping unquantized FP16 shadow constants (`lm_head` / norms).

### 2. Static-Shape Fixed-Capacity `[1, 16, 512, 128]` KV-Cache vs Uncached Recompute (`DevHost`, 50 runs, FP16)
| Variant | Cold Load (ms) | p50 (ms) | p95 (ms) | Throughput (passes/s) |
|---|---:|---:|---:|---:|
| Uncached recompute (`S = 1`) | 5,911.94 | 1.06 | 1.44 | 907.14 |
| Uncached recompute (`S = 128`) | 8,298.33 | 1.31 | 1.89 | 716.15 |
| Uncached recompute (`S = 256`) | 9,192.58 | 1.57 | 1.90 | 612.80 |
| Naive static KV-cache (`[1, 16, 512, 128]` per layer, full-tensor blend + un-aliased I/O) | **5,441.76** | **2.70** | **3.37** | **364.11** |

#### KV-Cache Takeaways
- A naive static KV-cache graph that exposes `[1, 16, 512, 128]` self-attention K/V tensors as separate per-step graph inputs/outputs and blends across all 512 slots on each step **regresses per-step latency (+72% vs uncached `S=256`, +155% vs `S=1`)**. At full 32 layers, that equals **64 separate `[1, 16, 512, 128]` FP16 buffers (~134 MB) read/written per generated token**.
- Static KV-cache for MADLAD on TRT-RTX should only be adopted together with:
  1. **Device-bound ping-pong buffer reuse** (`DeviceBoundTensor` + `OrtIoBinding` across all decode steps with zero host copy/reallocation),
  2. **In-place index slice / `ScatterND` update** instead of full-512-slot elementwise blending, and
  3. **Separated one-shot cross-attention K/V precomputation** per segment (moving the `enc_len` linear projections out of the per-token loop).


---

## Re-benchmark After Fixes (RTX 5070, GPU `IoBinding`, 100 Runs)

Based on our initial benchmark and `nvidia-cuda-docs` MCP verification:
- **Fix A (`dq_only=True` FP8 + FP32-safe RMSNorm):** Computing RMSNorm variance/rsqrt in `FP32` eliminates TRT-RTX FP16 `LayerNorm`/`Reduce` overflow warnings, and `modelopt.onnx.quantization.quantize(..., quantize_mode="fp8", dq_only=True, high_precision_dtype="fp16")` folds weights into 1-byte `FLOAT8E4M3FN` initializers (`235` in `s1`, `299` in `s256`).
- **Fix B (`torch.scatter` + Precomputed Cross-Attn K/V + Ping-Pong GPU `IoBinding`):** Moves cross-attention `ck`/`cv` out of the decode loop, replaces the `[1, 16, 512, 128]` elementwise mask blend with single-slot `scatter`, and binds two alternating GPU `OrtValue` KV buffer sets (`A <-> B`) with zero PCIe KV copies per step.
- **Why INT4 WoQ (`rtn_dq`) failed (`nvidia-cuda-docs` SM 12.0 matrix):** cuDNN Graph on SM `12.0` supports `FP32`, `BF16`, `FP16`, `INT8`, `E4M3` (`FP8`), and block-scaled `E2M1` (`FP4`), not standard ONNX blocked `INT4` (`DequantizeLinear -> MatMul`).

| Variant (After Fix) | Disk (MB) | Cold Load (ms) | p50 (ms) | p95 (ms) | Throughput (passes/s) | Parity vs FP16 |
|---|---:|---:|---:|---:|---:|---|
| Uncached `S=1` FP16 (`rms_fp32`) | 401.1 | 10,300.3 | 1.061 | 1.544 | 851.6 | Reference |
| **Uncached `S=1` FP8 (`dq_only=True`)** | **201.7 (-49.7%)** | 12,314.8 | **0.659 (-37.9%)** | 1.716 | **1099.7 (+29.1%)** | `cos = 0.994376` |
| Uncached `S=128` FP16 (`rms_fp32`) | 401.1 | 18,918.6 | 1.191 | 2.066 | 722.7 | Reference |
| Uncached `S=256` FP16 (`rms_fp32`) | 401.1 | 10,955.3 | 1.550 | 1.908 | 646.6 | Reference |
| **Uncached `S=256` FP8 (`dq_only=True`)** | **201.7 (-49.7%)** | 13,350.6 | **1.061 (-31.5%)** | **1.403 (-26.5%)** | **904.7 (+39.9%)** | `cos = 0.959175` (1-sample calib) |
| **Fixed Static KV-Cache FP16 (Ping-Pong `IoBinding`)** | 367.6 | **8,840.1** | **1.966 (-27.2% vs naive 2.70 ms)** | 3.915 | **432.1 (+18.7% vs naive)** | — |

- `dq_only=True` FP8 cuts disk size by **2.0x** (`401.1 MB -> 201.7 MB`) and improves decode speed by **-37.9% p50** (`1.061 ms -> 0.659 ms` at `S=1`) and **-31.5% p50** at `S=256`. (Longer sequences need multi-sample calibration data to hold `cos >= 0.99`.)
- Ping-pong GPU `IoBinding` + `scatter` + precomputed cross-attention K/V cut static KV-cache latency by **-27.2%** (`2.70 ms -> 1.966 ms`), though uncached `FP8 dq_only` (`0.659–1.061 ms`) still leads on `<= 256`-token segments because `[1, 16, 512, 128]` self-attention still scans all 512 padded slots.
