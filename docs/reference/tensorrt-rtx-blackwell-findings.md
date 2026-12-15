# TensorRT RTX & NVIDIA Blackwell (RTX 5070 / SM 12.0) Findings

Observed and verified **2026-12-14** on local Windows x64 hardware with TensorRT-RTX EP ABI `0.5.0` (`cu13`).

> **Implementation status:** Measurements below come from local harnesses (`DevHost`, a custom ORT
> dynamic-options harness, and Python `IoBinding`) and are not automatically shipped runtime
> behavior. Where a finding describes runtime configuration or controls, it labels whether that
> path is implemented in this revision or is an experimental/PR-branch result.

## Hardware & Runtime Environment (Tier 3)

- **GPU:** NVIDIA GeForce RTX 5070 (`12227 MiB` VRAM, Blackwell compute capability `SM 12.0`)
- **Driver / CUDA:** NVIDIA driver `621.47` (`32.0.16.2147`), CUDA UMD `13.5`, Compute Sanitizer `2026.4.0.0` (CUDA `v13.5`) / `2026.3.0.0` (CUDA `v13.4`)
- **OS:** Windows 11 `10.0.26300` (`x64`)
- **TRT-RTX EP ABI Plugin:** `0.5.0` (`cu13\win-x64\onnxruntime_providers_nv_tensorrt_rtx.dll`)
- **Quantization & Python Tooling:** `nvidia-modelopt 0.46.1`, `onnxruntime 1.30.0` (`MatMulNBitsQuantizer`), `olive-ai 0.13.0`
- **Runners:** `Trackdub.Benchmarks.DevHost.exe` (`--provider trt-rtx --io-mode device-bound --cuda-graphs on`), custom ORT dynamic-options harness, and ORT Python `IoBinding` (`cuda:0`)

## Evidence Tiers & Upstream References

- **Tier 1 (`nvidia-cuda-docs` MCP):**
  - cuDNN SM `12.0` matmul support matrix: supports `FP32`, `BF16`, `FP16`, `INT8`, `E4M3` (`FP8`, including `VEC64_UE8M0` block-scaled), and `E2M1` (`FP4`, `VEC32_UE4M3` / `F8_128x4` block-scaled on cuDNN `9.15+`/`9.21+`); blocked `INT4` (`DequantizeLinear -> MatMul`) is not in the SM `12.0` cuDNN matmul matrix.
  - cuDNN Frontend `graph.get_workspace_size()`: engine plan creation fails with `OutOfMemory` when capped below the graph's max-shape workspace requirement.
  - CUDA Graphs (§4.2.5.4–4.2.5.5 *Physical Memory Footprint & Performance Considerations*): graph memory nodes retain physical pool mappings per stream, while cross-stream or pool-trim/context changes incur OS-level remapping overhead.
  - cuDNN `9.15.1` / `9.16.0` Release Notes: `LayerNorm` and `RMSNorm` runtime plan compilation can be protracted on compute capability `12.0` devices (and can emit false-positive barrier warnings under `compute-sanitizer synccheck`).
- **Tier 2 (`Trackdub` PRs & Audits):**
  - [PR #774](https://github.com/MesilimLLC/Trackdub/pull/774): EP-context TRT profile alignment & `cache warm` reuse.
  - [PR #775](https://github.com/MesilimLLC/Trackdub/pull/775): `DeviceBoundTensor` + `OrtIoBinding` in `ParakeetTdtGreedyDecoder` and bounded `nv_profile_*` profiles.
  - [PR #776](https://github.com/MesilimLLC/Trackdub/pull/776): `nv_persistent_context_memory` & `nv_max_workspace_size` A/B + bounded re-benchmark; audit `trt-rtx-persistent-context-workspace-ab-2026-12-14.md` lands with that PR.
  - [PR #777](https://github.com/MesilimLLC/Trackdub/pull/777): dynamic `nv_weight_streaming_budget` (`SetEpDynamicOptions`) + MADLAD quantization & static KV-cache evaluation; audit `madlad-trt-rtx-quantization-kvcache-eval-2026-12-14.md` lands with that PR.

## Key Findings

### 1. Bounded `nv_profile_*` Shapes Eliminate `512 MiB` Workspace OOMs & Unlock `nv_persistent_context_memory=1` (Experimental A/B)

Without explicit `nv_profile_*` bounds, TensorRT-RTX assumes an implicit `[0, 1, 32767]` dynamic range, requesting `609,384,984 B` workspace on `parakeet\decoder_joint-model.onnx` and `538,805,248 B` on `DeepFilterNet3\enc.onnx` (failing with `OutOfMemory` under `nv_max_workspace_size=512 MiB`) while regressing `DeepFilterNet3` under `nv_persistent_context_memory=1` (+6.6% to +77.3% p50).

Re-benchmarking the exact same models with bounded `nv_profile_min/opt/max_shapes` + CUDA `IoBinding` + `enable_cuda_graph=1` (`100` measured runs) eliminated **all** OOMs:

| Model (Bounded Profile) | Config | Before (Unbounded) | After (Bounded `nv_profile_*`) |
|---|---|---:|---:|
| `parakeet\decoder_joint-model.onnx` | `persistent=1` | `2.53 -> 1.17 ms` p50 | **`0.372 -> 0.316 ms` p50 (-15.1%)**, `2.084 -> 1.240 ms` p95 (-40.5%), **`2119.8/s` (+78.5%)** |
| `parakeet\decoder_joint-model.onnx` | `ws=512 MiB` | Failed (`OOM: 609 MB`) | **`0.260 ms` p50 (-30.1%)**, **`0.742 ms` p95 (-64.4%)**, **`2630.7/s` (+121.5%)** |
| `DeepFilterNet3\enc.onnx` | `ws=512 MiB` / `combined` | Failed (`OOM: 539 MB`) | `2.869 ms` p50 (no OOM) / **`2.500 ms` (-2.7%, `339.7/s`)** |
| `DeepFilterNet3\erb_dec.onnx` | `persistent=1` / `ws=512 MiB` | +6.6% p50 / Failed (`OOM`) | **`4.005 ms` (-30.3%)** / **`4.101 ms` (-28.7%, `226.5/s`)** |
| `DeepFilterNet3\df_dec.onnx` | `persistent=1` / `ws=512 MiB` | +77.3% p50 / Failed (`OOM`) | **`3.045 ms` (-17.0%)** / **`3.035 ms` (-17.3%)** |

- **Output parity (experimental):** On a harness-bounded `decoder_joint-model.onnx` profile, `nv_persistent_context_memory=1` vs `0` produced **0 bit diffs (`max_abs_diff = 0`)** across all 4 output tensors. This is not the shipped Parakeet path in this revision: [ParakeetTdtOnnxAudioTranscriptionEngine.cs](../../src/Trackdub.Inference.Onnx/ParakeetTdt/ParakeetTdtOnnxAudioTranscriptionEngine.cs) bounds only the encoder (`TrtEncoderOptions`) and sets no `nv_persistent_context_memory`, and [ParakeetTdtGreedyDecoder.cs](../../src/Trackdub.Inference.Onnx/ParakeetTdt/ParakeetTdtGreedyDecoder.cs) still uses `RunWithRetry`. The `DeviceBoundTensor` + `OrtIoBinding` result — managed `decoder_joint` `p50` **-43%** (`0.79 -> 0.45 ms`, `WORDS MATCH: True`) — is a PR-branch finding from #775 and is not enabled here.
- `TRACKDUB_TRT_RTX_MAX_WORKSPACE_MB` and `TRACKDUB_TRT_RTX_PERSISTENT_CONTEXT_MEMORY` are **proposed** opt-in overrides from #776; this revision has no readers for either variable.

### 2. Dynamic Weight Streaming (`nv_weight_streaming_budget`) Frees `1.95 GB` Idle VRAM Without Eviction (Experimental Harness)

Measured with a custom ORT dynamic-options harness on `whisper-medium\onnx\decoder_model.onnx` (`1743.0 MB`) on the repo's TFMs `net11.0` and `net11.0-windows10.0.19041.0` ([Directory.Build.props](../../Directory.Build.props)):

| Phase / Setting | Latency | Adapter VRAM (`nvidia-smi`) | Output vs Baseline |
|---|---:|---:|---|
| Non-streamable baseline (`DevHost`, 30 runs) | `4.94 ms` p50 (`200.56/s`) | — | Reference |
| Streamable `100%` (`DevHost`, 30 runs) | **`4.62 ms` p50 (`212.48/s`)** | — | Zero throughput regression |
| Streamable `1M` active inference (`DevHost`, 30 runs) | `87.25 ms` p50 (`11.49/s`) | — | ~18x PCIe streaming slowdown |
| Live session loaded + warm (`100%`, `enable_cuda_graph=1`) | `30.75 ms` | `4855 MiB` | Reference (`51,865` logits) |
| Idle shrink via `TrySetWeightStreamingBudget("1")` | `333.35 ms` | **`2908 MiB` (-1,947 MiB)** | identical |
| Restored via `TrySetWeightStreamingBudget("100%")` (pass #1 → #2) | `265.97 ms` → **`25.82 ms`** | `5264 MiB` | **0 / 51,865 bit diffs (`max_abs_diff = 0`)** |

The repo's interop owner, [OrtEpDynamicOptions.cs](../../src/Trackdub.Inference.Onnx/WindowsMl/OrtEpDynamicOptions.cs), exposes only `TrySetWorkloadType` in this revision; `TrySetWeightStreamingBudget` and `nv_weight_streaming_budget` are not implemented here. Because active inference at low budgets incurs PCIe streaming overhead (`87.25 ms`), PR #777 proposes a pool policy that shrinks idle streamable sessions (`"1"`) under VRAM pressure before falling back to LRU eviction and restores `"100%"` on lease (`BuildLease`). That policy is **not** active in this revision: [InferenceSessionPool.Admission.cs](../../src/Trackdub.Inference.Onnx/Pool/InferenceSessionPool.Admission.cs) evicts and disposes idle sessions directly, `BuildLease` only constructs a lease, and [MadladTrtProfiles.cs](../../src/Trackdub.Inference.Onnx/Madlad/MadladTrtProfiles.cs) sets only CUDA-graph and shape-profile options.

### 3. Blackwell SM 12.0 Quantization Matrix (4-Layer MADLAD T5 Decoder Slice + Live `madlad400-3b-mt`)

Evaluated on a 4-layer T5 decoder slice (`d_model=1024, d_ff=8192, num_heads=16, d_kv=128, VOCAB_SLICE=32000`, plus cached `madlad400-3b-mt\decoder_model_quantized.onnx`):

| Variant | Tool / Ops | Disk (MB) | Process VRAM Delta (MiB) | Cold Load (ms) | p50 (ms) | Throughput (/s) | Cosine vs FP16 | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Cached `decoder_model_quantized.onnx` | `DynamicQuantizeLinear` + `MatMulInteger` | 1782.4 | n/a | 13.4s–33.2s | n/a | n/a | n/a | **Rejected by TRT-RTX parser** |
| FP16 baseline (`S=1`) | Native FP16 | 382.5–401.1 | 544 | 5,911.9 | 1.06 | 907.1 | 1.000000 | Baseline |
| FP8 Q/DQ (`dq_only=False`, `S=1`) | `modelopt 0.46.1` (`fp8`) | 383.6 | **329 (-39.5%)** | 11,597.3 | 1.00 | 934.9 | **0.994886** | Unfolded constants on disk |
| **FP8 `dq_only=True` + FP32 RMSNorm (`S=1`)** | `modelopt 0.46.1` (`fp8`, `dq_only=True`) | **201.7 (-49.7%)** | — | 12,314.8 | **0.659 (-37.9%)** | **1099.7 (+21.2% vs FP16 907.1/s)** | **0.994376** | **Best overall (disk + speed)** |
| **FP8 `dq_only=True` + FP32 RMSNorm (`S=256`)** | `modelopt 0.46.1` (`fp8`, `dq_only=True`) | **201.7 (-49.7%)** | — | 13,350.6 | **1.061 (-31.5% vs FP16 1.550 ms)** | **904.7 (+39.9% vs S=256 FP16 646.6/s)** | 0.959175 *(1-sample calib)* | Needs multi-sample calib |
| INT4 WoQ (`DQ -> MatMul`, `S=1`) | `modelopt 0.46.1` (`int4`, `rtn_dq`, opset 21) | 101.7 | n/a | n/a | n/a | n/a | n/a | **Failed (`MyelinCheckException: cudnn_graph_utils.h:441`)** |
| INT4 `MatMulNBits` (`S=1`) | ORT `MatMulNBitsQuantizer` | **98.7 (-74.2%)** | 515 | 9,928.3 | 1.42 (+34.0%) | 625.1 | 0.987792 | Dequantizes to 515 MiB runtime (vs 544 MiB FP16); 34% slower |
| NVFP4 | `modelopt 0.46.1` (`quantize_mode="nvfp4"`) | n/a | n/a | n/a | n/a | n/a | n/a | **Unsupported (`Invalid quantization mode choice`)** |

### 4. Static `[1, 16, 512, 128]` KV-Cache vs Uncached Recompute

| Variant (4-Layer T5 Decoder, FP16) | Cold Load (ms) | p50 (ms) | p95 (ms) | Throughput (/s) |
|---|---:|---:|---:|---:|
| Uncached recompute (`S = 1`) | 5,911.9–10,300.3 | 1.061 | 1.544 | 851.6–907.1 |
| Uncached recompute (`S = 128`) | 8,298.3–18,918.6 | 1.191–1.31 | 1.89–2.066 | 716.2–722.7 |
| Uncached recompute (`S = 256`) | 9,192.6–10,955.3 | 1.550–1.57 | 1.90–1.908 | 612.8–646.6 |
| Naive static KV-cache (un-aliased I/O + full-512 mask blend) | **5,441.8** | 2.70 | 3.37 | 364.1 |
| **Fixed static KV-cache (`scatter` + precomputed cross-attn K/V + ping-pong GPU `IoBinding`)** | 8,840.1 | **1.966 (-27.2% vs naive)** | 3.915 | **432.1 (+18.7% vs naive)** |

Ping-pong GPU-resident `IoBinding` + single-slot `torch.scatter` + precomputed encoder cross-attention K/V recovers **27.2%** over naive static KV-cache, but uncached `FP8 dq_only` (`0.659–1.061 ms`) remains faster on `<= 256`-token translation segments because static `[1, 16, 512, 128]` attention still reads/attends across all 512 padded slots.

### 5. EP-Context AOT Reuse & Windows Compute Sanitizer Notes

- **EP-context AOT profile alignment:** Aligning `EpContextTrtProfiles` and registering TRT-RTX EP in `EpContextWarmupService` before `TryResolveLoadPath` restored `cache warm` reuse on Parakeet encoder (`"compiled": 0, "reused": 1`).
- **Compute Sanitizer on non-admin Windows:** Both CUDA `v13.5` (`2026.4.0.0`) and `v13.4` (`2026.3.0.0`) terminated every child target (`DevHost`, `Python`, `nvcc -lineinfo` sample) with `Target application terminated before first instrumented API call` under `--target-processes all` and `application-only` in a non-admin shell (`IsInRole(Administrator) == False`); run from an elevated prompt when GPU-side sanitizer traces are needed.

## Follow-Up Work

1. **Full MADLAD-400 3B FP8 `dq_only=True` export:** Calibrate with a multi-sample translation dataset (`cos >= 0.99` at `S=256`) and FP32-safe RMSNorm to capture both the ~2x disk reduction and -31% to -38% latency win.
2. **Per-model bounded `nv_max_workspace_size` evaluation:** Test `512 MiB` caps specifically on models with tight `nv_profile_*` bounds (`decoder_joint`, `DeepFilterNet3`).
3. **Elevated Compute Sanitizer sweep:** Run Compute Sanitizer (`memcheck` / `initcheck`) from an Administrator prompt if deep CUDA kernel trace verification is needed on future EP upgrades.
