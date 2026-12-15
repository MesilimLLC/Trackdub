# Qualcomm QNN & Windows ARM64 (Snapdragon X2 Elite) Findings

Observed and verified **2026-12-14** on Qualcomm Device Cloud (QDC) sessions `sa1109938` and `sa1110251`.

## Hardware & Runtime Environment (Tier 3)

- **Device:** Snapdragon X2 Elite (`X2E88100`, ARM64, 18-core Qualcomm Oryon CPU)
- **NPU:** Qualcomm Hexagon NPU, driver `30.0.225.0`
- **GPU:** Qualcomm Adreno X2-90 GPU, driver `32.0.157.0`
- **OS:** Windows 11 `10.0.28000` (ARM64)
- **WinML QNN Catalog EP:** `Microsoft.WinML.Qualcomm.QNN.EP.Framework.2` `2.2510.57.0` (`QnnHtp.dll` / `QnnGpu.dll`)
- **Runner:** Self-contained `net11.0-windows10.0.19041.0` `win-arm64` `Trackdub.Benchmarks.DevHost.exe` and `Trackdub.Cli.exe`

## Evidence Tiers & Upstream References

- **Tier 1 (Microsoft Learn):** `OrtEnv.GetEpDevices()` -> filter by `QNNExecutionProvider` and `OrtHardwareDeviceType` (`NPU` vs `GPU`) -> `SessionOptions.AppendExecutionProvider(env, [device], options)` ([select-execution-providers](https://learn.microsoft.com/windows/ai/new-windows-ml/select-execution-providers)).
- **Tier 2 (`github:microsoft/onnxruntime@d889b8bd`):**
  - `onnxruntime/core/providers/qnn/qnn_provider_factory.cc:162-176`: when `backend_path` / `backend_type` are omitted, `QNN_Provider::CreateIExecutionProvider` automatically resolves `QnnHtp.dll` (for `OrtHardwareDeviceType_NPU`) or `QnnGpu.dll` (for `OrtHardwareDeviceType_GPU`) relative to the QNN EP DLL directory.
  - `onnxruntime/core/providers/qnn/qnn_execution_provider.cc:422-440`: `htp_performance_mode` defaults to `kHtpDefault` (`rpc_polling_time = 0`), whereas `"burst"` sets `rpc_polling_time = 9999`, `kSleepMinLatency`, and `kDcvsDisable` (`qnn_htp_power_config_manager.cc:160-164`). `htp_graph_finalization_optimization_mode` defaults to `kDefault` (`"0"`).
- **Tier 2 (`github:microsoft/winml-cli@da21174e`):**
  - `src/winml/modelkit/session/ep_device.py:377-389`: sets `"htp_performance_mode": "burst"` and `"htp_graph_finalization_optimization_mode": "3"` as defaults for `QNNExecutionProvider` on `npu`.

## Key Findings

### 1. QNN HTP Options (`burst` + `opt=3`) Deliver 3.1x–7.6x Lower Latency

Passing `"htp_performance_mode": "burst"` and `"htp_graph_finalization_optimization_mode": "3"` on `QNNExecutionProvider` (`OrtHardwareDeviceType.NPU`) in [WinMlCatalogSessionOptionsExtensions.cs](../../src/Trackdub.Inference.Onnx/WinMlCatalog/WinMlCatalogSessionOptionsExtensions.cs) unlocked full Hexagon HTP throughput without hardcoding `backend_path`:

| Model | `null` QNN opts (avg) | `burst` + `opt=3` (avg / p50) | Speedup vs `null` | Profiled QNN node-time share |
|---|---:|---:|---:|---|
| `2d106det_qdq_int8` (`1,3,192,192`) | 1.08 ms | **0.143 ms** / **0.141 ms** | **7.55x** | `93.7%` (`1` QNN / `2` CPU) |
| `scrfd_500m_qdq_int8` (`1,3,640,640`) | 1.43 ms | **0.459 ms** / **0.455 ms** | **3.11x** | `76.8%` (`1` QNN / `10` CPU) |

### 2. Dynamic Symbolic Dimensions Leave 88.1%–99.8% of Profiled Node Time on CPU

QNN HTP requires static tensor shapes. On models with symbolic axes (`batch`, `seq_len`), ORT placed almost the entire graph on `CPUExecutionProvider`. Pinning those symbolic dimensions via `SessionOptions.AddFreeDimensionOverrideByName` flipped them to **100% QNN HTP**:

| Model | Symbolic Input | Without Override (`burst` + `opt=3`) | With `AddFreeDimensionOverrideByName` | Speedup |
|---|---|---:|---:|---|
| `latentsync_vae_enc` | `sample: [-1,3,512,512]` (`batch`) | `1656.25 ms` (`99.8%` CPU node time; `3003` CPU nodes) | **87.43 ms** (`100.0%` QNN node time; `0` CPU nodes) | **19x vs CPU, 7.2x vs DML** |
| `cosyvoice_flow_fp32` | `token: [1,-1,512]` (`seq_len`) | `18.58 ms` (`88.1%` CPU node time; `4160` CPU nodes) | **1.28 ms** (`100.0%` QNN node time; `0` CPU nodes) | **14.5x vs partial QNN, beats `1.88 ms` CPU** |

The percentages are shares of profiled node execution time, not percentages of graph nodes; CPU node counts are reported separately.

### 3. Input-Boundary `QuantizeLinear` Masks QNN Execution in `GetEpDeviceForInputs()`

For static INT8 QDQ models (`2d106det_qdq_int8`, `scrfd_500m_qdq_int8`), ORT places the input `QuantizeLinear` and output `DequantizeLinear` nodes on `CPUExecutionProvider` and fuses the entire quantized body into a single `QNNExecutionProvider` node. Because `InferenceSession.GetEpDeviceForInputs()` only inspects input-boundary nodes, it reported `CPUExecutionProvider` and caused explicit `qnn` benchmarks to fail.

[OnnxModelBenchmarkRunner.cs](../../src/Trackdub.Inference.Onnx/OnnxModelBenchmarkRunner.cs) now verifies QNN execution via ORT profiling (`AnalyzeProfileExecutionProviderCoverage`) when `GetEpDeviceForInputs()` reports `cpu`, logs exact QNN vs CPU node counts and time percentages, and warns when QNN executes `< 10%` of node time (e.g., `latentsync_whisper_qdq_int8` at `3.3%` QNN / `235` CPU nodes).

### 4. Provider Routing Matrix on Snapdragon X2 Elite (Waves 1–3, Avg ms)

| Category | Model / Quant | Oryon CPU | QNN (HTP NPU) | Adreno DML | Best Route |
|---|---|---:|---:|---:|---|
| Face Landmarks | `2d106det` (`winml` INT8 QDQ) | 6.05 | **0.143** | 5.68 | **QNN HTP** |
| Face Detection | `scrfd_500m` (`winml` INT8 QDQ) | 5.92–8.11 | **0.459** | 31.25 | **QNN HTP** |
| Lip-Sync VAE | `latentsync_vae_enc` (FP32) | 1598.67 | **87.43** *(static batch=1)* / 1656 *(dyn)* | 628.33 | **QNN HTP (static)** / **DML (dyn)** |
| Lip-Sync VAE | `latentsync_vae_dec` (FP32) | 3302.49 | 3305.36 *(dyn)* | **1169.22** | **DML (dyn)** |
| Lip-Sync Audio | `latentsync_whisper` (FP32 / QDQ INT8) | **48.03** *(INT8)* | 53.32 *(3.3% QNN)* | 53.78 *(FP32)* | **CPU (INT8)** |
| VAD | `silero_vad` (FP16 / INT8) | **0.15 / 0.19** | 0.34 / 0.50–0.73 | 1.41 / 3.18 | **CPU** (NPU dispatch overhead > tiny graph) |
| Denoiser | `dfn3` (`enc` / `erb` / `df`) | **0.38 / 0.29 / 0.12** | — | — | **CPU** |
| Audio Sep | `sepformer_osd` (`1x16000`) | **2.91** | *CPU fallback* | 64.83 | **CPU** |
| Audio Sep | `spleeter_vocals` (FP32 / QDQ INT8) | **55.60 / 56.96** | *CPU fallback* | 59.72 / *err* | **CPU** |
| TTS | `kokoro` (FP32 / FP16) | **42.30 / 61.55** | 69.67 / 87.76 *(0.4% QNN)* | *ConvTranspose err* | **FP32 CPU** |
| TTS | `cosyvoice_campplus` (FP32) | **5.31** | 38.69 *(31.2% QNN)* | *AveragePool err* | **CPU** |
| TTS | `cosyvoice_flow` (FP32) | 1.88 | **1.28** *(static seq=64)* / 18.58 *(dyn)* | 18.97 | **QNN HTP (static)** / **CPU (dyn)** |
| TTS | `cosyvoice_flow` (ModelOpt INT8) | 358.66 | 299.02 | 39.40 | **Avoid CUDA ModelOpt INT8 on ARM64** |

DirectML performance varied across the measured models: it was slower on `scrfd_500m` and the tested VAD workloads, while it was faster than CPU for `2d106det` (5.68 ms vs 6.05 ms) and the measured dynamic `latentsync_vae_enc` and `latentsync_vae_dec` cases. DirectML also failed on some tested `ConvTranspose`, `AveragePool`, and QDQ models.

Production provider ordering and benchmark auto selection are separate policies. On Windows ARM64, [QualcommAdrenoProviderOrdering.cs](../../src/Trackdub.Inference/Runtime/Planning/QualcommAdrenoProviderOrdering.cs) moves CPU ahead of DirectML for Qualcomm/Adreno GPU profiles while preserving QNN priority and explicit DirectML preference. Benchmark `--provider auto` selects CPU by default on Windows ARM64 (unless a Windows ML catalog device policy applies); use an explicit `--provider qnn` to select QNN for a benchmark. Explicit `--provider dml` remains available to benchmark DirectML.

### 5. Packaging Hygiene (`win-arm64`)

`CopyGenAiCudaSidecarToOutput` in [Directory.Build.targets](../../Directory.Build.targets) now guards `onnxruntime-genai-cuda.dll` sidecar items by `RuntimeIdentifier`; a separate output-cleanup target purges mismatched-RID `runtimes/` subdirectories (`win-x64` on `win-arm64` builds and vice versa), bringing both `Trackdub.Cli` (`42/42` native binaries `0xAA64`) and `Trackdub.Benchmarks.DevHost` (`43/43` native binaries `0xAA64`) to zero non-ARM64 binaries.

## Follow-Up Work

1. **QNN EP-context AOT compilation (`EpContextCompiler.cs`):** Cache compiled QNN HTP context binaries to eliminate the `3.6–4.0 s` (`15 s` for `latentsync_vae_enc`) cold-load compile penalty.
2. **Production `AddFreeDimensionOverrideByName` wiring:** Expose static shape overrides in QNN production sessions for fixed/padded vision and flow stages (`LatentSync` VAE, `CosyVoice` flow).
3. **Production effective-provider reporting (`OnnxExecutionSessionFactory`):** Mirror the benchmark runner's profile/node-placement verification where needed so production telemetry accurately credits `qnn` when boundary `QuantizeLinear` nodes sit on CPU.
