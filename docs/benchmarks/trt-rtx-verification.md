# TensorRT-RTX Verification (`winml` CLI, Context7, Microsoft Learn)

Date: 2026-12-24  
Host: `AMD Ryzen 7 5700X3D` / `NVIDIA GeForce RTX 5070` (12,227 MiB VRAM, driver `621.47`), Windows 11 `10.0.26300`  
Trackdub runtime pins: `Microsoft.Windows.AI.MachineLearning` (`ORT 1.30.1`), standalone TensorRT-RTX EP ABI plugin `0.5.1/cu13` (`onnxruntime_providers_nv_tensorrt_rtx.dll`)

> **Important distinction:** Static analyzer outputs (`winml analyze` unknown operators or `winml-cli v0.3.1` failures on Whisper Medium) are **advisory tooling diagnostics only**. They are **NOT** proof that TensorRT-RTX cannot run Whisper. Actual execution compatibility is established strictly by real inference evidence — and `whisper-medium` ONNX has verified `Pass` results on `trt-rtx -> tensorrt-rtx` across all three fixtures with exact ONNX WER/CER parity (`0.0000`, `0.0132`, `0.0404`).

---

## Tier 1 — Microsoft Learn Canon

Facts stated by `learn.microsoft.com` (see `windows-ml` skill `canon/provider-configuration-coverage.md`, checked 2026-12-16):

- **Exact EP name:** `NvTensorRtRtxExecutionProvider`.
- **Hardware & OS prerequisites:** NVIDIA GeForce RTX 30-series or newer; Windows 11 24H2 (build `26100`) or later for catalog-acquired EPs.
- **Acquisition:** Windows ML `2.5.96+` acquires catalog EPs through the Microsoft Store (earlier `2.4.89` used Windows Update). Trackdub also supports the standalone EP ABI plugin (`0.5.1/cu13`).
- **Selection pattern:** `GetEpDevices()` → filter by EP name and hardware type → `AppendExecutionProvider(env, devices, options)`.
- **Compilation & caching:** Generic EP-context compilation (`CompileModel`) and cache compatibility validation (`EP_SUPPORTED_PREFER_RECOMPILATION` vs optimal-only reuse) are documented separately on Learn.
- **Unresolved on Learn:** Exact `NvTensorRtRtx` engine-profile, workspace, precision, and dynamic-shape option schemas are delegated to external ONNX Runtime docs (covered in Tier 2 below).

---

## Tier 2 — Upstream ORT Documentation (Context7) & Trackdub Source Audit

Source: Context7 `/websites/onnxruntime_ai` (`https://onnxruntime.ai/docs/execution-providers/TensorRTRTX-ExecutionProvider.html`) and [`OnnxExecutionSessionFactory.TensorRtOptions.cs`](../../src/Trackdub.Inference.Onnx/OnnxExecutionSessionFactory.TensorRtOptions.cs).

| ORT TRT-RTX Option | ORT Default | Trackdub Configuration | Impact / Note |
| --- | --- | --- | --- |
| `nv_runtime_cache_path` | `""` (disabled) | Set to `ResolveTensorRtRtxRuntimeCachePath()` | Caches JIT-compiled CUDA/RTX kernels per engine across loads. |
| `enable_cuda_graph` | `true` | Explicitly set (`"1"` / `"0"` per call site & tuning) | Reduces CPU launch overhead for fixed/small graphs. |
| `nv_profile_min_shapes` / `opt` / `max` | `""` (auto) | Mapped from `trt_profile_*_shapes` when supplied | All three flags must be provided together for explicit dynamic-shape profiles. |
| `nv_multi_profile_enable` | `false` | Not forced globally | Enables multiple dynamic optimization profiles. |
| `nv_use_external_data_initializer` | `false` | Default | Useful for large EP-context models with external data files. |
| `nv_max_workspace_size` | `0` (auto) | Auto | Engine workspace ceiling in bytes. |

### `whisper-medium` TRT-RTX Warm (`109.8 s`) Trailed CUDA Warm (`76.6 s`)

On `cosmonaut-full` (101.1 s, `es`, FP32):
1. Both `encoder_model.onnx` and `decoder_model.onnx` ran on **FP32** weights. Trackdub supplied explicit shape profiles (`trt_profile_*`, mapped to `nv_profile_*`) for the encoder's `input_features` and for the no-past decoder's `input_ids` and `encoder_hidden_states`. The cause of the warm gap was not profiled.
2. As ORT warns at session creation (`VerifyEachNodeIsAssignedToAnEp`), shape-related operators partition onto CPU — incurring extra host/device synchronization per decode step.
3. Cold runs include TensorRT engine compilation (`139.7–192.3 s` for `whisper-medium`).

---

## Tier 3 — Observed RTX 5070 Evidence (Execution vs Static Analysis Kept Strictly Separate)

### A. Actual Execution Compatibility (Authoritative)

Executed with `win-x64-winml` (`--provider trt-rtx --accept-trt-rtx-license`, standalone plugin `0.5.1/cu13`):

| Model | Fixture | Actual EP | Outcome | Cold (ms) | Warm Median (ms, n=3) | RTF | Peak VRAM (MiB) | WER / CER |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | :---: |
| `whisper-medium` ONNX | `source.wav` (`en`) | `tensorrt-rtx` | **Pass** | 175,697.6 | n/a (0) | 27.725 | 7,770 | `0.0000` / `0.0000` |
| `whisper-medium` ONNX | `multi-speaker-clip` (`es`) | `tensorrt-rtx` | **Pass** | 139,739.7 | 27,376.3 | 1.118 | 7,772 | `0.0132` / `0.0115` |
| `whisper-medium` ONNX | `cosmonaut-full` (`es`) | `tensorrt-rtx` | **Pass** | 192,294.2 | 109,798.5 | 1.086 | 7,772 | `0.0404` / `0.0184` |
| `whisper-tiny` ONNX | `source.wav` (`en`) | `none` | Failed (selected CPU) | — | — | — | 180 | — |
| `whisper-tiny` ONNX | `multi-speaker-clip` (`es`) | `tensorrt-rtx` | **Pass** | 26,156.8 | 3,180.2 | 0.130 | 664 | `0.3816` / `0.1517` |
| `whisper-tiny` ONNX | `cosmonaut-full` (`es`) | `tensorrt-rtx` | **Pass** | 31,206.7 | 12,491.5 | 0.124 | 664 | `0.3872` / `0.1757` |
| `whisper-medium-genai` | `source.wav` (`en`) | `none` | Refused (family policy) | — | — | — | 0 | — |

### B. Static Analyzer Diagnostics (`winml-cli v0.3.1` — Non-Authoritative Tooling Diagnostics)

> Kept strictly separate from the compatibility table above. `winml-cli` v0.3.1 explicitly documents seq2seq Whisper models as out of scope.

- `winml sys --list-device --list-ep` detected `NVIDIA GeForce RTX 5070` (driver `32.0.16.2147`), `CPUExecutionProvider` (`1.24.6`), and `DmlExecutionProvider` (`1.24.6`), and logged a `WinMLCatalogSource` warning (`onnxruntime_providers_nv_tensorrt_rtx.dll which is not a file`) inside `winml-cli`'s bundled Python ORT `1.24.6` environment.
- `winml analyze -m <onnx> --ep nvtensorrtrtx --device gpu`:
  - `whisper-tiny/encoder_model.onnx` (495 ops, opset 14): `5` supported, `0` partial, `0` unsupported, `14` unknown op types (`OpLackOfRequiredInformationError` on dynamic `Reshape` nodes).
  - `whisper-tiny/decoder_model.onnx` (1,010 ops, opset 14): `12` supported, `0` partial, `0` unsupported, `23` unknown op types, plus one `MODEL/ConstantFolding` recommendation (`Transpose_1010`).
  - `whisper-medium/encoder_model.onnx` and `decoder_model.onnx`: exited `2` inside `winml-cli v0.3.1` (`Error: Analysis failed: 'X'`).

These static diagnostics explain gaps in `winml-cli v0.3.1`'s rule coverage for dynamic seq2seq graphs—they **do not** contradict or override the verified real-inference `Pass` evidence in Table A.
