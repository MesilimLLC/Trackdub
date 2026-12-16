# Windows ML execution providers

Tier 1: Microsoft Learn only. Inventory and restrictions checked 2026-12-16. Refresh package and driver requirements before applying them.

## Included providers

| Provider | Documented coverage |
| --- | --- |
| CPU / `CPUExecutionProvider` | Included; CPU inference needs no optional catalog EP installation |
| DirectML / `DmlExecutionProvider` | Included GPU EP, listed as legacy; DirectX 12 compatibility backstop |
| Windows ML CG EP / `WinMLCGExecutionProvider` | Experimental. Available in Windows ML 2.9 experimental or later (minimum `2.9.42-experimental`), not in 1.8.x. Deployed beside the app by the `Microsoft.Windows.AI.MachineLearning` package through `WinMLCGEp.dll`; not acquired through `ExecutionProviderCatalog`. Requires a physical Direct3D 12 GPU and a file-backed ONNX model. Not supported for production. |

CPU, DirectML and the package-deployed CG EP need no catalog download. DirectML is in maintenance mode: Microsoft documents critical fixes/security updates rather than new operator or hardware optimization investment. [Supported EPs](https://learn.microsoft.com/windows/ai/new-windows-ml/supported-execution-providers), [sourcing comparison](https://learn.microsoft.com/windows/ai/new-windows-ml/windows-ml-eps-vs-bring-your-own), [DirectML status](https://learn.microsoft.com/windows/ai/new-windows-ml/webgpu-ep).

## Catalog providers

Catalog-acquired EPs require Windows 11 24H2/build 26100 or greater, compatible devices and supported drivers. Provider visibility is device-dependent. Windows ML 2.5.96 and later acquire catalog EPs through the Microsoft Store; Windows ML 2.4.89 and earlier used Windows Update. [Inventory](https://learn.microsoft.com/windows/ai/new-windows-ml/supported-execution-providers), [discovery](https://learn.microsoft.com/windows/ai/new-windows-ml/initialize-execution-providers), [acquisition channel](https://learn.microsoft.com/windows/ai/new-windows-ml/execution-provider-errors).

| EP | Name | Microsoft-documented requirements and limitations |
| --- | --- | --- |
| AMD GPU | `AMDGPUExecutionProvider` | Minimum Windows ML `2.5.96`; Adrenalin Edition 24.12.1 or later |
| MIGraphX (deprecated in 2.x) | `MIGraphXExecutionProvider` | AMD RDNA 3 or later GPU and AMD GPU driver 25.10.13.09 or later; currently not supported for GenAI scenarios. AMD recommends transitioning to `AMDGPUExecutionProvider`; planned for retirement with a new Windows ML major release |
| NVIDIA TensorRT RTX | `NvTensorRtRtxExecutionProvider` | GeForce RTX 30-series or later; recommended NVIDIA driver/CUDA combination on the requirements page |
| Intel OpenVINO | `OpenVINOExecutionProvider` | Microsoft links Intel Windows ML support for requirements and driver guidance; do not invent them under this source restriction |
| Qualcomm QNN | `QNNExecutionProvider` | Microsoft lists Snapdragon X Elite/X Plus with Hexagon NPU and a minimum driver |
| AMD VitisAI | `VitisAIExecutionProvider` | Adrenalin Edition 25.6.3 or later with NPU driver 32.00.0203.280 or later; no maximum is documented |
| WebGPU | `WebGpuExecutionProvider` | Stable from Windows ML 2.5.96 and included in `EnsureAndRegisterCertifiedAsync()`; not available in 1.8.x. Requires Windows 11 24H2+, `Microsoft.Windows.AI.MachineLearning` 2.5.96 or later, and a DirectX 12-capable GPU with up-to-date drivers |

Source for all rows: [Windows ML execution providers](https://learn.microsoft.com/windows/ai/new-windows-ml/supported-execution-providers) and [WebGPU EP](https://learn.microsoft.com/windows/ai/new-windows-ml/webgpu-ep). Read its live requirements instead of carrying an old minimum into a recommendation.

The numbers on that page as read on 2026-12-16 are below. They are a snapshot, so re-fetch the page before quoting one.

| EP | Snapshot of documented requirement |
| --- | --- |
| AMDGPU | Minimum Windows ML `2.5.96`; Adrenalin Edition 24.12.1 or later |
| MIGraphX | AMD RDNA 3 or later GPU, AMD GPU driver 25.10.13.09 or later; deprecated in Windows ML 2.x |
| NvTensorRtRtx | GeForce RTX 30XX or later; recommended minimum driver 32.0.15.5585 with CUDA 12.5 |
| OpenVINO | Requirements and driver guidance delegated to Intel's Windows ML support page (linked from Learn); no numeric minimum on the Learn inventory page |
| QNN | Snapdragon X Elite / X Plus Hexagon NPU, driver 30.0.140.0 or later |
| VitisAI | Adrenalin Edition 25.6.3 or later with NPU driver 32.00.0203.280 or later; no maximum documented |
| WebGPU | `Microsoft.Windows.AI.MachineLearning` 2.5.96 or later; package family `Microsoft.WinML.ONNX.WebGPU.EP.2`; any DirectX 12-capable GPU with up-to-date drivers (roughly 11th-gen Intel integrated graphics or NVIDIA Turing-class and newer recommended) |

Per-EP version and release history is on the Windows ML Execution Provider Releases wiki that the Learn page links to.

## Hardware classes

`accelerate-ai-models` maps OpenVINO to Intel CPU/GPU/NPU, QNN to Qualcomm GPU/NPU, VitisAI to AMD NPU, AMD GPU (AMD) to AMD GPUs, and NvTensorRtRtx to NVIDIA GPUs; it also lists DirectML (included, legacy) for GPU and ORT CPU EP for CPU. MIGraphX is no longer named in that mapping and is marked deprecated on the supported-EPs page. An available provider does not establish that every hardware class or model works on a particular machine. [Silicon-to-EP mapping](https://learn.microsoft.com/windows/ai/new-windows-ml/accelerate-ai-models).

## WebGPU

- Stable from Windows ML 2.5.96 and included when the app calls `EnsureAndRegisterCertifiedAsync()`. Not available in Windows ML 1.8.x.
- Microsoft still recommends vendor-specific EPs for premium hardware, with DirectML as the broad-compatibility fallback. WebGPU is advised only for special-case scenarios: broad cross-hardware coverage, operators not optimized in DirectML, and standards-based or web-first workflows.
- Not recommended for performance-critical or ultra-optimized workloads.
- FP32/FP16 inferencing and INT4/INT8 quantization for LLMs. Quantized non-LLM INT8 models are not supported on the WebGPU path; they can run at higher precision or may fall back to CPU.
- Unsupported operators can partition execution across GPU and CPU, affecting performance.
- Requires Windows 11 24H2 (build 26100) or later, `Microsoft.Windows.AI.MachineLearning` 2.5.96 or later, and a modern DirectX 12-capable GPU with up-to-date drivers.
- The explicit sequence still applies when installing and registering only WebGPU: enumerate with `FindAllProviders()`, call `EnsureReadyAsync()`, `TryRegister()`, bind `WebGpuExecutionProvider` to the session, and call `UnregisterExecutionProviderLibrary("WebGpuExecutionProvider")` after sessions are disposed. Its license is the WebGPU EP for Windows App SDK License plus the ONNX Runtime License.

Sources: [WebGPU EP](https://learn.microsoft.com/windows/ai/new-windows-ml/webgpu-ep), [Supported EPs](https://learn.microsoft.com/windows/ai/new-windows-ml/supported-execution-providers).

## Provider options and model limits

See [per-provider configuration coverage](provider-configuration-coverage.md) for nine-provider tables of hardware, deployment, documented options, precision/model restrictions, unresolved details and diagnostic checks. The experimental Windows ML CG EP (2.9 experimental+) is not included in those tables.

For setup, use [model configuration](model-setup-and-configuration.md). Microsoft Learn's inventory does not enumerate every provider's operator, backend-option, shape or quantization restrictions. If a requested detail is only in a linked external vendor/ORT page, mark it not established under the Microsoft-Learn-only rule. Do not transfer one provider's options to another.

## EP preparation, updates and minimum versions

`EnsureReadyAsync()` and `EnsureAndRegisterCertifiedAsync()` download an EP only if it is not installed or the installed version is below the minimum in the Windows ML catalog; otherwise they load the installed version without checking for a newer one. Programmatic updates require Windows ML 2.9.42-experimental or later: `TryUpdateAndEnsureReadyAsync()`, `EnsureReadyAsync(minimumVersion)`, and `UpdateAndRegisterCertifiedAsync()`. See [deployment and lifecycle](deployment-and-lifecycle.md#updating-eps-and-minimum-versions). [Update EPs](https://learn.microsoft.com/windows/ai/new-windows-ml/update-execution-providers).

## Licensing and scope

Each optional vendor EP has separate terms from Windows ML. Read [third-party notices](https://learn.microsoft.com/windows/ai/new-windows-ml/third-party-notices); that listing does not determine a model's commercial-use or redistribution rights.

CUDA, classic TensorRT, DNNL and CoreML are not entries in this Windows ML catalog inventory. Do not construct Trackdub routing or compatibility claims about them from this skill. AMDGPU appears both as a 2.x catalog EP and as a bring-your-own package (`onnxruntime/onnxruntime-ep-amdgpu`, built from source). The experimental Windows ML CG EP ships inside the Windows ML package and is not a catalog entry. [Inventory](https://learn.microsoft.com/windows/ai/new-windows-ml/supported-execution-providers), [Bring your own EPs](https://learn.microsoft.com/windows/ai/new-windows-ml/bring-your-own-eps).
