# Investigation: Whisper GenAI Native CUDA Crash on Windows (`0xC0000005`)

Date: 2026-12-24  
Status: **Incompatible — Do NOT mark `whisper-*-genai` compatible on Windows native CUDA.**  
Host: `AMD Ryzen 7 5700X3D` / `NVIDIA GeForce RTX 5070` (12,227 MiB VRAM, driver `621.47`), Windows 11 `10.0.26300`  
Packages: `Microsoft.ML.OnnxRuntimeGenAI.Cuda 0.20.0`, `Microsoft.ML.OnnxRuntime.Gpu.Windows 1.32.0`, CUDA `13.5` / cuDNN `13.4` (`cudnn64_9.dll`)

---

> **Guarded:** the runtime planner and the GenAI smoke test now refuse `whisper-genai` on Windows native CUDA, including explicit pins, so the command below returns a blocked plan. To retest a newer GenAI package, remove the pairing from `Milestone5PlanningPolicy.IsHostFatalPairing` in a local build.

## Summary

Both `whisper-tiny-genai` and `whisper-medium-genai` terminate immediately with a native host-side access violation (`EXIT=-1073741819` / `0xC0000005`) when executed on Windows native CUDA via `win-x64-cuda`. The crash occurs right after ONNX Runtime emits `VerifyEachNodeIsAssignedToAnEp` during session creation / first generation inside `onnxruntime-genai-cuda.dll 0.20.0`.

By contrast, `whisper-tiny` and `whisper-medium` **ONNX** (`whisper-onnx` family) run cleanly on the exact same `win-x64-cuda` binary, driver, CUDA 13 runtime, and cuDNN 9 DLLs (`cuda -> cuda`, verified `Pass` across all 3 fixtures).

---

## Reproduction

```powershell
$nv = Join-Path $env:LOCALAPPDATA "trackdub\nvidia-runtime"
$env:PATH = "$nv\cuda\bin;$nv\cudnn\bin\13.4\x64;$env:PATH"
$env:TRACKDUB_SESSION_VRAM_BUDGET_MB = "9216"

.\dist\benchmark-kit\win-x64-cuda\Trackdub.Benchmarks.DevHost.exe asr-bench .\dist\benchmark-kit\win-x64-cuda\fixtures\source.wav `
  --output repro.json `
  --model whisper-tiny-genai `
  --provider cuda `
  --allow-native-cuda-windows `
  --profile smoke `
  --model-cache-directory D:\Trackdub\model-cache
```

Observed output (both before and after aligning `onnxruntime-genai.dll` + `onnxruntime-genai-cuda.dll` to come from `Microsoft.ML.OnnxRuntimeGenAI.Cuda 0.20.0`):

```text
2026-12-24 18:41:57.5086547 [W:onnxruntime:onnxruntime-genai, session_state.cc:1618 onnxruntime::VerifyEachNodeIsAssignedToAnEp] Some nodes were not assigned to the preferred execution providers which may or may not have an negative impact on performance. e.g. ORT explicitly assigns shape related ops to CPU to improve perf.
2026-12-24 18:41:57.5093986 [W:onnxruntime:onnxruntime-genai, session_state.cc:1620 onnxruntime::VerifyEachNodeIsAssignedToAnEp] Rerunning with verbose output on a non-minimal build will show node assignments.
Fatal error.
GENAI_CUDA_REPRO_EXIT=-1073741819
```

---

## Evidence Collected

| Check | Result | Implication |
| --- | --- | --- |
| `whisper-tiny` & `whisper-medium` **ONNX** on identical `win-x64-cuda` binary | **Pass** (`cuda -> cuda`) | CUDA 13 + cuDNN 9 + driver `621.47` + ORT `1.32.0` work correctly. |
| Packaging alignment: copied both `onnxruntime-genai.dll` and `onnxruntime-genai-cuda.dll` from `Microsoft.ML.OnnxRuntimeGenAI.Cuda 0.20.0` | **Still crashes** (`-1073741819`) | Rules out mixed CPU/CUDA GenAI DLL packaging. |
| `dumpbin /dependents onnxruntime-genai-cuda.dll` | Links CRT + `KERNEL32.dll` only (loads CUDA via ORT runtime / provider bridge) | No missing `cudart` / `cublas` import at DLL load time. |
| NVIDIA Compute Sanitizer `memcheck` (`2026.4.0.0`, `--target-processes all --track-stream-ordered-races all`) | `ERROR SUMMARY: 0 errors`, exit `-1073741819` | **Zero GPU device memory errors.** Confirms crash is a **host-side** `0xC0000005` access violation, not a CUDA kernel OOB/misaligned write. |
| Same `whisper-tiny-genai` & `whisper-medium-genai` models on CPU | **Pass** | Rules out corrupt model weights or `genai_config.json`. |
| Earlier Trackdub observations (`windows-ml` skill O-2 / O-4) | GenAI Whisper also crashed on DirectML and TRT-RTX | `whisper-genai` currently remains **CPU-only on Windows** until upstream `onnxruntime-genai` Windows GPU support is stabilized. |

---

## Next Steps (Separate Follow-Up)

1. Test the new `linux-x64-cuda` benchmark kit (`trackdub-bench-cuda`) on an **NVIDIA L4** Linux host to isolate whether the crash is Windows-specific or affects `onnxruntime-genai-cuda 0.20.0` on Linux too.
2. Re-test with the next upstream `Microsoft.ML.OnnxRuntimeGenAI.Cuda` release (> `0.20.0`) or build a minimal C++/C# repro isolating `new Model(config)` vs `MultiModalProcessor.ProcessAudios` vs `Generator.SetInputs`.
3. Capture a Windows minidump (`DOTNET_DbgEnableMiniDump=1`) to pinpoint the exact instruction/frame inside `onnxruntime-genai-cuda.dll`.
