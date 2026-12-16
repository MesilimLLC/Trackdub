# ResNet runtime validation

Runtime observations from running this sample are recorded in the shared Tier 3 evidence store: see [observations.md](../../trackdub/observations.md). That file defines the required fields (observer, reproduction count, cause confidence, status, acted on in) and the re-test obligations for each entry.

## Summary

- **O-8 to O-16 (2026-10-10 to 2026-10-15, Windows ML 2.4.89):** dynamic-batch shape-guard fix (confirmed), CPU baseline, DirectML inference, DirectML `--cache` original-model selection, TensorRT RTX catalog state and acquisition, uncached TensorRT RTX inference, canonical EP-name cache lookup fix (confirmed), TensorRT RTX cache reuse, and the PR #484 Release build with eight shape-guard cases.
- **O-19 (2026-12-16, Windows ML 2.6.93 / ORT 1.30.1):** Release build with zero warnings and errors on .NET SDK 11.0.101; no-argument usage returned exit code 2; CPU and explicitly selected DirectML inference exited 0 with the same top-five indices and scores within 0.0001 percentage point on `resnet50-v2-7.onnx` with a synthetic PNG.
- **O-20 (2026-12-16, Windows ML 2.6.93 / ORT 1.30.1):** Release rebuild with zero warnings and errors. DirectML `--cache` selected the original model (exit 0). Uncached TensorRT RTX inference exited 0 with the installed 2.50.53.0 EP packages; the catalog reported `NotReady` and preparation succeeded. A fresh TensorRT RTX `--cache` compile reported `EP_SUPPORTED_OPTIMAL` and published the cache index (exit 0); a new process reused the validated compiled model with the same printed scores (exit 0).
- **O-21 (2026-12-16, Windows ML 2.6.93 / ORT 1.30.1):** WebGPU inference (`WebGpuExecutionProvider`, GPU device 0, no `--download` or `--cache`) exited 0. The catalog reported `NotReady` for the installed `Microsoft.WinML.ONNX.WebGPU.EP.2` 0.6.0.0 package; preparation, registration, the session run and the post-session unregister call completed. Top-five indices matched O-20, and scores were within 0.0001 percentage point of the O-20 DirectML run.

## Exact commands for O-20 and O-21

The runs used the model and a synthetic 320×240 PNG in a run directory outside the repository (`D:\Temp\winml-run`). From the sample directory, the build was:

```powershell
dotnet restore ResNetWalkthrough.csproj --locked-mode
dotnet build ResNetWalkthrough.csproj -c Release -m:1 --no-restore
```

From the run directory, the commands were:

```powershell
$exe = '<sample>\bin\Release\net8.0-windows10.0.18362.0\win-x64\ResNetWalkthrough.exe'
& $exe resnet50-v2-7.onnx photo.png DmlExecutionProvider GPU 0 --cache
& $exe resnet50-v2-7.onnx photo.png NvTensorRtRtxExecutionProvider GPU 0
& $exe resnet50-v2-7.onnx photo.png NvTensorRtRtxExecutionProvider GPU 0 --cache
& $exe resnet50-v2-7.onnx photo.png NvTensorRtRtxExecutionProvider GPU 0 --cache
& $exe resnet50-v2-7.onnx photo.png WebGpuExecutionProvider GPU 0
```

The two `--cache` TensorRT RTX commands ran in separate processes: the first compiled and published the cache, and the second reused it. The WebGPU command ran without `--download` or `--cache`. O-19 ran the same build and model with CPU and DirectML commands and a different generated image.

## Scope and gaps

No semantic labels were evaluated. The 2026-12-16 runs used `resnet50-v2-7.onnx` (SHA-256 `79102261eb6e5fd7af5d27f41316293e388c5cb691e5d25bfb035c4f64fefe31`, 102 MB) and generated PNGs: O-19 used a different synthetic image, so its scores are not comparable with O-20/O-21. O-20 and O-21 used the same image (SHA-256 `ff8ec99fa8e154d95a0111e6a7963d48afd8fd9cef1a60443d93dfd07d3a1479`); O-9 and O-10 used the 2026-10-10 image. ETW/operator placement, GPU utilization and latency benchmarks were not captured. OpenVINO, QNN, VitisAI, MIGraphX and AMDGPU were not run. WebGPU was run without `--download` or `--cache`: a `NotPresent` acquisition and a WebGPU compilation cache were not exercised (O-21). TensorRT RTX acquisition while `NotPresent` (O-12) and a Store download were not exercised in O-20: the EP was already installed and the catalog reported `NotReady`. TensorRT RTX inference, compilation and cache reuse, and DirectML `--cache` original-model selection, are verified on both 2.4.89 (O-11, O-13 to O-15) and 2.6.93 (O-20). WebGPU inference is verified on 2.6.93 only (O-21). These observations do not qualify any Trackdub pipeline stage. The original model and raw console logs are not stored in the repository. For stronger placement evidence, use the [Windows ML logging procedure](https://learn.microsoft.com/windows/ai/new-windows-ml/logs).
