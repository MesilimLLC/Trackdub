# Executable C# model walkthrough

Microsoft Learn is the sole source for the platform and model guidance below. Checked 2026-12-16. The console interface, validation guards and cache layout are sample implementation choices, not Microsoft requirements or Trackdub policy.

## Prerequisites and packages

Use Windows x64 and the .NET 8 SDK or later, with a .NET 8 runtime to execute this sample. The project targets `net8.0-windows10.0.18362.0` and `win-x64`. CPU and included DirectML have broader OS support than catalog EPs; acquiring catalog EPs requires Windows 11 24H2/build 26100 or later. For ARM64, change both `RuntimeIdentifier` and `PlatformTarget` to ARM64 and validate on that hardware. [Windows ML prerequisites](https://learn.microsoft.com/windows/ai/new-windows-ml/get-started), [deployment](https://learn.microsoft.com/windows/ai/new-windows-ml/distributing-your-app).

The standalone project references:

| Package | Sample version | Purpose |
| --- | --- | --- |
| `Microsoft.Windows.AI.MachineLearning` | `2.6.93` | Self-contained Windows ML and its included ONNX Runtime APIs (ORT 1.30.1) |
| `System.Drawing.Common` | `8.0.31` | Windows image decoding, cropping and resizing |

These versions are the compiled sample snapshot, not Trackdub pins or a promise about future package support. Recheck the [Windows ML/ORT mapping](https://learn.microsoft.com/windows/ai/new-windows-ml/onnx-versions). The project deliberately isolates its restore/build settings from the enclosing repository. It does not add a stock native ORT package or any production project dependency. [Windows ML package setup](https://learn.microsoft.com/windows/ai/new-windows-ml/distributing-your-app), [System.Drawing API](https://learn.microsoft.com/dotnet/api/system.drawing.graphics.drawimage).

## Acquire the exact model and an image

1. Open Microsoft's [ONNX WinUI walkthrough, Add the model](https://learn.microsoft.com/windows/ai/models/get-started-onnx-winui#add-the-model-to-your-project).
2. Follow its model artifact link and download the raw `resnet50-v2-7.onnx` file. The model file is an input artifact; no technical guidance is taken from that external site. Do not save the HTML viewer or a Git LFS pointer as `.onnx`.
3. Place it outside the source tree, for example `C:\WinMlSample\resnet50-v2-7.onnx`. Supply a local JPEG or PNG, for example `C:\WinMlSample\photo.jpg`.

The sample does not bundle, auto-download or assert redistribution rights for a model. It is specifically for this single-file ResNet export, not arbitrary ONNX or GenAI exports. A different export may need different tensor types, shapes, preprocessing and postprocessing. [Model sourcing](https://learn.microsoft.com/windows/ai/new-windows-ml/models), [model distribution](https://learn.microsoft.com/windows/ai/new-windows-ml/model-distribution).

## Build and run the CPU baseline

From this directory:

```powershell
dotnet build .\ResNetWalkthrough.csproj -c Release -m:1
dotnet run --project .\ResNetWalkthrough.csproj -c Release --no-build -- C:\WinMlSample\resnet50-v2-7.onnx C:\WinMlSample\photo.jpg
```

No catalog acquisition occurs in this default CPU path. The program:

1. Enumerates runtime devices and explicitly appends the requested CPU device.
2. Creates the session and prints input/output names, element types and dimensions.
3. Requires exactly one float32 input `[batch,3,224,224]` and one float32 output `[batch,1000]`. The batch dimension may be fixed to `1` or dynamic (`-1`), as in the linked model; the sample always binds one image. Other dynamic dimensions, unexpected shapes, FP16 or quantized input exports require a different adapter.
4. Decodes RGB pixels, center-crops/resizes to 224×224, and creates an NCHW `DenseTensor<float>`. Each channel uses `(value / 255 - mean) / standardDeviation`, with means `[0.485,0.456,0.406]` and deviations `[0.229,0.224,0.225]` from Learn. Drawing-based resampling is this sample's adaptation; it is not asserted to be bit-identical to Learn's ImageSharp implementation.
5. Binds the actual metadata input name with `OrtValue`, runs once, and disposes inputs, outputs, session and options.
6. Requires 1000 finite logits, applies numerically stable softmax, and prints the five highest class indices and scores. Scores are model outputs, not calibrated accuracy evidence. Semantic labels are intentionally omitted; Learn delegates the full ordered label map to an external sample. Do not invent or alphabetize it.

Sources: [Learn preprocessing, tensor binding and inference](https://learn.microsoft.com/windows/ai/models/get-started-onnx-winui#load-and-analyze-an-image), [metadata and stable softmax patterns](https://learn.microsoft.com/windows/ai/new-windows-ml/tutorial), [Bitmap.GetPixel](https://learn.microsoft.com/dotnet/api/system.drawing.bitmap.getpixel), [Graphics.DrawImage](https://learn.microsoft.com/dotnet/api/system.drawing.graphics.drawimage).

## Select and prepare an accelerator explicitly

Arguments after the image are `EpName`, hardware type (`CPU`, `GPU`, `NPU`), and device index within that EP/type group. The sample logs matching devices and selects exactly one; an unavailable selection fails rather than silently substituting another provider.

```powershell
# Included DirectML; no catalog download.
dotnet run --project .\ResNetWalkthrough.csproj -c Release --no-build -- C:\WinMlSample\resnet50-v2-7.onnx C:\WinMlSample\photo.jpg DmlExecutionProvider GPU 0

# Catalog example: permit download explicitly, then validate compiled artifacts.
dotnet run --project .\ResNetWalkthrough.csproj -c Release --no-build -- C:\WinMlSample\resnet50-v2-7.onnx C:\WinMlSample\photo.jpg OpenVINOExecutionProvider NPU 0 --download --cache
```

Choose other names and hardware classes from [provider configuration coverage](../../canon/provider-configuration-coverage.md). This is not a claim that this particular export works on every EP. The sample passes an empty provider-options dictionary; it does not turn the documentation's `provider_specific_option` placeholder into a real setting. [Explicit selection](https://learn.microsoft.com/windows/ai/new-windows-ml/select-execution-providers).

For catalog EPs, the sample finds only the requested provider. `NotPresent` without `--download` stops. Otherwise, the ordinary sample path awaits `EnsureReadyAsync()`, checks `Status`, distinguishes `InProgress` from failure, logs HRESULT/diagnostic text, and calls `TryRegister()` only after successful preparation. The validation matrix adds `--no-catalog-acquisition` whenever `-Download` is absent; in that mode, only an EP already in the `Ready` state is registered, and other states exit as not ready without calling `EnsureReadyAsync()` (so no acquisition or below-minimum replacement can begin). Pass matrix `-Download` to allow catalog acquisition. Windows ML 2.5.96+ acquires catalog EPs through the Microsoft Store; 2.4.89 and earlier used Windows Update. [Install states](https://learn.microsoft.com/windows/ai/new-windows-ml/initialize-execution-providers), [registration](https://learn.microsoft.com/windows/ai/new-windows-ml/register-execution-providers), [acquisition channel](https://learn.microsoft.com/windows/ai/new-windows-ml/execution-provider-errors).

WebGPU is stable from Windows ML 2.5.96, is included in `EnsureAndRegisterCertifiedAsync()`, and is not available in Windows ML 1.8.x; the sample pin is 2.6.93. The sample still uses the documented explicit sequence: it prepares and registers WebGPU, then unregisters it after session disposal. Microsoft recommends WebGPU only for special-case scenarios; unsupported operators can still run on CPU, and it is not recommended for performance-critical workloads. [WebGPU lifecycle and restrictions](https://learn.microsoft.com/windows/ai/new-windows-ml/webgpu-ep).

## Check node placement and latency

`--profile <directory>` enables the ORT event trace (`SessionOptions.EnableProfiling`), runs two warmups, then `--runs <count>` measured `session.Run` calls (default 5). It prints min/median/mean/max latency and parses `cat = Node` trace events. The placement check passes only when at least one Node event exists and every profiled Node event names the selected EP in `args.provider`; otherwise the sample exits 4. The report `<SelectedEp>-validation.json` records per-node providers and counts, per-provider node time, latency samples, model/image SHA-256 and the ORT profile path. This is event-trace evidence for the selected EP; it is not a Trackdub qualification or an accuracy measurement.

```powershell
# WebGPU and TensorRT RTX examples; --runs 10 gives more latency samples.
dotnet run --project .\ResNetWalkthrough.csproj -c Release --no-build -- C:\WinMlSample\resnet50-v2-7.onnx C:\WinMlSample\photo.jpg WebGpuExecutionProvider GPU 0 --profile C:\WinMlSample\validation\webgpu --runs 10
dotnet run --project .\ResNetWalkthrough.csproj -c Release --no-build -- C:\WinMlSample\resnet50-v2-7.onnx C:\WinMlSample\photo.jpg NvTensorRtRtxExecutionProvider GPU 0 --profile C:\WinMlSample\validation\trt --runs 10
```

For an independent Windows ML ETW check, run `Invoke-ResNetProviderValidation.ps1` from an elevated PowerShell window with Microsoft's `WinML.wprp` profile from the [Windows ML logs guide](https://learn.microsoft.com/windows/ai/new-windows-ml/logs). The wrapper starts WPR, runs the sample with `--profile`, stops the trace, decodes it with built-in `tracerpt.exe`, and reads the `EpDeviceUsage` ETW events (the same `executionProviderType`, `hardwareDeviceType` and `assignedNodeCount` fields behind the rundown log's `EP Device Usage` and `CPU Fallback` sections). It passes only when the requested GPU provider has assigned nodes, every session's CPU fallback is `NONE`, any `All nodes placed on [provider]` ORT log agrees when present, and the sample report passes. It writes the ETL, decoded XML, sample logs/reports and `etw-result.json` per provider; it requires administrator privileges for WPR and exits nonzero on failure. Keep capture sessions short.

```powershell
# Elevated PowerShell. Download WinML.wprp from microsoft/WindowsML Tools/capture-logs.
.\Invoke-ResNetProviderValidation.ps1 -ModelPath C:\WinMlSample\resnet50-v2-7.onnx -ImagePath C:\WinMlSample\photo.jpg -WprProfilePath C:\WinMlSample\tools\WinML.wprp -OutputDirectory C:\WinMlSample\validation -Runs 10
```

The wrapper parses the ETW XML directly rather than running `Get-WinMLRundown.ps1`/`wpaexporter.exe`; use Microsoft's rundown procedure when you need the full `WinmlRundown.log` report. GPU utilization is not collected by either path. [Windows ML logs](https://learn.microsoft.com/windows/ai/new-windows-ml/logs).

For a focused failure-path check, run `Test-ResNetValidationFailurePaths.ps1` from an elevated PowerShell window after building the Release sample. Its real-sample check requires an installed, ready WebGPU EP and a matching GPU; it writes a synthetic test-only ONNX model with ResNet-compatible metadata (float32 input `[1,3,224,224]`, float32 output `[1,1000]`) whose `NonMaxSuppression` and `Cast` nodes stay on CPU, and expects exit 4 for mixed WebGPU/CPU placement. It then runs `Invoke-ResNetProviderValidation.ps1` with temporary stub `wpr.exe`, `tracerpt.exe` and sample executables to confirm a passing control exits 0, a `PARTIAL` CPU fallback exits 1, missing latency samples exit 1, a missing, unreadable (empty or malformed) or multiple sample report exits 1 with one root-cause failure, a wrong report field (image SHA-256) exits 1, and a nonzero `wpr -stop` exit fails even when the ETW and sample report pass. It needs `csc.exe` from .NET Framework 4.x and does not start a real ETW trace or download a model. See O-23, O-26 and O-27 in [observations](../../trackdub/observations.md).

## Run the repeatable validation matrix

`Invoke-ResNetValidationMatrix.ps1` verifies both input hashes before it starts and exits 2 on a mismatch. It defaults `-ExpectedModelSha256` to `79102261eb6e5fd7af5d27f41316293e388c5cb691e5d25bfb035c4f64fefe31` (the linked `resnet50-v2-7.onnx`) and `-ExpectedImageSha256` to `e10c13f4f388d6b5f1a1c6a30f06f84e29069686f0c02115c4f33c690a5395c2`, the SHA-256 of the 32×32 white PNG made by the recipe below. Supply the pinned image hash with `-ExpectedImageSha256` for another image; the O-20/O-21 image hash is `ff8ec99fa8e154d95a0111e6a7963d48afd8fd9cef1a60443d93dfd07d3a1479` and the O-22 image hash is `2998cffb5fd5fbfda547951774b6378eaf1e10fa8d37340b1745342514cc3cbc`.

```powershell
# Create the default 32x32 white PNG in Windows PowerShell (SHA-256 e10c13f4f388d6b5f1a1c6a30f06f84e29069686f0c02115c4f33c690a5395c2).
Add-Type -AssemblyName System.Drawing
$bitmap = New-Object System.Drawing.Bitmap 32, 32
$graphics = [System.Drawing.Graphics]::FromImage($bitmap)
$graphics.Clear([System.Drawing.Color]::White)
$graphics.Dispose()
$bitmap.Save('C:\WinMlSample\photo.png', [System.Drawing.Imaging.ImageFormat]::Png)
$bitmap.Dispose()
```

Each matrix entry is `EpName:DeviceType:DeviceIndex`. The default matrix has 12 rows: CPU; DirectML; AMDGPU; OpenVINO CPU/GPU/NPU; QNN GPU/NPU; VitisAI NPU; MIGraphX; TensorRT RTX; and WebGPU. Override it with `-EpMatrix` (a PowerShell array or one comma-separated string). Every row runs with `--profile --runs <count>` in its own subfolder under one new or empty `-OutputDirectory`, saving a PowerShell-literal replayable command, combined `run.log`, `exit-code.txt`, and any sample profile/report. The folder also gets `matrix-summary.json` and `matrix-summary.txt`, including Windows ML/ORT/DirectML file versions, installed WinML EP packages before and after the matrix (`Microsoft.WinML.*` or `MicrosoftCorporationII.WinML.*`), and GPU/driver details so future runs can be tied to a runtime baseline. GPU memory capacity is omitted because the WMI field is only 32-bit. Use `-SamplePath` to run another build output; the default is the Release `win-x64` executable under this directory. `-Download` and `-Cache` pass through when set. Without `-Download`, non-Ready catalog EPs are reported unavailable without calling the readiness API; pass `-Download` to allow catalog acquisition/replacement. No administrator rights are needed. `-Runs` must be an integer from 1 to 100; invalid values exit 2 during preflight. Exit code 0 means hashes matched and no row is Failed; 1 means at least one row is Failed; 2 means preflight failed (for example, a hash mismatch or a non-empty output folder). A row exiting 0 is Passed only when its validation report matches schema version 1, requested and selected provider, device type and index, both verified hashes, boolean `placement.passed=true` with all node executions on the requested provider, 2 warmup runs, the requested measured run count, and a finite latency summary with that many finite latency samples; otherwise it is Failed. An exit-0 row with no validation report or more than one validation report is also Failed. A row exiting 3 with a not-offered or not-ready diagnostic is recorded as Unavailable with its exit code and does not fail the run. A failed nonzero row records its exit code in `error`; a report-verification failure records `validationReportError`. An unexpected row script error is recorded as a Failed row with its error in `matrix-summary.json`, and later rows still run. Unavailable providers are recorded as rows, not skipped silently.

```powershell
# From the sample directory after the Release build.
# Uses the default model hash and the white-PNG image hash; pass -ExpectedImageSha256 for another image.
.\Invoke-ResNetValidationMatrix.ps1 `
    -ModelPath C:\WinMlSample\resnet50-v2-7.onnx `
    -ImagePath C:\WinMlSample\photo.png `
    -OutputDirectory C:\WinMlSample\validation\matrix-01 `
    -Runs 5
```

`Invoke-ResNetProviderValidation.ps1` and `Invoke-ResNetValidationMatrix.ps1` both dot-source `ResNetValidationReportChecks.ps1` for report discovery, SHA-256 hashing and the same strict validation-report checks, so the two validators cannot drift. `Invoke-ResNetProviderValidation.ps1` also requires one readable validation report, requires the full strict report identity and placement checks in addition to its ETW placement check, and reports a missing, multiple or unreadable report as one root-cause failure instead of separate placement and latency failures.

For a repeatable, non-elevated check of the matrix script, run `Test-ResNetValidationMatrix.ps1` from the sample directory. It compiles a temporary C# stub sample with `csc.exe` from .NET Framework 4.x and uses temporary model and image files outside the repository. It covers valid and malformed/array-shaped reports, exit-3 classification and nonzero-exit diagnostics, replayable command quoting, relative paths, row launch errors, locked-input preflight failures and non-finite-number checks, then removes its temporary files. It needs no administrator rights, built sample or real model (O-25 in [observations](../../trackdub/observations.md)).

## Validate compiled artifacts

`--cache` applies to GPU/NPU runs. The sample chooses an **optimal-only** cache policy: `EP_SUPPORTED_PREFER_RECOMPILATION` is supported, but this policy recompiles it. `EP_UNSUPPORTED`, `EP_NOT_APPLICABLE` or missing metadata do not authorize reuse. A compatibility-evaluation error selects the original model for the current run and does not publish a new artifact. [Compatibility meanings and error policy](https://learn.microsoft.com/windows/ai/new-windows-ml/model-compilation).

The cache lives in `%LOCALAPPDATA%\WindowsMlSkill\ResNetWalkthrough`. Its identity includes the source SHA-256, EP name, device index, empty-options configuration and sample revision. Every reuse also checks opaque EP compatibility metadata against the currently selected device, so an unchanged source hash does not bypass hardware/driver/runtime compatibility validation. A fresh compile uses its own generation directory; publication happens only after successful validation. The whole directory remains in place so external engine sidecars are not lost.

This is a small demonstration cache. It has no eviction, concurrent-process coordination, external-source-data hashing or integrity manifest for engine sidecars. Do not copy its index alone, move it between machines, edit generation files, or present it as Trackdub's production cache. Retain the original model. These are sample scope limits, not additional Microsoft platform requirements. [Source identity, compilation and artifact validation](https://learn.microsoft.com/windows/ai/new-windows-ml/model-compilation).

## Validation evidence

On 2026-12-16, the Release build with Windows ML 2.6.93 (ORT 1.30.1) passed on .NET SDK 11.0.101 with zero warnings and errors. The no-argument usage path also ran; its exit code is intentionally 2. In the same session, CPU and explicitly selected DirectML inference against the linked `resnet50-v2-7.onnx` completed with exit 0, returned the same top-five indices and matched within 0.0001 percentage point (O-19 in [observations](../../trackdub/observations.md)). Earlier runtime validation on 2026-10-10 to 2026-10-15 with Windows ML 2.4.89 fixed dynamic-batch metadata handling and canonical EP-name lookup and completed CPU, explicitly selected DirectML and TensorRT RTX inference; the DirectML cache path safely selected the original model, and TensorRT RTX compilation reported `EP_SUPPORTED_OPTIMAL` with later process reuse (O-8 to O-16). Later on 2026-12-16 on 2.6.93, with a new synthetic image and a clean cache, DirectML `--cache` selected the original model, and TensorRT RTX inference, compilation (`EP_SUPPORTED_OPTIMAL`) and separate-process cache reuse all exited 0 (O-20). A later WebGPU run (`WebGpuExecutionProvider`) on 2.6.93 also exited 0 with scores matching the O-20 DirectML run within 0.0001 percentage point (O-21). On 2026-12-16, the sample `--profile` event trace passed for WebGPU and TensorRT RTX, and the recorded median `session.Run` latencies over 10 measured runs (2 warmups excluded) were 17.07 ms and 1.42 ms (O-22). O-22 contemporaneous notes also report passing ETW assigned-node and CPU-fallback checks, but the raw ETL/XML/result artifacts are not committed and cannot be independently audited here. The historical wrapper passed the ETL path positionally; [Microsoft documents `-l` as optional](https://learn.microsoft.com/en-us/windows-server/administration/windows-commands/tracerpt), so that omission alone does not establish conversion failure. The wrapper now supplies `-l` explicitly and the stub asserts it; an elevated rerun can independently reproduce the ETW results. A focused failure-path check passed: a synthetic ONNX model with ResNet-compatible metadata and CPU-only `NonMaxSuppression`/`Cast` made WebGPU exit 4 with 6 of 39 Node events on CPU (O-23). The historical ETW wrapper tests used a stub that checked only `-o`; they exercise downstream result handling, not real WPR/ETW capture, and did not assert the wrapper's current explicit `-l` argument. An elevated rerun with the stricter stub has not been completed. On 2026-12-16, the matrix script was checked with `--runs 1`: a hash mismatch (explicit O-22 image hash) exited 2 before creating a folder, invalid `-Runs` values (0, 101, abc) exited 2 before file checks, and reusing a non-empty output folder exited 2. The default 12-row matrix with the default white-PNG image hash saved all row logs and exit codes, passed strict validation-report checks for the 4 passing rows (CPU, DirectML, WebGPU, TensorRT RTX) and classified the 8 exit-3 rows as Unavailable, so it exited 0; the four-provider subset and single CPU row exited 0, stub-backed checks rejected bad reports and classified exit-3 rows correctly, and a row whose executable could not start was recorded as Failed while the summary was still written (O-24). Historical elevated runs of `Test-ResNetValidationFailurePaths.ps1` passed their stub-backed downstream cases; an updated elevated run remains pending to assert the wrapper's explicit `-l` invocation. The cases covered control, `PARTIAL` fallback, missing latency samples, missing report, empty report, malformed report, missing report with `PARTIAL` fallback, multiple reports and a wrong report field (image SHA-256), plus the mixed CPU fallback sample run; missing, empty, malformed and multiple reports each recorded one root-cause report failure, and an independent ETW failure was still recorded alongside a missing report (O-26, O-27). On 2026-12-16, the non-elevated `Test-ResNetValidationMatrix.ps1` passed all checks: one valid report row (CPU device index 1), a 26-row stub run (1 Passed, 1 Unavailable, 24 Failed with expected report errors), a one-row all-Unavailable run (exit 0), a two-row launch-error run, and all preflight checks (O-25). The review-repair rerun (O-28) later passed the expanded 40-row matrix, PowerShell-literal command quoting, relative paths, locked-input preflight checks and NaN/Infinity helper cases; elevated ETW verification remains pending. See [runtime validation](runtime-validation.md) for exact scope, results and remaining gaps, and the [Windows ML logs guide](https://learn.microsoft.com/windows/ai/new-windows-ml/logs) for rundown interpretation.
