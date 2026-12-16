# ResNet runtime validation

Runtime observations from running this sample are recorded in the shared Tier 3 evidence store: see [observations.md](../../trackdub/observations.md). That file defines the required fields (observer, reproduction count, cause confidence, status, acted on in) and the re-test obligations for each entry.

## Summary

- **O-8 to O-16 (2026-10-10 to 2026-10-15, Windows ML 2.4.89):** dynamic-batch shape-guard fix (confirmed), CPU baseline, DirectML inference, DirectML `--cache` original-model selection, TensorRT RTX catalog state and acquisition, uncached TensorRT RTX inference, canonical EP-name cache lookup fix (confirmed), TensorRT RTX cache reuse, and the PR #484 Release build with eight shape-guard cases.
- **O-19 (2026-12-16, Windows ML 2.6.93 / ORT 1.30.1):** Release build with zero warnings and errors on .NET SDK 11.0.101; no-argument usage returned exit code 2; CPU and explicitly selected DirectML inference exited 0 with the same top-five indices and scores within 0.0001 percentage point on `resnet50-v2-7.onnx` with a synthetic PNG.
- **O-20 (2026-12-16, Windows ML 2.6.93 / ORT 1.30.1):** Release rebuild with zero warnings and errors. DirectML `--cache` selected the original model (exit 0). Uncached TensorRT RTX inference exited 0 with the installed 2.50.53.0 EP packages; the catalog reported `NotReady` and preparation succeeded. A fresh TensorRT RTX `--cache` compile reported `EP_SUPPORTED_OPTIMAL` and published the cache index (exit 0); a new process reused the validated compiled model with the same printed scores (exit 0).
- **O-21 (2026-12-16, Windows ML 2.6.93 / ORT 1.30.1):** WebGPU inference (`WebGpuExecutionProvider`, GPU device 0, no `--download` or `--cache`) exited 0. The catalog reported `NotReady` for the installed `Microsoft.WinML.ONNX.WebGPU.EP.2` 0.6.0.0 package; preparation, registration, the session run and the post-session unregister call completed. Top-five indices matched O-20, and scores were within 0.0001 percentage point of the O-20 DirectML run.
- **O-22 (2026-12-16, Windows ML 2.6.93 / ORT 1.30.1):** Release sample built with zero warnings and errors. The sample's ORT event-trace placement checks passed for explicit GPU 0 runs with 10 measured runs (2 warmups excluded): WebGPU had 110 unique nodes (1,320 profiled Node events) on `WebGpuExecutionProvider`, and TensorRT RTX had 1 unique fused node (12 profiled Node events) on `NvTensorRTRTXExecutionProvider`. Median `session.Run` latency was 17.07 ms for WebGPU (min 13.26, mean 16.74, max 19.21 ms) and 1.42 ms for TensorRT RTX (min 1.32, mean 1.44, max 1.62 ms). The contemporaneous notes record passing ETW assigned-node and CPU-fallback checks, but their raw ETL/XML/result artifacts are not committed, so those ETW results cannot be independently audited here. The missing `-l` flag alone does not invalidate the historical invocation: [Microsoft documents it as optional](https://learn.microsoft.com/en-us/windows-server/administration/windows-commands/tracerpt). The wrapper now supplies `-l` explicitly; an elevated rerun can independently reproduce the ETW evidence.
- **O-23 (2026-12-16, Windows ML 2.6.93 / ORT 1.30.1):** focused failure-path check (`Test-ResNetValidationFailurePaths.ps1`) passed elevated. A synthetic ONNX test model with ResNet-compatible metadata and CPU-only `NonMaxSuppression`/`Cast` caused the real WebGPU sample run to exit 4: 11 unique WebGPU nodes (33 Node events) and 2 unique CPU nodes (6 events), with 6 of 39 events outside `WebGpuExecutionProvider`. Stub-backed ETW wrapper checks exited 0 for the passing control, 1 for a `PARTIAL - 2 of 12 nodes ran on CPU` fallback (sample exit 0, report valid, ETW failed), and 1 when the sample report omitted `samples` despite ETW passing.
- **O-24 (2026-12-16, Windows ML 2.6.93 / ORT 1.30.1):** repeatable matrix script (`Invoke-ResNetValidationMatrix.ps1`) verified model SHA-256 `79102261eb6e5fd7af5d27f41316293e388c5cb691e5d25bfb035c4f64fefe31` and image SHA-256 `e10c13f4f388d6b5f1a1c6a30f06f84e29069686f0c02115c4f33c690a5395c2` (the default 32×32 white PNG recipe), rejected a mismatched image hash (explicit O-22 hash) with exit 2 before creating a folder, rejected invalid `-Runs` values (0, 101, abc) with exit 2, and saved logs, exit-code files, reports and summaries in one folder. The default 12-row matrix with `--profile --runs 1` exited 0: CPU (76 unique nodes, median 39.20 ms), DirectML (91, 8.03 ms), WebGPU (110, 9.57 ms) and TensorRT RTX (1, 1.38 ms) exited 0 and passed strict report checks (schema version 1, requested and selected provider, device type/index, verified model/image hashes, boolean `placement.passed=true` with all node executions on the requested provider, `warmupRuns=2`, `measuredRuns=1`, finite latency summary and one finite sample); eight rows (AMDGPU, OpenVINO CPU/GPU/NPU, QNN GPU/NPU, VitisAI, MIGraphX) exited 3 (`not offered on this device/package combination`) and were classified Unavailable (`passedCount=4`, `unavailableCount=8`, `failedCount=0`). The summary recorded Windows ML 2.6.93, ORT 1.30.1 and DirectML file versions, three installed WinML EP packages, and the NVIDIA GeForce RTX 5070 driver 32.0.16.2147. A four-provider subset exited 0; a single CPU row with default output folder creation kept `rows` as a JSON array and exited 0; reusing a non-empty output folder exited 2; temporary stub-backed checks covered missing, multiple and malformed reports, every checked field mismatch, exit-3 classification and exit-4 failure; a non-executable `-SamplePath` file made the row Failed (exit 1) with `error` recorded in `matrix-summary.json` and all row files and summaries still written.
- **O-25 (2026-12-16, Windows PowerShell 5.1):** repeatable non-elevated matrix test (`Test-ResNetValidationMatrix.ps1`) passed. A temporary C# stub sample and dummy hashed model/image files produced one `Passed` verified row for a valid report on CPU device index 1 (exit 0, row files and summaries written); a 26-row stub run gave 1 `Passed` (`CaseValid`, GPU), 1 `Unavailable` (`CaseExit3Unavailable`) and 24 `Failed` (exit 1) with each `validationReportError` matching the expected missing/multiple/malformed report, field mismatch, non-boolean placement, placement count and latency problem, plus exit-3-other and exit-4 failures; a one-row all-Unavailable run exited 0 with 1 `Unavailable` and no `Failed` rows. A non-executable `-SamplePath` gave 2 `Failed` rows with exit code -1 and `Matrix script error` in each `run.log`; invalid `-Runs` (0, 101, abc), model hash mismatch, image hash mismatch, invalid `-EpMatrix` device type and a non-empty output folder each exited 2 before creating or changing output. The embedded C# stub from `Test-ResNetValidationFailurePaths.ps1` also compiled, and the shared checker accepted its valid report and flagged only `latencyMs.samples missing` for its missing-latency report. `Invoke-ResNetValidationMatrix.ps1` and `Invoke-ResNetProviderValidation.ps1` now share `ResNetValidationReportChecks.ps1`.
- **O-26 (2026-12-16, Windows ML 2.6.93 / ORT 1.30.1):** elevated rerun of `Test-ResNetValidationFailurePaths.ps1` after sharing the strict report checks passed all six cases: mixed CPU fallback (exit 4, 6 of 39 Node events outside WebGPU), wrapper control (exit 0, CPU fallback `NONE`), `PARTIAL` CPU fallback (exit 1), missing latency samples (exit 1), multiple validation reports (exit 1, rejected) and wrong report field `imageSha256` (exit 1, strict base check failure).
- **O-27 (2026-12-16, Windows ML 2.6.93 / ORT 1.30.1):** `Invoke-ResNetProviderValidation.ps1` now reports a missing, unreadable or multiple sample report as one root-cause failure instead of also failing ORT placement and latency checks. Elevated `Test-ResNetValidationFailurePaths.ps1` passed all ten checks, including new missing-report, unreadable (empty), malformed-JSON and missing-report-with-PARTIAL-fallback cases; missing, empty, malformed and multiple reports each exited 1 with one root-cause report failure and no separate ORT placement or latency failure, while the missing-report-with-PARTIAL-fallback case also recorded the independent ETW failure.
- **O-28 (2026-12-16):** review-repair validation on Windows 11 build 26300 passed the Release sample build (0 warnings/errors), parsing of all five PowerShell scripts, and `Test-ResNetValidationMatrix.ps1` (40 report rows; 1 Passed, 1 Unavailable, 38 Failed; expected invalid reports rejected). Relative paths, replayable literal commands, locked-input preflight failures, before/after package inventory fields, and numeric NaN/Infinity helper checks passed. The wrapper's explicit `tracerpt -l` invocation and the stricter stub assertion were not rerun elevated. O-22's ETW results remain unauditable from committed artifacts; O-23/O-26/O-27 remain stub-backed downstream checks rather than real WPR captures.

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

## Exact commands for O-22 placement and latency

The documented O-22 command is retained below for historical context. Microsoft documents `-l` as optional and permits an ETL path as a positional input, so the historical omission of `-l` does not by itself show that conversion failed. The sample's ORT-profile placement and latency results are independently recorded above. The historical ETW counts and fallback are reported in O-22, but the raw ETL/XML/result artifacts are not committed and cannot be independently audited from this repository. The wrapper now supplies `tracerpt.exe -l <etl>` explicitly, and its stub asserts that invocation; an elevated rerun can independently reproduce the ETW results.

```powershell
# Elevated PowerShell, from the sample directory; WinML.wprp comes from Microsoft's capture-logs folder.
.\Invoke-ResNetProviderValidation.ps1 `
    -ModelPath D:\Temp\winml-validation\model\resnet50-v2-7.onnx `
    -ImagePath D:\Temp\winml-validation\photo.png `
    -WprProfilePath D:\Temp\winml-validation-tools\WinML.wprp `
    -OutputDirectory D:\Temp\winml-validation\etw-run2 `
    -Runs 10 `
    -SamplePath .\bin\Release\net8.0-windows10.0.18362.0\win-x64\ResNetWalkthrough.exe
```

The same `--profile` option also runs directly without administrator privileges. These are generic examples, not the exact O-22 commands; they assume both files are under `C:\WinMlSample`:

```powershell
$exe = '<sample>\bin\Release\net8.0-windows10.0.18362.0\win-x64\ResNetWalkthrough.exe'
$model = 'C:\WinMlSample\resnet50-v2-7.onnx'
$image = 'C:\WinMlSample\photo.png'
& $exe $model $image WebGpuExecutionProvider GPU 0 --profile C:\WinMlSample\webgpu-profile --runs 5
& $exe $model $image NvTensorRtRtxExecutionProvider GPU 0 --profile C:\WinMlSample\trt-profile --runs 5
```

Each provider directory contains the sample log and `profile\<SelectedEp>-validation.json` plus the ORT profile JSON. The ETW wrapper also writes `winml_trace.etl`, `winml_trace.xml`, `tracerpt.log` and `etw-result.json`. These raw artifacts are outside the repository and are not committed.

## Exact command and results for O-23 failure-path check

Run from the sample directory after the Release build, in elevated PowerShell:

```powershell
.\Test-ResNetValidationFailurePaths.ps1
```

The script uses temporary files and cleans them up. It needs neither a downloaded model nor a real WPR/ETW capture:

- Historical O-23/O-26/O-27 stub runs exercised downstream report and ETW-result logic, but their `tracerpt.exe` stub checked only `-o` and did not enforce the ETL `-l` argument. They therefore did not validate the real `tracerpt` input syntax. The updated stub now requires `-l`; an elevated rerun is still needed.
- Mixed CPU fallback: the embedded 1,048-byte synthetic ONNX model (SHA-256 `f48522f7fab166fbabfcc3ee4cf88f66dc0c8902fce482c16f85f34e91126858`; float32 input `[1,3,224,224]`, float32 output `[1,1000]`, opset 13) runs through the real sample with `--profile --runs 1`. `NonMaxSuppression` and `Cast` are assigned to CPU while other nodes run on WebGPU; the sample exits 4 and writes `placement.passed = false` with 11 unique WebGPU nodes (33 events) and 2 unique CPU nodes (6 events); 6 of 39 Node events are outside `WebGpuExecutionProvider`.
- ETW wrapper control: temporary stub `wpr.exe`, `tracerpt.exe` and sample executables supply 10 assigned GPU nodes, 0 assigned CPU nodes and a valid 3-sample report; the wrapper exits 0 with CPU fallback `NONE - all 10 nodes ran on GPU`.
- ETW wrapper non-NONE fallback: 10 assigned GPU nodes and 2 assigned CPU nodes with a valid report give `PARTIAL - 2 of 12 nodes ran on CPU`; the sample exits 0 and its report is valid, but the wrapper exits 1 because ETW placement failed.
- ETW wrapper missing latency samples: the report omits `latencyMs.samples`; ETW passes, the sample exits 0, and the report schema/provider is valid, but the wrapper exits 1 with `Sample validation report did not contain 3 finite measured latency samples.`

## Exact commands and results for O-24 matrix script

Run from the sample directory after the Release build, without administrator rights. The test image was a 32×32 white PNG (SHA-256 `e10c13f4f388d6b5f1a1c6a30f06f84e29069686f0c02115c4f33c690a5395c2`, the script's default hash; recipe in the sample README), different from O-19 to O-22, so latency and scores are not directly comparable.

```powershell
# Full default 12-row matrix (all nine provider names; multi-device providers add rows).
.\Invoke-ResNetValidationMatrix.ps1 `
    -ModelPath D:\Temp\resnet-matrix-test\resnet50-v2-7.onnx `
    -ImagePath D:\Temp\resnet-matrix-test\photo.png `
    -OutputDirectory D:\Temp\resnet-matrix-test\full-matrix `
    -Runs 1

# Host-supported four-provider subset.
.\Invoke-ResNetValidationMatrix.ps1 `
    -ModelPath D:\Temp\resnet-matrix-test\resnet50-v2-7.onnx `
    -ImagePath D:\Temp\resnet-matrix-test\photo.png `
    -OutputDirectory D:\Temp\resnet-matrix-test\subset-pass `
    -Runs 1 `
    -EpMatrix 'CPUExecutionProvider:CPU:0','DmlExecutionProvider:GPU:0','WebGpuExecutionProvider:GPU:0','NvTensorRtRtxExecutionProvider:GPU:0'
```

Results:

- Hash mismatch (explicit O-22 image hash `2998cffb5fd5fbfda547951774b6378eaf1e10fa8d37340b1745342514cc3cbc` against the white PNG): exit 2; `Preflight failed: Image SHA-256 mismatch...`; the output folder was not created. Invalid `-Runs` values 0, 101 and abc each exited 2 with `Preflight failed: Runs must be an integer from 1 to 100.` before file checks. Reusing the non-empty `full-matrix` folder exited 2 with `Preflight failed: OutputDirectory must be new or empty to keep runs separate...`.
- Full matrix: exit 0; 12 row folders with `run.log`, `exit-code.txt` and `command.txt`. The four passing rows (exit 0, report verified) were CPU (76 unique nodes, median 39.20 ms), DirectML (91, 8.03 ms), WebGPU (110, 9.57 ms) and TensorRT RTX (1, 1.38 ms); each report passed the strict recheck (schema version 1, requested and selected provider, device type and index, verified hashes, boolean `placement.passed=true` with all node executions on the requested provider, `warmupRuns=2`, `measuredRuns=1`, finite latency summary and one finite sample). The other eight rows exited 3 with `not offered on this device/package combination` (AMDGPU; OpenVINO CPU/GPU/NPU; QNN GPU/NPU; VitisAI NPU; MIGraphX GPU), had no report, and were classified `Unavailable`. `matrix-summary.json` recorded `hashesVerified=true`, `rowCount=12`, `passedCount=4`, `unavailableCount=8`, `failedCount=0`, `overallExitCode=0`, `validationReportVerified=true` for all four passing rows, empty `error` and `validationReportError` for every row, and runtime/GPU/EP-package metadata (`Windows ML 2.6.93.61995`, ORT `1.30.1.20261030.2.1ef9e54`, DirectML `1.15.4+241025-1615.1.dml-1.15.fac7597`; three installed `Microsoft.WinML.*` packages; `NVIDIA GeForce RTX 5070`, driver `32.0.16.2147`).
- Host-supported subset: exit 0; 4 rows passed; `overallExitCode=0`; all four reports verified.
- Single CPU row with default output folder: exit 0; auto-created `ResNetValidationMatrix-<timestamp>-<suffix>` folder; one verified passing row; `rows` remained a one-element JSON array in `matrix-summary.json`.
- Stub-backed failure/report checks: a temporary `csc.exe` stub with dummy hashed model/image files produced one `Passed` row (exit 0) for a valid report. Missing report, multiple reports, empty or invalid JSON, wrong requested/selected provider, device type/index, model/image hash, warmup or measured runs, string `placement.passed`, wrong placement target/provider counts, and missing, scalar, wrong-count or non-finite latency data each produced `Failed` (exit 1) with `validationReportVerified=false` and a specific `validationReportError`. Exit 3 with the not-offered text gave `Unavailable` (exit 0); other exit 3 and exit 4 gave `Failed` (exit 1).
- Row error handling: with `-SamplePath` set to a non-executable `.exe` file, exit 1; the row was `Failed` with exit code -1 and error text in `matrix-summary.json`; it still had `run.log` (with the matrix script error), `exit-code.txt` and `command.txt`, and both summaries were written.
- The model, image and output folders were in `D:\Temp\resnet-matrix-test` and were deleted after the run; the script writes all of a run's logs, exit codes, command lines and summaries into one output folder.

## Exact command and results for O-25 matrix test script

Run from the sample directory without administrator rights, with no built sample or downloaded model needed:

```powershell
.\Test-ResNetValidationMatrix.ps1
```

The script compiles its temporary C# stub with `%WINDIR%\Microsoft.NET\Framework64\v4.0.30319\csc.exe`, uses temporary model/image files under the system temp folder (SHA-256 hashes computed at runtime) and removes all temporary files in `finally`. The original O-25 run covered a valid-report row; a 26-row negative/classification run (1 Passed, 1 Unavailable, 24 Failed); an all-Unavailable row; row-launch errors; and preflight failures for invalid run counts, hash mismatches, invalid device type and a non-empty output folder. It did not run the separate failure-path stub, so O-25 does not establish its shared-checker behavior; the elevated O-26/O-27 wrapper runs below exercise that checker. The matrix test has since gained array-shaped report cases, PowerShell literal-command checks, relative-path checks, locked-input preflight checks, and direct NaN/Infinity checks; rerun the command above for current results.

## Exact command and results for O-26 elevated failure-path rerun

Run from the sample directory in elevated Windows PowerShell after building the Release sample:

```powershell
.\Test-ResNetValidationFailurePaths.ps1
```

The script uses temporary files and removes them in `finally`; it exited 0 and printed all six PASS lines:

- Mixed CPU fallback: the real sample exited 4; 11 unique `WebGpuExecutionProvider` nodes (33 Node events) and 2 unique CPU nodes (6 events); 6 of 39 Node events ran outside WebGPU.
- ETW wrapper control: exit 0; CPU fallback `NONE - all 10 nodes ran on GPU`; sample report schema version 1, strict base checks valid, measured runs 3, latency samples valid, ETW passed, 0 failures.
- ETW wrapper `PARTIAL` CPU fallback: exit 1; CPU fallback `PARTIAL - 2 of 12 nodes ran on CPU`; sample exit 0, ORT placement/report and latency valid, ETW failed, 1 failure recorded.
- ETW wrapper missing latency samples: exit 1; ETW passed; strict base checks valid with `SampleValidationReportError = Validation report check failed: latencyMs.samples missing.`; latency report invalid; failure recorded `Sample validation report did not contain 3 finite measured latency samples.`.
- ETW wrapper multiple reports: stub wrote `WebGpuExecutionProvider-validation.json` and `ZExtra-validation.json`; exit 1; `SampleReportValid=false`, `LatencyReportValid=false`, `OrtProfilePlacementPassed=false`, schema version 0, measured runs 0, and `SampleValidationReportError = Sample wrote multiple validation reports: WebGpuExecutionProvider-validation.json, ZExtra-validation.json.`; three failures recorded: ORT profile placement did not pass, multiple reports, and missing measured latency samples (O-27 later reduced this to the single root-cause failure).
- ETW wrapper wrong report field: stub wrote `imageSha256` as 64 zeros; exit 1; `OrtProfilePlacementPassed=true`, `SampleReportValid=false`, `LatencyReportValid=true`, schema version 1, measured runs 3, `SampleValidationReportError = Validation report check failed: imageSha256 mismatch.`; one failure recorded: `Sample validation report check failed: imageSha256 mismatch.`.

## Exact command and results for O-27 root-cause report failures

Run from the sample directory in elevated Windows PowerShell after building the Release sample:

```powershell
.\Test-ResNetValidationFailurePaths.ps1
```

The script uses temporary files and removes them in `finally`; it exited 0 and printed all ten PASS lines:

- Existing cases unchanged: mixed CPU fallback (real sample exit 4, 11 unique WebGPU nodes / 33 Node events and 2 CPU nodes / 6 events, 6 of 39 events outside WebGPU), wrapper control (exit 0, CPU fallback `NONE`, all report and ETW checks valid), `PARTIAL` CPU fallback (exit 1, ETW failure recorded), missing latency samples (exit 1, one latency failure recorded) and wrong report field `imageSha256` (exit 1, `SampleReportValid=false`, `LatencyReportValid=true`, `OrtProfilePlacementPassed=true`, one failure `Sample validation report check failed: imageSha256 mismatch.`).
- Missing report: exit 1; `SampleReportValid=false`, `LatencyReportValid=false`, `OrtProfilePlacementPassed=false`, schema version 0, measured runs 0, `SampleValidationReportError = Sample wrote no validation report.`; one failure: `Sample wrote no validation report.`.
- Unreadable (zero-byte) report: exit 1; same false report flags, schema version 0 and measured runs 0; `SampleValidationReportError = Validation report is empty.`; one failure: `Validation report is empty.`.
- Malformed report: exit 1; same false report flags, schema version 0 and measured runs 0; `SampleValidationReportError` and the single failure start with `Could not parse validation report:`.
- Missing report with `PARTIAL` CPU fallback: exit 1; `WindowsMlEtw.Passed=false`, report flags false, schema version 0, measured runs 0, `SampleValidationReportError = Sample wrote no validation report.`; two failures in order: `Sample wrote no validation report.` and `Windows ML ETW placement check failed: ETW CPU Fallback is not NONE: PARTIAL - 2 of 12 nodes ran on CPU.` (independent ETW failure retained).
- Multiple reports: exit 1; same false report flags, schema version 0 and measured runs 0; `SampleValidationReportError = Sample wrote multiple validation reports: WebGpuExecutionProvider-validation.json, ZExtra-validation.json.`; one failure: `Sample wrote multiple validation reports: WebGpuExecutionProvider-validation.json, ZExtra-validation.json.`.

## Review repair regression rerun (O-28)

Run from the repository root; this non-elevated check uses temporary stubs and does not need a model or network:

```powershell
pwsh -NoProfile -File .\.agents\skills\windows-ml\samples\ResNetWalkthrough\Test-ResNetValidationMatrix.ps1
```

Results on Windows 11 build 26300 with PowerShell 7.7.0/.NET SDK 11.0.101:

- `dotnet build ResNetWalkthrough.csproj -c Release -m:1 --no-restore` (from the sample directory): exit 0, 0 warnings and 0 errors.
- PowerShell parser check: all five sample scripts passed.
- The matrix test exited 0. Its malformed-report matrix had 40 rows: 1 `Passed`, 1 `Unavailable`, and 38 `Failed`, including root/scalar/object arrays and nonzero exits with row error text.
- Relative model/image/sample/output paths, PowerShell-literal `command.txt` escaping, locked model/image/sample read preflight (exit 2 before output creation), pre/post EP package inventory fields, and direct NaN/positive-infinity/negative-infinity helper checks all passed.
- The elevated ETW failure-path script was not run. Its updated `tracerpt` stub now requires `-l`; a real elevated rerun is still needed before treating historical ETW observations as verified.

## Scope and gaps

No semantic labels were evaluated. The 2026-12-16 runs used `resnet50-v2-7.onnx` (SHA-256 `79102261eb6e5fd7af5d27f41316293e388c5cb691e5d25bfb035c4f64fefe31`, 102 MB) and generated PNGs: O-19 used a different synthetic image, so its scores are not comparable with O-20/O-21. O-20 and O-21 used the same image (SHA-256 `ff8ec99fa8e154d95a0111e6a7963d48afd8fd9cef1a60443d93dfd07d3a1479`); O-9 and O-10 used the 2026-10-10 image. O-22 later captured operator placement and `session.Run` latency for WebGPU and TensorRT RTX with a different synthetic image (SHA-256 `2998CFFB5FD5FBFDA547951774B6378EAF1E10FA8D37340B1745342514CC3CBC`); it used the ORT event trace and Windows ML ETW `EpDeviceUsage` events (CPU Fallback `NONE`). The ETW wrapper decodes WPR output directly with `tracerpt.exe`; Microsoft's `Get-WinMLRundown.ps1`/`wpaexporter.exe` rundown log was not used. GPU utilization was still not captured, and the latency numbers are single-host, single-process measurements rather than a statistical benchmark. O-20/O-21 originally lacked per-node traces; O-22 adds them for WebGPU and uncached TensorRT RTX only. DirectML `--cache` and TensorRT RTX `--cache` remain untraced. OpenVINO, QNN, VitisAI, MIGraphX and AMDGPU were not run. WebGPU was run without `--download` or `--cache`: a `NotPresent` acquisition and a WebGPU compilation cache were not exercised (O-21). TensorRT RTX acquisition while `NotPresent` (O-12) and a Store download were not exercised in O-20: the EP was already installed and the catalog reported `NotReady`. TensorRT RTX inference, compilation and cache reuse, and DirectML `--cache` original-model selection, are verified on both 2.4.89 (O-11, O-13 to O-15) and 2.6.93 (O-20). WebGPU inference is verified on 2.6.93 only (O-21). O-23 uses a synthetic ONNX model with ResNet-compatible metadata and temporary wrapper stubs; it verifies validation failure paths, not ResNet inference or a real WPR/ETW capture. O-24 verified input hashes, strict and negative report checks, per-row error recording, environment metadata and matrix exit codes on this host; eight rows of its default matrix exited 3 before inference because the provider was not offered on this device/package combination, so those providers were still not exercised. O-25 ran non-elevated and exercised shared checks through the matrix only; it did not separately invoke the failure-path stub; O-26 then reran the elevated ETW wrapper script and passed all six cases, including multiple reports and a wrong report field; O-27 reran it with missing-report, unreadable (empty and malformed) and missing-report-with-PARTIAL-fallback cases and confirmed one root-cause report failure for missing, unreadable and multiple reports while retaining independent ETW failures. These observations do not qualify any Trackdub pipeline stage. The original model and raw console logs are not stored in the repository. `--profile` and `Invoke-ResNetProviderValidation.ps1` provide placement and latency checks; see the [Windows ML logging procedure](https://learn.microsoft.com/windows/ai/new-windows-ml/logs) for Microsoft's rundown log categories.
