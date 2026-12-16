# Trackdub observations

Tier 3. These are things seen on Trackdub machines. None is a platform fact: some may come from Trackdub's own configuration, export choices or bugs. Treat each as a lead to re-test. Before code relies on one, reproduce it under the current versions and update its entry.

## Entry format

Every entry records:
- **Observed:** date, and the agent or person.
- **Setup:** OS, GPU and driver, package versions, model or export, how it was run.
- **Result:** what was seen, quoting the decisive line.
- **Reproduced:** how many times, under which variations.
- **Cause confidence:**
  - *confirmed*: cause found and fix verified;
  - *suspected*: plausible cause, not isolated;
  - *unknown*: not investigated;
  - *contradicted*: a higher tier disagrees;
  - *not applicable*: the entry records a state, not a failure.
- **Status:**
  - *current*: still relied on;
  - *needs re-test*: cause not settled, or versions moved on;
  - *misconfiguration*: Trackdub's own setup caused it;
  - *superseded*: no longer applies.
- **Acted on in:** files or PRs that encode a decision based on it, or "nothing".

Every field is required; write "unknown" or "nothing" rather than leaving one out. Add entries; do not rewrite history. When re-testing, append a dated result to the entry.

---

### O-1. A foreign `onnxruntime.dll` removed DirectML from the desktop

- **Observed:** 2026-10-07, Claude Code session.
- **Setup:**
  - OS and GPU: Windows 11 Pro 10.0.26200; NVIDIA GeForce RTX 5070, driver 617.42 as read on 2026-10-10 (the driver at observation time was not recorded).
  - Packages: the Windows App SDK 1.8-era Windows ML packages (exact version unknown) plus stock ORT 1.30 from the desktop build.
  - Model or export: every DirectML stage, not model-specific.
  - How run: Desktop app (Trackdub-gated). A build target, `AlignOnnxRuntimeNativeForGenAi`, copied stock ORT 1.30 over Windows ML's `onnxruntime.dll`.
- **Result:** Every DirectML stage silently ran on CPU. `GetEpDevices()` listed no `DmlExecutionProvider`.
- **Reproduced:** Yes. The fix (moving GenAI to `.WinML` and deleting the target) restored DirectML, measured end to end.
- **Cause confidence:** confirmed.
- **Status:** misconfiguration (Trackdub build step), now fixed.
- **Acted on in:** #419; Trackdub-gated branch `feat/winml-2.4-desktop`.
- **Lesson worth keeping:** any build step that copies `onnxruntime*.dll` into an output folder can replace Windows ML's runtime. Learn's warning against mixing GenAI flavors (Tier 1) points the same way.

### O-2. GenAI Whisper and Qwen2.5 failed on DirectML

- **Observed:** 2026-10-07, Claude Code session.
- **Setup:**
  - OS and GPU: Windows 11 Pro 10.0.26200; NVIDIA GeForce RTX 5070, driver 617.42 as read on 2026-10-10 (the driver at observation time was not recorded).
  - Packages: Windows ML 2.4.89 (ORT 1.27.1), GenAI.WinML 0.17.1.
  - Model or export: Trackdub's bundled Whisper and Qwen2.5 GenAI exports, which were built for CPU/CUDA, not DirectML.
  - How run: a standalone probe in `D:\tdhost\gp` that loads the model and generates.
- **Result:**
  - Whisper ended the host process inside `Generator.SetInputs`.
  - Qwen2.5 failed its first DirectML kernel with `DmlFusedNode` 0x80070057.
- **Reproduced:** On one machine, one export each. Not tried with DirectML-targeted exports or other drivers.
- **Cause confidence:** suspected. The exports were never built for DirectML, so this may say more about the exports than about GenAI on DirectML.
- **Status:** needs re-test before relaxing the exclusion.
- **Acted on in:** `GenAiProviders` in `StageRuntimeRequirements.cs`; the DirectML refusal in `OnnxExecutionProviderSmokeTester.cs`.

### O-3. Only the uppercase `DML` provider spelling took effect in GenAI

- **Observed:** 2026-10-07, Claude Code session.
- **Setup:** Same probe as O-2. `config.SetProviderOption("DML", "enable_graph_capture", "0")` versus lower-case `dml`.
- **Result:** The option appeared to take effect only with `DML`.
- **Reproduced:** Once.
- **Cause confidence:** unknown. GenAI main normalizes provider names case-insensitively ([upstream](../upstream/ort-and-genai-source.md)); 0.17.1's behaviour is unverified. The difference may have come from another variable in the probe.
- **Status:** needs re-test. Do not encode casing rules from this.
- **Acted on in:** nothing in code.

### O-4. GenAI on NvTensorRtRtx ended the host process

- **Observed:** before 2026-10-09 (recorded in the smoke tester's message), observer not recorded.
- **Setup:**
  - OS and GPU: unknown.
  - Packages: unknown.
  - Model or export: Trackdub's bundled GenAI models.
  - How run: GenAI model load on the TRT-RTX EP; the exact route is unknown.
- **Result:** A native stack overflow ended the host process.
- **Reproduced:** Unknown.
- **Cause confidence:** unknown.
- **Status:** needs re-test.
- **Acted on in:** `WithoutTensorRtFamilies` for GenAI in `StageRuntimeRequirements.cs`; the TRT refusal in `OnnxExecutionProviderSmokeTester.cs`.

### O-5. Full pipeline completed on Windows ML 2.4

- **Observed:** 2026-10-07, Claude Code session. Evidence lives in a local run folder, not in the repository.
- **Setup:**
  - OS and GPU: Windows 11 Pro 10.0.26200; NVIDIA GeForce RTX 5070, driver 617.42 as read on 2026-10-10 (the driver at observation time was not recorded).
  - Packages: Windows ML 2.4.89 (ORT 1.27.1), GenAI.WinML 0.17.1, after the DirectML VRAM factor change (#418).
  - Model or export: Trackdub's default per-stage models as planned at the time.
  - How run: a full dubbing pipeline run on a test clip, with no provider overrides.
- **Result:**

  | Stage | Provider |
  | --- | --- |
  | VAD | DirectML |
  | Diarization | TRT-RTX |
  | ASR (qwen3) | DirectML |
  | GenAI | CPU |
  | Translation | CPU |
  | TTS | CPU |

  The run completed with no overrides.
- **Reproduced:** Once.
- **Cause confidence:** not applicable.
- **Status:** needs re-test. It goes stale as soon as pins, the planner or exports change, so re-run before quoting it.
- **Acted on in:** nothing; it was used as evidence in #419's description.

### O-6. Managed ORT 1.30 runs against native ORT 1.27.1 on Windows

- **Observed:** 2026-10-09, from the build configuration, not from a failure.
- **Setup:** On the Windows TFM, `Microsoft.ML.OnnxRuntime.Gpu` is referenced managed-only, with `ExcludeAssets="native"`; the native ORT is Windows ML's.
- **Result:** The pipeline works (O-5). No crash has been attributed to the version gap.
- **Reproduced:** not applicable; this is a configuration fact.
- **Cause confidence:** not applicable. The risk is explained in [upstream](../upstream/ort-and-genai-source.md). Nobody has inspected the output folder to confirm which managed copy ships ([upstream/packages.md](../upstream/packages.md)).
- **Status:** superseded on 2026-10-10. The Windows host project no longer references stock managed ORT. Its output `Microsoft.ML.OnnxRuntime.dll` matched the Windows ML 2.4.89 package copy, and its `onnxruntime.dll` matched that package's win-x64 native. The CUDA worker output matched stock managed ORT 1.30 and `Microsoft.ML.OnnxRuntime.Gpu.Windows` 1.30 win-x64 native, under `inference-worker\` only. This was a file-hash check of a Debug build, not a model run.
- **Acted on in:** `src/Trackdub.Inference.Onnx/Trackdub.Inference.Onnx.csproj` (Windows ML managed binding on the host; stock managed ORT only for the worker host compile) and `src/Trackdub.InferenceWorker/Trackdub.InferenceWorker.csproj`.

### O-7. Deep scratch paths broke native DLL loading

- **Observed:** 2026-10-07, Claude Code session.
- **Setup:**
  - OS and GPU: Windows 11 Pro 10.0.26200; NVIDIA GeForce RTX 5070, driver 617.42 as read on 2026-10-10 (the driver at observation time was not recorded).
  - Packages: Windows ML 2.4.89, GenAI.WinML 0.17.1.
  - Model or export: not model-specific.
  - How run: probe executables built and run under a long temp path.
- **Result:** The native DLL loader failed. The same probe moved to `D:\tdhost\...` worked.
- **Reproduced:** Once.
- **Cause confidence:** suspected (path length).
- **Status:** current, as a practical tip only.
- **Acted on in:** nothing in code; probes since then have lived under `D:\tdhost\`.

### O-8. ResNet dynamic-batch rejection on the standalone sample

- **Observed:** 2026-10-10, Codex agent.
- **Setup:**
  - OS and GPU: Windows 11 Pro, build 26200; NVIDIA GeForce RTX 5070, driver 32.0.16.1742.
  - Packages: Windows ML 2.4.89; System.Drawing.Common 8.0.31; .NET SDK 10.0.401 / runtime 8.0.31.
  - Model or export: `resnet50-v2-7.onnx` (SHA-256 `79102261…F31`, 102 MB) from the Microsoft Learn walkthrough.
  - How run: standalone ResNetWalkthrough sample, `.agents/skills/windows-ml/samples/ResNetWalkthrough/`.
- **Result:** The sample's shape guard rejected the model because it declared a dynamic batch dimension (`[-1,3,224,224]` and `[-1,1000]`). The guard previously required the batch dimension to be exactly `1`.
- **Reproduced:** Once. The fix was verified by the same agent on the same machine.
- **Cause confidence:** confirmed. Guard fixed to accept `1` or `-1` for the batch position while rejecting any other value and preserving strict rank, spatial and output-shape checks. Binding a fixed batch-1 tensor against a model that declares dynamic batch is valid ONNX semantics.
- **Status:** current.
- **Acted on in:** `MatchesSingleImageShape` in `Program.cs` (PR #484).

### O-9. ResNet CPU inference, three executions

- **Observed:** 2026-10-10, Codex agent.
- **Setup:** Same as O-8. Explicit `CPUExecutionProvider`, CPU device 0.
- **Result:** Exit 0. Inference returned 1000 finite scores and top-five output:
  ```
  Class index 644: 28.9243%
  Class index 604: 11.6401%
  Class index 499: 5.8384%
  Class index 714: 4.7572%
  Class index 111: 2.7703%
  ```
- **Reproduced:** Once with this model/image combination. No labeled accuracy evaluation.
- **Cause confidence:** not applicable.
- **Status:** current, as a baseline for comparison only.
- **Acted on in:** nothing.

### O-10. ResNet DirectML inference

- **Observed:** 2026-10-10, Codex agent.
- **Setup:** Same as O-8. Explicit `DmlExecutionProvider`, GPU device 0.
- **Result:** Exit 0. Top-five output matched CPU scores to four decimal places (same values as O-9). No per-node placement trace was captured.
- **Reproduced:** Once.
- **Cause confidence:** not applicable.
- **Status:** current.
- **Acted on in:** nothing.

### O-11. ResNet DirectML with --cache selected the original model

- **Observed:** 2026-10-10, Codex agent.
- **Setup:** Same as O-8. `DmlExecutionProvider`, `--cache`.
- **Result:** Exit 0. Logged `Using original model; no unvalidated compiled artifact was selected.` Compiled-artifact promotion and reuse were not exercised on this path.
- **Reproduced:** Once.
- **Cause confidence:** not applicable.
- **Status:** current.
- **Acted on in:** nothing.

### O-12. TensorRT RTX catalog state during acquisition

- **Observed:** 2026-10-10, Codex agent.
- **Setup:** Same as O-8. `NvTensorRtRtxExecutionProvider` without `--download`.
- **Result:** Exit 3; catalog reported `NotPresent`. A concurrent process run during an active download by another process also reported `NotPresent`, even though `Get-AppxPackage` already listed the EP package. The sample stopped without silently substituting another provider.
- **Reproduced:** Once per variant.
- **Cause confidence:** not applicable (behaviour matches documented install states). The intermediate `NotPresent` during download is unexpected but not investigated.
- **Status:** needs re-test if the catalog readiness API changes.
- **Acted on in:** nothing.

### O-13. TensorRT RTX catalog preparation and original-model inference

- **Observed:** 2026-10-10, Codex agent.
- **Setup:** Same as O-8. `NvTensorRtRtxExecutionProvider`, `--download`, after `Get-AppxPackage` confirmed both `Microsoft.WinML.NVIDIA.TRT-RTX.EP.2` and `Microsoft.WinML.NVIDIA.TRT-RTX.EP.Framework.2` version `2.30.49.0`.
- **Result:** Exit 0 after acquisition (~4 min). Dynamic-shape profile warnings appeared in native diagnostics; no undocumented options were added. Uncached run top-five class indices matched O-9/O-10; highest score was 29.0548%.
- **Reproduced:** Once.
- **Cause confidence:** not applicable.
- **Status:** current.
- **Acted on in:** nothing.

### O-14. TensorRT RTX canonical EP name for cache lookup

- **Observed:** 2026-10-10, Codex agent.
- **Setup:** Same as O-8. `NvTensorRtRtxExecutionProvider`, `--download`, `--cache`.
- **Result:** The device reported `NvTensorRTRTXExecutionProvider` (different casing from the CLI argument). Using the CLI spelling in compatibility metadata returned no usable metadata. Switching to the device's `EpName` property caused compilation to report `EP_SUPPORTED_OPTIMAL`.
- **Reproduced:** Once.
- **Cause confidence:** confirmed for this provider/version. Not generalised to every provider.
- **Status:** current.
- **Acted on in:** `GetValidatedModelPath` and `IsOptimal` in `Program.cs` (PR #484). The `epName` parameter now uses `selected[0].EpName` rather than the command-line selection string.

### O-15. TensorRT RTX cache reuse across processes

- **Observed:** 2026-10-10, Codex agent. Subsequent to O-14 (compilation published the cache index).
- **Setup:** Same as O-8. New process, `NvTensorRtRtxExecutionProvider`, `--cache` (no `--download`).
- **Result:** Exit 0. Logged `Reusing source-matched, EP-validated compiled model.` Top-five output:
  ```
  Class index 644: 29.2965%
  Class index 604: 11.6305%
  Class index 499: 5.7555%
  Class index 714: 4.6999%
  Class index 111: 2.7831%
  ```
  Scores differed from O-9/O-10 and from the O-13 uncached run; top-five indices were the same across all.
- **Reproduced:** Once.
- **Cause confidence:** not applicable. Score variation across EP backends and engine builds is expected.
- **Status:** current.
- **Acted on in:** nothing.

### O-16. PR #484 Release build, zero warnings

- **Observed:** 2026-10-15, Codex agent.
- **Setup:** Same as O-8 (OS/GPU/packages). Rebuilt the isolated sample from `main` at the PR #484 commit, Release, warnings-as-errors.
- **Result:** Zero warnings, zero errors. Eight shape-guard cases passed: fixed and dynamic input batch accepted; batch 2, a dynamic spatial dimension and wrong rank rejected; fixed and dynamic output batch accepted; batch 0 rejected. No-argument usage returned exit code 2.
- **Reproduced:** Once.
- **Cause confidence:** not applicable.
- **Status:** current.
- **Acted on in:** nothing (verification pass, not a code change).

### O-17. QNN HTP options and static dimension overrides on Snapdragon X2 Elite

- **Observed:** 2026-12-14, Antigravity session (verified live on QDC `sa1109938` and `sa1110251`).
- **Setup:**
  - OS and GPU/NPU: Windows 11 `10.0.28000` ARM64; Snapdragon X2 Elite `X2E88100`, Hexagon NPU driver `30.0.225.0`, Adreno X2-90 GPU driver `32.0.157.0`.
  - Packages: Windows ML `Microsoft.WinML.Qualcomm.QNN.EP.Framework.2` `2.2510.57.0`, self-contained `win-arm64` `Trackdub.Benchmarks.DevHost.exe` and `QnnDiag` probe.
  - Model or export: `2d106det_qdq_int8`, `scrfd_500m_qdq_int8`, `latentsync_vae_enc`, `cosyvoice_flow_fp32`, `kokoro`, `silero_vad`.
  - How run: Live A/B benchmarks and ORT JSON profiling over SSH on QDC.
- **Result:**
  - Passing `"htp_performance_mode": "burst"` and `"htp_graph_finalization_optimization_mode": "3"` sped up `2d106det_qdq_int8` from `1.08 ms` to `0.143 ms` avg (`7.55x`) and `scrfd_500m_qdq_int8` from `1.43 ms` to `0.459 ms` avg (`3.11x`).
  - Dynamic symbolic dimensions forced `latentsync_vae_enc` (`0.2%` QNN, `1656.25 ms`) and `cosyvoice_flow_fp32` (`11.9%` QNN, `18.58 ms`) onto CPU; pinning them via `AddFreeDimensionOverrideByName` flipped both to `100.0%` QNN (`87.43 ms` and `1.28 ms`).
  - Adreno `DmlExecutionProvider` was slower than Oryon CPU on small vision/audio models (`scrfd_500m_qdq_int8` `31.25 ms` vs `5.92–8.11 ms`; `sepformer_osd` `64.83 ms` vs `2.91 ms`) and failed `ConvTranspose`/`AveragePool`/QDQ ops.
- **Reproduced:** Yes, across Waves 1–3 and `QnnDiag` A/B runs on `sa1109938` and `sa1110251`.
- **Cause confidence:** confirmed (corroborated by Tier-2 ORT `qnn_execution_provider.cc:422-440` and `winml-cli` `ep_device.py:377-389`).
- **Status:** current.
- **Acted on in:** `WinMlCatalogSessionOptionsExtensions.cs`, `QualcommAdrenoProviderOrdering.cs`, `RuntimePlanFactory.cs`, `OnnxModelBenchmarkRunner.cs`, and `docs/reference/qualcomm-qnn-arm64-findings.md`.

### O-18. Input-boundary `QuantizeLinear` hides QNN execution from `GetEpDeviceForInputs()`

- **Observed:** 2026-12-14, Antigravity session (verified live on QDC `sa1110251`).
- **Setup:** Same as O-17; static INT8 QDQ `2d106det_qdq_int8.onnx` and `scrfd_500m_qdq_int8.onnx` under `QNNExecutionProvider`.
- **Result:** `QnnModel::ComposeGraph` compiled and ran the entire QDQ body on Hexagon HTP (`93.7%` and `76.8%` of profiled node time), but ORT placed the single input `QuantizeLinear` node on `CPUExecutionProvider`, causing `session.GetEpDeviceForInputs()` to report `CPUExecutionProvider` and `Trackdub.Benchmarks.DevHost` to throw `"Explicit qnn benchmark resolved to 'cpu'; refusing to report it as qnn."`
- **Reproduced:** Yes, on both QDQ face models on `sa1109938` and `sa1110251`.
- **Cause confidence:** confirmed via ORT verbose `VerifyEachNodeIsAssignedToAnEp` logs and ORT JSON profiling.
- **Status:** current.
- **Acted on in:** `AnalyzeProfileExecutionProviderCoverage` in `OnnxModelBenchmarkRunner.cs`.

### O-19. ResNet sample Release build and CPU/DirectML inference on Windows ML 2.6.93

- **Observed:** 2026-12-16, Freebuff (Buffy) session.
- **Setup:**
  - OS and GPU: Windows 11 Pro 10.0.26300; NVIDIA GeForce RTX 5070, driver 32.0.16.2147.
  - Packages: Windows ML 2.6.93 (ORT 1.30.1); System.Drawing.Common 8.0.31; .NET SDK 11.0.101 / runtime 8.0.34.
  - Model or export: `resnet50-v2-7.onnx` (SHA-256 `79102261eb6e5fd7af5d27f41316293e388c5cb691e5d25bfb035c4f64fefe31`, 102 MB) from the Microsoft Learn walkthrough; synthetic 320×240 PNG generated for this run.
  - How run: standalone ResNetWalkthrough sample, `.agents/skills/windows-ml/samples/ResNetWalkthrough/`, after updating the package pin to 2.6.93 and re-evaluating `packages.lock.json`.
- **Result:**
  - `dotnet build -c Release -m:1`: 0 warnings, 0 errors. No-argument run returned exit code 2.
  - CPU (`CPUExecutionProvider`, CPU device 0): exit 0, 1000 finite scores, top five:
    ```
    Class index 722: 67.7443%
    Class index 417: 2.9315%
    Class index 107: 1.9186%
    Class index 818: 1.6706%
    Class index 950: 1.2624%
    ```
  - DirectML (`DmlExecutionProvider`, GPU device 0): exit 0, same top-five indices; scores matched CPU to within 0.0001 percentage point (highest score 67.7444%).
- **Reproduced:** Once per path. No labeled accuracy evaluation; synthetic image; no per-node placement trace.
- **Cause confidence:** not applicable.
- **Status:** current, as a baseline for comparison only.
- **Acted on in:** sample pin in `ResNetWalkthrough.csproj` (2.6.93), `packages.lock.json`, sample `README.md` and `runtime-validation.md`.

### O-20. ResNet TensorRT RTX and cache paths on Windows ML 2.6.93

- **Observed:** 2026-12-16, Freebuff (Buffy) session.
- **Setup:**
  - OS and GPU: Windows 11 Pro 10.0.26300; NVIDIA GeForce RTX 5070, driver 32.0.16.2147.
  - Packages: Windows ML 2.6.93 (ORT 1.30.1); System.Drawing.Common 8.0.31; .NET SDK 11.0.101 / runtime 8.0.34. Installed TRT-RTX EP packages: `Microsoft.WinML.NVIDIA.TRT-RTX.EP.2` and `Microsoft.WinML.NVIDIA.TRT-RTX.EP.Framework.2` 2.50.53.0 (newer than 2.30.49.0 in O-13).
  - Model or export: `resnet50-v2-7.onnx` (SHA-256 `79102261eb6e5fd7af5d27f41316293e388c5cb691e5d25bfb035c4f64fefe31`, 102 MB) from the Microsoft Learn walkthrough; a new synthetic 320×240 PNG (SHA-256 `ff8ec99fa8e154d95a0111e6a7963d48afd8fd9cef1a60443d93dfd07d3a1479`) different from the O-19 image.
  - How run: standalone ResNetWalkthrough sample, `.agents/skills/windows-ml/samples/ResNetWalkthrough/`, rebuilt in Release against the 2.6.93 pin (locked restore; 0 warnings, 0 errors); sample cache absent before the runs.
- **Result:**
  - DirectML `--cache` (`DmlExecutionProvider`, GPU device 0): exit 0. Logged `Using original model; no unvalidated compiled artifact was selected.` Top five: `722: 65.6405%`, `417: 5.6838%`, `818: 2.4922%`, `950: 2.4372%`, `951: 1.7220%`. The cache held an unpublished generation directory (compiled `model.onnx`, 102,443,906 bytes) and no `validated.txt` at the cache-key root.
  - TensorRT RTX uncached (`NvTensorRtRtxExecutionProvider`, GPU device 0, no `--download`): exit 0. Catalog reported `NvTensorRTRTXExecutionProvider: NotReady`; preparation and registration succeeded. Dynamic-shape profile warnings appeared in native diagnostics; top five: `722: 65.5129%`, `417: 5.6971%`, `818: 2.4940%`, `950: 2.4286%`, `951: 1.7428%`.
  - TensorRT RTX `--cache`, first run: exit 0. Logged `Compiled-model compatibility: EP_SUPPORTED_OPTIMAL` and `Compiled artifact validated; published cache index.` The cache-key root holds `validated.txt` (32 bytes) with the published generation GUID; that generation directory holds `model.onnx` (1,202 bytes) and an `.engine` sidecar (103,471,356 bytes); top five: `722: 65.5782%`, `417: 5.6902%`, `818: 2.5020%`, `950: 2.4409%`, `951: 1.7179%`.
  - TensorRT RTX `--cache`, new process (no `--download`): exit 0. Logged `Compiled-model compatibility: EP_SUPPORTED_OPTIMAL` and `Reusing source-matched, EP-validated compiled model.` Printed top-five scores matched the first cached run; cache file times were unchanged.
  - All four runs returned the same top-five class indices (722, 417, 818, 950, 951); scores differed across backends and engine builds.
- **Reproduced:** Once per path (four runs) with the same model and image. No labeled accuracy evaluation; no per-node placement trace.
- **Cause confidence:** not applicable.
- **Status:** current, as a validation baseline for Windows ML 2.6.93.
- **Acted on in:** `samples/ResNetWalkthrough/runtime-validation.md` and sample `README.md`.

### O-21. ResNet WebGPU inference on Windows ML 2.6.93

- **Observed:** 2026-12-16, Freebuff (Buffy) session.
- **Setup:**
  - OS and GPU: Windows 11 Pro 10.0.26300; NVIDIA GeForce RTX 5070, driver 32.0.16.2147.
  - Packages: Windows ML 2.6.93 (ORT 1.30.1); System.Drawing.Common 8.0.31; .NET SDK 11.0.101 / runtime 8.0.34. Installed WebGPU EP package: `Microsoft.WinML.ONNX.WebGPU.EP.2` 0.6.0.0.
  - Model or export: `resnet50-v2-7.onnx` (SHA-256 `79102261eb6e5fd7af5d27f41316293e388c5cb691e5d25bfb035c4f64fefe31`, 102 MB) from the Microsoft Learn walkthrough; synthetic 320×240 PNG (SHA-256 `ff8ec99fa8e154d95a0111e6a7963d48afd8fd9cef1a60443d93dfd07d3a1479`, the same image as O-20).
  - How run: standalone ResNetWalkthrough sample, `.agents/skills/windows-ml/samples/ResNetWalkthrough/`, rebuilt in Release against the 2.6.93 pin (locked restore; 0 warnings, 0 errors). From `D:\Temp\winml-run` using the sample Release executable (`$exe`, path in `runtime-validation.md`): `& $exe resnet50-v2-7.onnx photo.png WebGpuExecutionProvider GPU 0`, without `--download` or `--cache`. The sample used its explicit WebGPU sequence: prepare and register, create and run one session, then call `UnregisterExecutionProviderLibrary("WebGpuExecutionProvider")` in `finally` after session disposal.
- **Result:**
  - Exit 0. Catalog reported `WebGpuExecutionProvider: NotReady`; enumeration reported `Matching device 0: WebGpuExecutionProvider, Microsoft, GPU`. Preparation and registration succeeded, and the sample required and received 1000 finite logits. Top five:
    ```
    Class index 722: 65.6405%
    Class index 417: 5.6838%
    Class index 818: 2.4921%
    Class index 950: 2.4371%
    Class index 951: 1.7220%
    ```
  - Top-five indices matched O-20; scores were within 0.0001 percentage point of the O-20 DirectML run (`722: 65.6405%`, `417: 5.6838%`, `818: 2.4922%`, `950: 2.4372%`, `951: 1.7220%`). Exit 0 means the `finally` cleanup, including the WebGPU unregister call, completed without an unhandled exception.
- **Reproduced:** Once. No labeled accuracy evaluation; no per-node placement trace, so full WebGPU graph coverage is not established.
- **Cause confidence:** not applicable.
- **Status:** current, as a validation baseline for Windows ML 2.6.93.
- **Acted on in:** `samples/ResNetWalkthrough/runtime-validation.md` and sample `README.md`.
