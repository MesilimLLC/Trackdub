# WinML CLI & Auto-Optimize Workflow (Non-Generative Models)

Trackdub uses Microsoft's `winml-cli` and the `auto-optimize` skill as an **offline developer / ModelLab toolchain** (`tools/winml/`) to audit, quantize, and profile **non-generative ONNX models** across Windows ML execution providers (`qnn`, `openvino`, `vitisai`, `dml`, `cpu`), feeding validated outputs into Olive recipes and premade Hugging Face variants.

> **Shipping boundary:** `winml-cli` requires an x64 Python venv (`cpython-3.11-windows-x86_64-none` for PyPI `winml-cli` 0.5.0, or `cpython-3.14-windows-x86_64-none` for unreleased upstream `main`, via `uv`) and is **never** invoked by the shipping desktop app. All generative, seq2seq, and diffusion models (`whisper-*`, `phi-genai`, `qwen-*`, `opus-mt`, `madlad`, TTS, `LatentSync`) remain exclusively on Olive / ORT GenAI.

## Model Scope

- **Wave 1 (pilot):**
  - `InsightFace/scrfd-500m` (`face-detection`)
  - `InsightFace/2d106det` (`face-landmarks`)
  - `onnx-community/silero-vad` (`vad`)
  - `cgus/diar_streaming_sortformer_4spk-v2.1-onnx` (`diarization`)
- **Wave 2:**
  - `csukuangfj/sherpa-onnx-spleeter-2stems` (`separation`)
  - `Rikorose/DeepFilterNet3` (`speech-enhancement`)
  - `tonythethompson/sepformer-whamr16k-onnx` (`overlap-rescue`)
  - `wav2vec2-lv60-espeak-cv-ft-onnx` (`forced-alignment`)

## Developer Workflow

### 0. Windows ARM64 Readiness Gate (before Snapdragon X / QNN runs)

```powershell
.\tools\dev\Verify-WinArm64Readiness.ps1 -ProbeWinMl
```

Builds `Trackdub.Cli` for `win-arm64`, verifies all non-IL native binaries in the output have PE Machine `0xAA64` (`ARM64`, no stray `0x8664` x64 DLLs), and probes Windows ML provider registration on Arm64 hosts.

### 1. Bootstrap `winml-cli` (idempotent)

```powershell
.\tools\winml\Bootstrap-WinmlCliVenv.ps1
```

Creates `%LOCALAPPDATA%\Trackdub\tools\winml-cli-env` using `uv` with `cpython-3.11-windows-x86_64-none` (x64 works on both x64 and Windows on Arm; pass `-PythonSpec cpython-3.14-windows-x86_64-none` for unreleased upstream `main`), installs `winml-cli[audio]`, and prints `winml sys --list-device --list-ep`.

### 2. Multi-EP Static Compatibility Audit

```powershell
.\tools\winml\Audit-NonGenModels.ps1 -Wave Wave1
```

Runs a local Python `onnx.load` metadata probe (opsets/nodes/inputs/outputs — the audit does not invoke `winml inspect`) plus bounded `winml analyze` across cached non-generative components and emits `build/winml-audit/compatibility-matrix.json` and `.md`. Uncached models are reported honestly as `not_downloaded` with the `dotnet run --project src/Trackdub.Tools -- ingest --model <id>` command.

### 3. Stage an `auto-optimize` Run (target hardware)

```powershell
.\tools\winml\Invoke-AutoOptimizeRun.ps1 -ModelId InsightFace/scrfd-500m -TargetEp qnn
```

Verifies the target EP is registered in `winml sys --list-ep`, creates an isolated run folder under `build/winml-autoopt/`, and captures baseline `inspect`, `analyze`, and `perf` artifacts for the `auto-optimize` skill loop.

### 4. Promote Verified Outputs

- **Stage a portable HF variant** (dry run; uploads only with explicit `-Publish` via `Publish-TrackdubPackVariant.ps1`; blocks `.bin` EP-context sidecars and `EPContext` ONNX nodes):
  ```powershell
  .\tools\winml\Promote-WinmlArtifact.ps1 -ModelId onnx-community/silero-vad -ArtifactDir build/winml-autoopt/... -Target HfVariant -ShortName silero-vad -Variant int8
  # Publishing step (uploads the staged variant):
  .\tools\winml\Promote-WinmlArtifact.ps1 -ModelId onnx-community/silero-vad -ArtifactDir build/winml-autoopt/... -Target HfVariant -ShortName silero-vad -Variant int8 -Publish
  ```
  Pass -Variant when the requested precision does not identify one declared variant. For a multi-graph model, -Component selects the destination slot for the champion; the other required graphs still travel with it.
- **Olive recipe** (generates `${MODEL_ROOT}` recipe JSON + manifest `recipe_bindings` snippet):
  ```powershell
  .\tools\winml\Promote-WinmlArtifact.ps1 -ModelId InsightFace/scrfd-500m -ArtifactDir build/winml-autoopt/... -Target OliveRecipe -ExecutionProvider qnn -Precision int8 -CalibrationDataConfig scrfd-calibration
  ```

## Hardware Validation Policy

- Never flip `qnn`, `openvino`, or `vitisai` into `bundled-models.manifest.json` `supported_providers` or `recipe_bindings` from static `winml analyze` alone.
- Only commit manifest NPU entries after live execution/accuracy/latency verification on target hardware (Snapdragon X for `qnn`, Intel Core Ultra for `openvino`, AMD Ryzen AI for `vitisai`).
