# WinML CLI & Auto-Optimize Workflow (Non-Generative Models)

Trackdub uses Microsoft's `winml-cli` and the `auto-optimize` skill as an **offline developer / ModelLab toolchain** (`tools/winml/`) to audit, quantize, and profile **non-generative ONNX models** across Windows ML execution providers (`qnn`, `openvino`, `vitisai`, `dml`, `cpu`), feeding validated outputs into Olive recipes and premade Hugging Face variants.

> **Shipping boundary:** `winml-cli` runs in an isolated host-native Python 3.11 venv created with `uv` (`cpython-3.11-windows-x86_64-none` on x64, `cpython-3.11-windows-arm64-none` on Windows on Arm, for PyPI `winml-cli` 0.5.0) and is **never** invoked by the shipping desktop app. All generative, seq2seq, and diffusion models (`whisper-*`, `phi-genai`, `qwen-*`, `opus-mt`, `madlad`, TTS, `LatentSync`) remain exclusively on Olive / ORT GenAI.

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

Builds `Trackdub.Cli` for `win-arm64`, verifies all non-IL native binaries in the output have PE Machine `0xAA64` (`ARM64`, no stray `0x8664` x64 DLLs), and probes Windows ML providers on Arm64 hosts. The probe passes only when every `-RequiredProvider` (default `qnn`) is reported available; `-ProbeWinMl` on a non-Arm64 host fails rather than passing a static scan.

### 1. Bootstrap `winml-cli` (idempotent)

```powershell
.\tools\winml\Bootstrap-WinmlCliVenv.ps1
```

Creates `%LOCALAPPDATA%\Trackdub\tools\winml-cli-env` using `uv` with a host-native Python 3.11: `cpython-3.11-windows-arm64-none` on Windows on Arm (even from an emulated x64 PowerShell, because emulated x64 Python cannot load ARM64 EP DLLs such as QNN) and `cpython-3.11-windows-x86_64-none` otherwise. On-device QNN runs need the ARM64 interpreter. `-PythonSpec` choices: `cpython-3.11-windows-arm64-none` or `cpython-3.11-windows-x86_64-none` for PyPI `winml-cli` 0.5.0, and `cpython-3.14-windows-arm64-none` or `cpython-3.14-windows-x86_64-none` for unreleased upstream `main` (pass `-WinmlCliSource https://github.com/microsoft/winml-cli -WinmlCliRef main`). Pick the spec matching the host architecture. It installs `winml-cli[audio]`, records the spec in `trackdub-bootstrap.json`, and prints `winml sys --list-device --list-ep`. The other scripts refuse an existing environment whose Python version or architecture does not match that spec.

### 2. Multi-EP Static Compatibility Audit

```powershell
.\tools\winml\Audit-NonGenModels.ps1 -Wave Wave1
```

Runs a local Python `onnx.load` metadata probe (opsets/nodes/inputs/outputs — the audit does not invoke `winml inspect`) plus bounded `winml analyze` across cached non-generative components and emits `build/winml-audit/compatibility-matrix.json` and `.md`. The model cache follows the app: `TRACKDUB_MODEL_CACHE`, then `settings.json` `defaultModelCacheDirectory`, then the storage-root default. Uncached models are reported honestly as `not_downloaded` with the `dotnet run --project src/Trackdub.Cli -- models download <id>` command.

### 3. Stage an `auto-optimize` Run (target hardware)

```powershell
.\tools\winml\Invoke-AutoOptimizeRun.ps1 -ModelId InsightFace/scrfd-500m -TargetEp qnn
```

Verifies the target EP is registered in `winml sys --list-ep`, creates an isolated run folder under `build/winml-autoopt/`, and captures baseline `inspect`, `analyze`, and `perf` artifacts for the `auto-optimize` skill loop.

### 4. Promote Verified Outputs

Once the `auto-optimize` loop has produced and verified a champion, record it so promotion can tell it apart from any other graph in the run folder:

```powershell
.\tools\winml\Confirm-WinmlChampion.ps1 -ArtifactDir build/winml-autoopt/...   # default: champion.onnx
```

This writes `champion_record.json` (model, component, champion path and SHA-256, plus each external-data file and its SHA-256). HF promotion and artifact-backed Olive recipes refuse a champion that does not match it.

- **Stage a portable HF variant** (dry run; uploads only with explicit `-Publish` via `Publish-TrackdubPackVariant.ps1`; blocks `EPContext` ONNX nodes and any `.bin` file that no graph references as external tensor data):
  ```powershell
  .\tools\winml\Promote-WinmlArtifact.ps1 -ModelId onnx-community/silero-vad -ArtifactDir build/winml-autoopt/... -Target HfVariant -ShortName silero-vad -Variant int8
  # Publishing step (uploads the staged variant):
  .\tools\winml\Promote-WinmlArtifact.ps1 -ModelId onnx-community/silero-vad -ArtifactDir build/winml-autoopt/... -Target HfVariant -ShortName silero-vad -Variant int8 -Publish
  ```
  Pass -Variant when the requested precision does not identify one declared variant. -Component names the graph the run optimized (it must match `run_context.json`), and the champion lands in that graph's declared slot; the other required graphs still travel with it. When that graph is a different declared graph from the variant's entry (wav2vec2 `model_fp16.onnx` vs the `performance` entry `model_int8.onnx`), pass -Slot to choose the destination (the entry, or the graph's own slot).
- **Olive recipe** (generates `${MODEL_ROOT}` recipe JSON + manifest `recipe_bindings` snippet):
  ```powershell
  .\tools\winml\Promote-WinmlArtifact.ps1 -ModelId InsightFace/scrfd-500m -ArtifactDir build/winml-autoopt/... -Target OliveRecipe -ExecutionProvider qnn -Precision int8 -CalibrationDataConfig .\scrfd-calibration.json
  ```
  `int8` needs `-CalibrationDataConfig`: a JSON file holding one complete Olive `data_configs` entry (at least `name` and `type`) that points at real calibration inputs. A model repository is not a calibration dataset, so the script never synthesizes one.

## Hardware Validation Policy

- Never flip `qnn`, `openvino`, or `vitisai` into `bundled-models.manifest.json` `supported_providers` or `recipe_bindings` from static `winml analyze` alone.
- Only commit manifest NPU entries after live execution/accuracy/latency verification on target hardware (Snapdragon X for `qnn`, Intel Core Ultra for `openvino`, AMD Ryzen AI for `vitisai`).
- See [qualcomm-qnn-arm64-findings.md](qualcomm-qnn-arm64-findings.md) for live Snapdragon X2 Elite (`X2E88100`) QNN HTP, Adreno DirectML, and Oryon ARM64 CPU measurements, HTP option tuning, and symbolic-dimension findings.
