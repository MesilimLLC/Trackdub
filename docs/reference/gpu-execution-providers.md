# GPU execution providers

How Trackdub selects ONNX Runtime execution providers, what each build can run,
and how to verify GPU execution end to end.

## Builds and provider reach

`Trackdub.Cli`, `Trackdub.Benchmarks`, and `Trackdub.Inference.Onnx` multi-target
on Windows:

| Target framework | Providers that can actually create sessions |
|------------------|---------------------------------------------|
| `net11.0` (portable, every OS) | CPU, **TensorRT RTX** (EP ABI plugin, Windows/Linux NVIDIA) |
| `net11.0-windows10.0.19041.0` | CPU, TensorRT RTX, **DirectML**, Windows ML catalog EPs (**AMDGPU** (promoted Windows AMD route), MIGraphX (deprecated, explicit legacy pin), OpenVINO catalog, QNN, VitisAI) |
| Linux `net11.0` | CPU, native CUDA/TensorRT (system ORT GPU build), and the plugin EPs **TensorRT RTX**, **OpenVINO** and **MIGraphX**, all via [LinML.Catalog](https://github.com/Mesililm-LLC/LinML) |

The portable `net11.0` build compiles the Linux and macOS code paths on every build host and
picks the bootstrapper, device enumerator and native routes with `OperatingSystem.IsLinux()` /
`IsMacOS()` at run time, so the same artifact behaves the same whichever OS built it.

`OnnxRuntimeBuildCapabilities` encodes this per target framework. Provider
discovery consults it, so `trackdub providers list` on the portable build reports
DirectML and the Windows ML catalog EPs as unavailable instead of listing them
as selectable. Requesting an unrunnable provider prints a CLI warning naming the
required target; the request then falls through to the next provider.

### OpenVINO on Linux

`ExecutionProviderKind.OpenVino` on Linux runs on the OpenVINO plugin EP that
`LinML.Catalog` pins, installs, registers and appends — the Linux counterpart to
the Windows ML catalog's OpenVINO EP. Session bootstrap calls
`EnsureReadyAsync` (downloads allowed, bounded at 5 minutes; 15 seconds when only
registering), and the session appends the first NPU, GPU or CPU device the plugin
exposes (only the CPU device in OpenVINO CPU-proxy mode). Discovery never downloads:
it registers an installed plugin and reports OpenVINO available only when it exposes
a usable device. While any OpenVINO device is excluded for a run, the planner treats
OpenVINO as unavailable, because the catalog append cannot be pinned to a device
index.

Installing on Linux uses the same path as the Windows ML catalog EPs:
`OpenVinoCatalogReadinessProbe` reports the `LinMlCatalog` route, the runtime
readiness service offers the install while the plugin is missing or its download
failed, `StarterPackGpuSetupAdvisor` proposes `IntelOpenVino` on Intel hardware, and
`GpuRuntimeInstallOrchestrator` dispatches it to `OpenVinoCatalogEpInstaller`, which
downloads, verifies and registers the pinned plugin through LinML. On Linux these
offer and accept `IntelOpenVino` (only on hardware with an Intel CPU or an Intel
display/NPU PCI device) and `AmdMigraphx` (see below); other runtime kinds stay
Windows-only. The caller obtains Intel license consent first, as on Windows.
Opt-in check: `TRACKDUB_LINML_OPENVINO_INSTALL_E2E=1 dotnet test
tests/Trackdub.Composition.Tests -f net11.0 --filter Installer_end_to_end`. The standalone OpenVINO runtime component
(`libopenvino_c.so`) registers no ORT execution provider and no longer decides
OpenVINO readiness on Linux.

Opt-in end-to-end check on an Intel host:

```bash
TRACKDUB_LINML_OPENVINO_MODEL=/path/to/small-model.onnx \
  dotnet test tests/Trackdub.Inference.Tests -f net11.0 --filter LinuxOpenVinoSessionE2ETests
```

### AMDGPU on Windows (promoted AMD route)

`ExecutionProviderKind.AmdGpu` is the promoted forward AMD route on Windows, delivered as
the `AMDGPUExecutionProvider` catalog EP. It requires Windows 11 24H2 (build 26100+),
Adrenalin 24.12.1+, and Windows ML 2.5.96+. Discovery reports it unavailable until the
catalog EP is installed and registered; install requires explicit `AmdGpuLicenseAccepted`
consent (separate from `AmdRyzenAiLicenseAccepted`), and `AmdGpuCatalogHardwareGate`
classifies OS, AMD-vendor, and driver-version mismatches distinctly. Hardware validation
on Radeon hardware is pending until evidence is recorded. AMDGPU is not in any GenAI
provider family. On Windows AMD hardware the planner orders `AmdGpu` ahead of DirectML;
Windows `MIGraphX` is an explicit legacy pin only (not an automatic candidate).

### MIGraphX on Linux

`ExecutionProviderKind.Migraphx` on Linux runs on AMD's MIGraphX plugin EP
(`onnxruntime-ep-amdgpu`), which LinML builds from a pinned commit, publishes as the
`ep-migraphx-<version>` release and pins by sha256 in `LinML.Catalog`. The host needs
an AMD GPU and ROCm with MIGraphX 2.17 or newer: a loadable `libmigraphx_c.so.3` under
`/opt/rocm/lib` or on the loader path that exports the 2.17 C API (MIGraphX 2.15 ships
the same soname without it). Without either, `LinMlMigraphxCatalog` reports
the provider unsupported and never downloads the plugin; the catalog itself has no
such check. Once registered, the plugin's GPU device is what the existing MIGraphX
session append uses, so sessions need no Linux-specific append code.

An ONNX Runtime build with MIGraphX compiled in (`MIGraphXExecutionProvider` in
`GetAvailableProviders`) still works and takes precedence, reported on the
`NativeRocm` route. Otherwise `MigraphxReadinessProbe` reports the `LinMlCatalog`
route: install is offered while the plugin is missing or its download failed,
`StarterPackGpuSetupAdvisor` proposes `AmdMigraphx` for AMD GPUs, and
`GpuRuntimeInstallOrchestrator` installs it by probing with downloads allowed, then
clears the cached readiness so the next check sees the installed plugin. The caller
obtains AMD license consent first, as on Windows. The Linux device enumerator lists
MIGraphX for an AMD GPU when the ROCm MIGraphX runtime is present. Not yet verified
on AMD hardware; on a host without ROCm, registration fails with
`libmigraphx_c.so.3: cannot open shared object file`, which is why the runtime is
checked first.

Discovery probes MIGraphX whenever an AMD GPU is present, including beside an NVIDIA
card that names the hardware profile. TensorRT and CUDA rank ahead of MIGraphX, so such a
host uses the AMD GPU automatically only where neither NVIDIA route serves the model.

### TensorRT RTX on Linux

`ExecutionProviderKind.TensorRTRtx` on Linux runs on NVIDIA's EP ABI plugin
(`NvTensorRTRTXExecutionProvider`, 0.5.1 cu13, TensorRT-RTX 1.8.1) that `LinML.Catalog`
pins, installs, registers and appends. `LinMlTensorRtRtxBootstrap` implements the same
`ITensorRtRtxProviderBootstrap` the Windows path uses, so readiness reports, the
bootstrapper and the session factory are unchanged. The plugin is vendored under
`~/.local/linml-deps` (the root shared with OpenVINO and MIGraphX), not under
`Providers/trt-rtx`; Windows keeps the manifest bundle.

- **Hardware gate first.** With no loaded NVIDIA driver the catalog is never touched, because
  it would download the plugin on any linux-x64 host and then expose no device.
- **License gate.** The catalog downloads the wheel from PyPI with no license step, so the
  bootstrap allows a download only when `NvidiaTensorRtRtxLicenseAccepted` is set. Without
  it the install reports "NVIDIA TensorRT RTX license not accepted".
- **Headless and container acceptance.** `trackdub providers trt-rtx install --accept-license`
  persists the flag to the studio settings on disk. Set
  `TRACKDUB_ACCEPT_NVIDIA_TENSORRT_RTX_LICENSE=1` (also `true` or `yes`) to accept for one
  process without writing settings, for example `docker run -e
  TRACKDUB_ACCEPT_NVIDIA_TENSORRT_RTX_LICENSE=1 ... providers trt-rtx install`. Only set it
  after reviewing NVIDIA's license terms; the Docker image does not set it. In a container the
  plugin lands under the user's home (`~/.local/linml-deps`, `/home/trackdub` in the image),
  so mount a volume there if it should survive `docker run --rm`.
- **NVIDIA runtime stack is a separate, Windows-only install.**
  `trackdub providers nvidia-runtime status|install [--accept-license]` manages the CUDA
  runtime, cuDNN and TensorRT 10 under `%LOCALAPPDATA%\Trackdub\nvidia-runtime`. It needs a
  CUDA 13 capable driver and refuses on CUDA 12 or when `TRACKDUB_TRT_RTX_CUDA_VARIANT=cu12`
  is forced. Its license flag is `NvidiaRuntimeLicenseAccepted`, separate from the TRT RTX one
  and with no environment-variable form; review the NVIDIA terms at
  <https://docs.nvidia.com/cuda/eula/index.html> first. Concurrent installs of the same
  component wait for each other. See the NVIDIA runtime stack section in
  [reference.md](reference.md).
- **Downloads stay explicit.** Session bootstrap, readiness and doctor pass
  `allowProviderDownloads: false`; `TrtRtxEpInstaller` (Model Manager, `trackdub providers
  trt-rtx install --accept-license`) is the only caller that downloads, and on Linux it skips
  the bundle step and lets the bootstrap do it.
- **A directory you chose still wins.** A valid `StudioSettings.TensorRtRtxPluginDirectory` or
  `TRACKDUB_TRT_RTX_EP_DIR` is registered through `TensorRtRtxPluginService` exactly as
  before, with no download. An invalid one falls through to the catalog. A managed
  `Providers/trt-rtx` bundle of an older version is not a directory you chose: it is ignored
  even when complete. Only the DI-wired app and CLI can read the studio setting, so an
  existing Linux install whose persisted setting points at a complete managed bundle of the
  pinned version keeps using it there. The default-path
  bootstrappers (benchmarks, EP-context compilation, the session factory's fallback
  bootstrapper) no longer discover `Providers/trt-rtx/<version>/cu13/linux-x64` on their own:
  they see the catalog install or the environment variable only.
- **WSL2.** WSL2 has no `/proc/driver/nvidia`; the GPU arrives through `/dev/dxg` and
  `/usr/lib/wsl/lib/libcuda.so.1`, which the NVIDIA check now recognizes. The stock plugin
  registers there but exposes no device (ONNX Runtime reports the GPU on a virtual PCI bus
  that `cudaDeviceGetByPCIBusId` rejects), so `LinMlWsl2TensorRtRtxPlugin` registers LinML's
  patched build first when it is vendored at
  `~/.local/linml-deps/ep-plugins/trt-rtx-wsl2/linml_trt_rtx_ep/` (release
  `ep-trt-rtx-wsl2-0.4.0-wsl2p2`, upstream NVIDIA/TensorRT-RTX-EP-ABI PR #12). It preloads
  the stock plugin's runtime libraries from `ep-plugins/trt-rtx`, because the patched `.so`
  ships none. Trackdub never downloads the patched build: vendor it with LinML's
  `bash scripts/fetch-ep-plugins.sh trt-rtx-wsl2`. ORT accepts one registration per EP name, so
  the first install on WSL2 (which registers the stock plugin, with no device) needs one restart
  before the patched build can take over. Without the patched build the catalog reports
  `NoDevices` (`OrtProviderUnavailable`) with a pointer to that script.

Verified on WSL2 with an RTX 5070: the production factory registers the patched build, ORT
exposes the GPU device, and a small model run through `AppendTensorRtRtxOrFallbackProvider`
returns the expected output. Not verified on bare-metal Linux; the unit tests use a fake catalog.

### CUDA and TensorRT on Linux

CUDA and classic TensorRT are compiled into the loaded ONNX Runtime build, so nothing is
installed. Their readiness now comes from the catalog's built-in providers: ORT must list the
provider and appending it to session options must work, on top of a loaded NVIDIA driver (and
`libnvinfer` for TensorRT). A CPU-only ORT build, or a missing CUDA library, therefore reports
the provider unavailable at discovery and bootstrap instead of passing on the driver alone and
failing at session creation. The catalog caches that result for the life of the process.
TensorRT falls back to CUDA only when CUDA is usable, otherwise to CPU.

### Vulkan (GGML-native runtimes)

Vulkan is not an ONNX Runtime provider here and is not a general automatic backend. It is used only by
engine families that a GGML-native readiness probe reports as ready:

- `sam-audio-vulkan`: SAM-Audio small from a GGUF file, through the C API of
  [audio.cpp](https://github.com/0xShug0/audio.cpp) (`audiocpp.dll` or `libaudiocpp.so`), on Windows and Linux.
- `whisper-cpp`: Whisper Small from the original ggml-whisper `.bin` conversion, through the C API of
  [whisper.cpp](https://github.com/ggml-org/whisper.cpp) (`whisper.dll` or `libwhisper.so`), on Windows and
  Linux. This lane is explicit-only and never becomes an automatic ASR choice.

No other model can be planned on Vulkan. Each lane needs the GPU vendor's normal driver with Vulkan support;
no ROCm install is involved.

The vendor-neutral Vulkan loader/device-numbering code, the audio.cpp binding, the whisper.cpp binding, and
the whisper.cpp engine live in `Trackdub.Inference.Ggml`. The SAM-Audio engine, readiness probe and smoke
tester remain in `Trackdub.Inference.Onnx` and consume the shared core.

#### Shared Vulkan device selection

Trackdub opens a discrete GPU that is not excluded, else an integrated one, and the plan decides between
several. Vulkan numbers GPUs in its own order, so the two lists are matched by adapter LUID on Windows and by
PCI address on Linux, never by index. Vulkan's own GPU type decides what is discrete: the Linux device list
calls every AMD GPU discrete, so the plan can name the integrated one. The result metadata names the GPU used.

A GPU excluded for the current run after a failure is never opened. If the driver reports no identifier, cards
of the same vendor cannot be told apart, and excluding one of them excludes all of them. When no GPU is left,
the lane fails with that reason.

The ggml runtimes leave out GPUs without 16-bit storage and second drivers for one GPU (for example RADV next
to AMDVLK), and Trackdub repeats those rules to get the same numbers. Trackdub deliberately does not reproduce
ggml's last-resort software/virtual-device fallback: with no usable GPU the lane must fail rather than run on a
CPU-emulated Vulkan device. For SAM-Audio, if the numbers still differ, execution stops with a message that names
the lane's device override variable; two cards with the same name are the exception, because a wrong number between
them is not noticed. For Whisper, whisper.cpp exposes only the initialized `Vulkan{index}` backend name, so Trackdub
refuses initialization failures, non-Vulkan backends, and a mismatched index, but cannot compare the physical GPU
name: a numbering mismatch that still selects the expected `Vulkan{index}` is not detected.

`TRACKDUB_AUDIOCPP_DEVICE` and `TRACKDUB_WHISPERCPP_DEVICE` override the planned GPU for their own engine only.
They do not override an exclusion. `GGML_VK_VISIBLE_DEVICES` is honored because ggml honors it, but changing
it changes device numbering for both runtimes; it is not the normal per-lane control.

Both runtimes execute inside the Trackdub process, so a crash in a native library or driver ends the process.
Their memory is not part of the ONNX session pool's accounting.

On Windows, the dynamically linked `-portable` audio.cpp archive cannot be combined with whisper.cpp in one
process. It carries a different unversioned set of ggml DLLs, and Windows resolves those imports by DLL name;
Trackdub refuses whichever runtime starts second rather than let one runtime bind the other's ggml. Use the
normal Vulkan audio.cpp archive when both lanes are needed on an AVX2 CPU. If the CPU requires `-portable`,
combining SAM-Audio Vulkan and whisper.cpp in one Trackdub process is unsupported. The normal audio.cpp
archive statically links ggml.

#### SAM-Audio on audio.cpp

The SAM-Audio lane has not run on Radeon hardware yet, so nothing selects it by itself: Radeon keeps Spleeter.
To use it:

1. Get the audio.cpp Vulkan library archive for your system from the project's releases (built against v0.9.9;
   `audio-v0.9.9-lib-windows-x64-vulkan.zip` or `audio-v0.9.9-lib-ubuntu-x64-vulkan.tar.gz`). Use the
   `-portable` archive on a CPU without AVX2. Trackdub does not download it.
2. Extract it to `audiocpp-vulkan` in Trackdub's component cache, or set `TRACKDUB_AUDIOCPP_DIR` to the folder.
   `trackdub providers list` shows the exact folder and whether Vulkan is ready for this family.
3. Download the model with alias `sam-audio-vulkan` and name that alias as the separation model.

Measured with audio.cpp v0.9.9 on an RTX 5070 (12 GB, Windows, Vulkan), 40 s of audio:

| Window | GPU memory added at peak | Result |
|---|---|---|
| 8 s with 2 s overlap (what Trackdub uses) | 4.5 to 4.8 GB | 0.8 s per window and channel |
| 15 s | 6.0 GB | works |
| 20 s | 6.8 GB | works, separation scores within 0.4 dB of 8 s |
| 30 s (the ONNX lane's window) | needs a 9 GB decoder buffer | out of memory with 8.6 GB free |

Separating the 40 s stereo clip in the pipeline took 17 s, and 64 s the first time. The first window is
slow the first time, most likely while the driver compiles shaders. No figures exist for Radeon.

Naming the model skips the memory check. The manifest asks for 8 GB, which leaves room for what else uses the card.

`SamAudioVulkanNativeTests` repeats the check on a real GPU. It is skipped unless `TRACKDUB_AUDIOCPP_DIR` and
`TRACKDUB_SAM_AUDIO_GGUF_PATH` are set; the separation test also needs `TRACKDUB_SAM_AUDIO_SPEECH_WAV`.

Limits:

- A library built without Vulkan is only found out when separation starts, because the audio.cpp C API cannot
  list its backends.
- Cancelling takes effect after the current 8 s window.
- On Windows the model folder path must fit the system code page; other characters are rejected with a message.
- audio.cpp does not add the output watermark that Meta's code and Trackdub's ONNX lane add.

To make it the automatic choice on Radeon, add `sam-audio-vulkan` to the separation stage's
`AllowedEngineFamilies` in `GgmlEngineFamilyPolicyContributor`, and put it before `spleeter` in that stage's
preferred aliases in `OnnxRuntimeEngineFamilyPolicyContributor`. The order has to be set there: contributors'
alias lists are concatenated with ONNX first, so an alias added only by GGML ranks after `spleeter`. The rules
that keep it off other GPUs, small cards and machines without the library are already in place. Also make
`GgmlRuntimePlanContributor` claim automatic selections, which it does not do today, so that their plans are
not labelled `onnx`.

#### Whisper ASR on whisper.cpp

`whisper-cpp` is a separate, explicit-only ASR lane. Naming the model alias `whisper-cpp` or
`whisper-cpp-small` makes the planner choose the `ggerganov/whisper.cpp-small` manifest entry and the GGML
backend. If the native runtime, Vulkan device, model file, or smoke test is not usable, that explicit request
fails with the setup reason. It does not fall through to `whisper-onnx`, `whisper-genai`, or any other ASR
family. Requests that do not name the alias are unaffected.

The lane is Vulkan-only; there is no whisper.cpp CPU fallback in Trackdub. It has no hardware quality or
performance figures yet, so treat it as a hardware-validation lane rather than a recommended production ASR
lane.

The model is the unmodified `ggml-small.bin` conversion of Whisper Small from
<https://huggingface.co/ggerganov/whisper.cpp>, not a GGUF file. Trackdub downloads it through the normal
model manager path from pinned revision `5359861c739e955e79d9a303bcbc70fb988958b1` and verifies the file's
SHA-256 (`1be3a9b2063867b937e64e2ec7483364a79917e157fa98c5d94b5c1fffea987b`; 487,601,967 bytes).

whisper.cpp publishes no prebuilt Vulkan library archive for this lane, so the native library is a manual,
user-owned build. Trackdub does not download it:

```bash
git clone --depth 1 --branch v1.9.6 https://github.com/ggml-org/whisper.cpp.git
git -C whisper.cpp checkout 96ec4d9823e9d0211944172da35f9f29134af990
cmake -S whisper.cpp -B whisper.cpp/build \
  -DBUILD_SHARED_LIBS=ON -DGGML_VULKAN=ON -DGGML_BACKEND_DL=OFF \
  -DWHISPER_BUILD_TESTS=OFF -DWHISPER_BUILD_EXAMPLES=OFF -DWHISPER_BUILD_SERVER=OFF \
  -DWHISPER_BUILD_IS_DEV=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build whisper.cpp/build --config Release --target whisper
```

On Windows use the equivalent PowerShell line continuations. The checkout line pins the v1.9.6 source commit;
`git -C whisper.cpp rev-parse HEAD` must print it before building. The build machine needs CMake, a C/C++
compiler, and the Vulkan SDK (including the shader compiler). On Windows the machine running the library also
needs the Visual C++ 2015-2022 redistributable when the library is built with current Visual Studio.

Copy the shared-library output into one flat folder. The required files are `whisper.dll` plus the `ggml*.dll`
companion libraries on Windows, or `libwhisper.so*` plus the `libggml*.so*` companion libraries on Linux
(normally under `build/bin/Release` or `build/bin`). Copying only the whisper library is not enough: on both
operating systems ggml is split into `ggml`, `ggml-base`, `ggml-cpu`, and `ggml-vulkan` libraries; on
Linux some companion libraries have versioned sonames. Then either copy the folder into `whispercpp-vulkan`
in Trackdub's component cache or set `TRACKDUB_WHISPERCPP_DIR` to it. `trackdub providers list` shows the
exact folder and whether Vulkan is ready for this family.

The library version must be exactly `1.9.6`; build with `-DWHISPER_BUILD_IS_DEV=OFF` as shown. Any older,
newer, or development-version build is rejected because a development string cannot identify the exact source
revision, and Trackdub binds the fixed whisper.cpp v1.9.6 C structs and function signatures directly.

The first model open proves that the installed build has a usable Vulkan backend. A whisper.cpp build without
Vulkan, or one whose Vulkan backend cannot initialize the selected device, fails instead of silently running
the model on CPU. The smoke test then loads the planned model on the planned device and transcribes a short
probe clip. That is selected-device execution evidence only: the whisper.cpp C API does not attest per-operator
GPU kernel placement, so Trackdub does not report verified GPU acceleration.

`WhisperCppVulkanNativeTests` repeats the check on a real GPU. It is skipped unless `TRACKDUB_WHISPERCPP_DIR`
and `TRACKDUB_WHISPERCPP_MODEL_PATH` are set; the speech-transcription test also needs
`TRACKDUB_WHISPERCPP_SPEECH_WAV`, a clean 16-bit PCM WAV whose first seconds contain speech.

Limits:

- The in-process crash and memory-accounting limits listed above apply.
- Vulkan support is wired only on Windows and Linux.
- Word timings are interpolated inside whisper.cpp segment spans; token confidences are averaged. They are not forced alignment.
- With automatic language detection, whisper.cpp detects language independently for each submitted speech region.
  Pin the source language when validating consistent multilingual behavior. A pinned language must be one whisper.cpp
  supports; unsupported values fail rather than silently falling back to auto-detection.
- Cancellation uses whisper.cpp's abort hook, but the current native call can still take time to notice it.
- A planning or native-runtime failure is terminal. The application-level empty-transcript rescue is separate: if the lane runs but returns no segments (for example every speech region has zero length), the pipeline can still record the empty result and retry once with the fallback `qwen3-asr-0.6b` model. A valid speech region that whisper.cpp transcribes as blank still yields one empty placeholder segment, which does not trigger that retry or the `ASR_EMPTY_RESULT` warning.
- `TRACKDUB_WHISPERCPP_DEVICE` affects this lane only and does not bypass device exclusion.

## Provider order

On Windows with an NVIDIA GPU the effective preference chain is:

```text
TensorRT RTX (EP ABI plugin) → DirectML → CPU
```

More precisely, `Milestone5PlanningPolicy.OnnxProvidersThisMilestone` orders
all ONNX Runtime providers (`TensorRTRtx → AmdGpu → OpenVinoCatalog → Qnn → VitisAi →
TensorRt → Cuda → Migraphx → OpenVino → CoreMl → DirectMl → Dnnl → Cpu`), and each stage intersects
that with its own allow-list. The planner picks the first provider that is
discovered **and** passes the per-model smoke test; smoke failure falls through
to the next provider. Provider registration alone never counts as readiness.

## CLI controls

| Flag | Behavior |
|------|----------|
| `--prefer-gpu` | Soft preference: vendor EP first (Windows NVIDIA → trt-rtx, AMD → amdgpu, Intel → openvino-catalog), then DirectML, then CPU. GPU vendor detection is Windows-only; on Linux pin the provider with `--execution-provider`. |
| `--require-gpu` | Same resolution but hard-requires the preferred EP where the stage allows it. |
| `--execution-provider <kind>` | Soft pin to a specific provider. On Windows, `cuda` selects native CUDA for families hosted by the inference worker and `trt-rtx` selects TensorRT RTX. Use `tensorrt` on Linux for classic TensorRT. Legacy SDK and starter-pack CUDA preferences retain their platform mapping. |
| `--require-execution-provider` | Hard pin: no fallthrough when the stage allows the provider. |

## Engine-family exclusions

Some engine families can never see TensorRT providers because the combination is
broken at the native level, including failures that **kill the host process**
rather than throwing a catchable error. `StageRuntimeRequirementsCatalog` encodes
these as `AllowedProvidersByEngineFamily` overrides:

| Stage | Family | Reason |
|-------|--------|--------|
| VAD | every VAD model (stage-level rule, not a family override) | Both TensorRT providers excluded: silero-vad's `If`/else subgraph fails TensorRT engine building |
| ASR | `qwen3-asr` | Classic TensorRT excluded (terminated the host on retest); DirectML preferred, TensorRT RTX later in the list |
| ASR | `whisper-genai` | ORT GenAI `NvTensorRtRtx` can terminate the process |
| Translation | `opus-mt` | InferenceSession ctor stack overflow under TRT RTX |
| Translation | `madlad` | Not excluded: TRT RTX first (the `trt-fp16` variant), then CPU, then DirectML |
| Translation | `phi-genai` | Same GenAI crash class as `whisper-genai` |
| TextRefinement | `qwen-instruct`, `phi-genai` | Same GenAI crash class (observed on Qwen2.5-1.5B) |
| TTS | `kokoro` | CUDA or CPU only: DirectML fails the decoder `ConvTranspose`, TensorRT RTX cannot infer duration-dependent shapes. On Windows CUDA runs in the inference worker (ADR-0017) |
| TTS | `chatterbox`, `qwen3-tts` | Contrib ops / graphs TRT RTX cannot import |
| LipSynthesis | `latentsync-diffusion` | `MultiHeadAttention` TRT RTX cannot import |
| OverlapRescue | `sepformer` | Not excluded. On Windows automatic planning tries TensorRT RTX first, with a fixed `mix:1x64000` input [qualified on an RTX 5070](../audits/windows-trt-rtx-bundled-repair-2026-12-23.md). Elsewhere both TensorRT providers rank after DirectML's place in the order, so CUDA, where available, comes first |
| TTS | `cosyvoice` | Not excluded: CUDA (in the inference worker on Windows) and DirectML rank ahead of both TensorRT providers; other routes keep their order |
| Separation | `sam-audio` | CUDA or CPU only (verified providers). Automatic planning keeps it only on NVIDIA GPUs with at least 6144 MB dedicated VRAM, otherwise it selects Spleeter. Not worker-hosted: with default settings Windows automatic planning executes CPU; with `AllowNativeCudaTensorRtOnWindows` enabled and cuDNN 9 available, in-process CUDA can be selected |
| Separation | `sam-audio-vulkan` | Vulkan only (audio.cpp, not ONNX Runtime); used only when a request names it |
| Translation | `qwen-genai` | GenAI exclusions as above; on Windows CUDA runs in the inference worker (ADR-0017) |

MADLAD-400 3B runs on TRT RTX through its `trt-fp16` variant (the mixed fp16/fp32 export, the
only variant listing `trt-rtx`). TRT RTX compiles kernels for every new input shape, so the engine
pads encoder and decoder inputs to length buckets (16/32/64/128/256/512), re-runs the decoder prefix
each step, and reads the logits at the last real position; the sessions replay a CUDA graph per
bucket. On an RTX 5070 a warm one-segment clip translates in ~2.1 s versus ~7.9 s for the int4
KV-cache decoder on CPU, with output matching unpadded fp16 decoding. The sessions hold ~8 GB of
VRAM, and a failed TRT RTX session falls back to CPU unless the provider was hard-pinned.

CosyVoice is deliberately **not** excluded. Automatic planning tries CUDA first where it is
available (on Windows, through the inference worker, ADR-0017), then DirectML, and TensorRT RTX only
after both, because the TensorRT RTX bundle smoke ended on CPU after minutes of engine building.
When TRT RTX is tried (an explicit pin, or a host with no earlier provider), two guards isolate per-graph failures — the per-graph
`TrtRtxUnsupportedOpScanner` skips graphs with unsupported contrib ops before any
session is built, and session-init fallback retries DirectML then CPU on TRT init
errors (disabled on hard-pin routes, where the TTS smoke instead proves every
CosyVoice graph up front).

Because a fatal crash cannot be caught and reported as a smoke failure, the
smoke tester also **refuses** the combinations outright before touching native
code: `ThrowIfGenAiTensorRtProvider` refuses ORT GenAI model loads on TensorRT, TensorRT RTX,
DirectML, AMDGPU, and MIGraphX (on every OS; the name predates the non-TensorRT refusals),
and `ThrowIfFatalTensorRtFamily` refuses the `qwen3-asr` export on classic TensorRT.
The smoke sweep bypasses stage allow-lists by design, so these guards live at the point of danger;
affected targets report `FAIL` in
`trackdub providers trt-rtx smoke` rather than attempting the load.

## Verifying GPU execution

```powershell
# Readiness probe (no session):
trackdub providers trt-rtx status

# Honest per-provider availability for the current build:
trackdub providers list

# Planner-style smoke across cached bundled models (incremental PASS/FAIL/SKIP
# lines; results are emitted per target so a mid-catalog crash loses nothing):
trackdub providers trt-rtx smoke
```

For real pipeline evidence, run a stage and check the logged selected provider,
not the readiness output. Registration ≠ model loaded ≠ ran ≠ succeeded.

## Resident serving (`trackdub serve`)

Each new process pays EP bootstrap, the model content hash and session/engine
construction again. `trackdub serve` pays them once and keeps the models pinned in
the session pool, then answers JSON-lines inference requests on stdin/stdout. The
command help (`trackdub serve --help`) documents the protocol.

```powershell
trackdub serve --model encoder=models\encoder.onnx --execution-provider trt-rtx `
  --warmup-inputs encoder=warmup.json
```

- Any provider works. `--execution-provider` picks it for the `--model` list, and
  `auto` takes the first discovered provider in the order above. A `load` request
  can add more models on other providers at runtime.
- With `--require-execution-provider`, a provider that cannot load the model fails
  with `provider-unavailable`. Otherwise it falls back to CPU, and the fallback
  shows in the `fallbackChain` of `health` and in the stderr diagnostics.
- Sessions open through the same factory as pipeline stages. EP-context artifacts,
  the TensorRT RTX runtime cache and pool admission budgets therefore all apply.
- Each model gets a warmup run before serving. `--warmup-inputs` is fail-fast.
  Without it, the server runs zero tensors (dynamic dims = 1) and only warns on
  failure; `--no-warmup` skips this.
- A failed run marks the model poisoned. The next request evicts the session and
  reopens it.
- `--ecoqos` opts the serve process into Windows EcoQoS at startup (see the
  efficiency knobs below); `health` reports the verified state as `ecoQos`.

## Efficiency knobs

Windows ML efficiency guidance maps onto three opt-in mechanisms:

| Knob | Scope | Effect |
| --- | --- | --- |
| Windows ML device policy `max-efficiency` / `min-overall-power` / `min-power` | Session device selection **and** NPU workload hint | Selects efficiency-oriented devices and, for NPU catalog sessions (QNN / VitisAI / OpenVINO), sets `ep.dynamic.workload_type=Efficient` through ONNX Runtime (`SetEpDynamicOptions`). Outcomes are logged; the mode is never silently claimed. |
| `TRACKDUB_ECOQOS=1` | Inference worker process (inherited from host env) | Opts the out-of-process worker into Windows EcoQoS power throttling (CPU efficiency scheduling). Background/batch usage; leave off for latency-critical runs. |
| `TRACKDUB_DISABLE_CPU_MEM_ARENA=1` | Sessions created by the session factory | Disables the CPU memory arena on the factory's session options (system allocator instead of the ORT arena): lower peak memory, throughput cost. Deployment opt-in for memory-constrained hosts. Not process-wide: a few non-factory sessions build their own options (e.g. Qwen3TTS's language model) and are unaffected. |

Quantized model variants (int8 / int4 / fp16) are selected per stage by the runtime planner
already; see "Provider order". A `trackdub serve` process can additionally opt in with
`--ecoqos`.

### Choosing a variant explicitly: `run pipeline --variant`

`trackdub run pipeline --variant <stage>:<variant>` (repeatable) pins a model variant for one stage,
for example `--variant translation:trt-fp16`. It works with and without `--preset`:

- Without a preset, the pin applies to that stage and every other stage keeps the planner's choice.
- With a preset (`poc-server-v1`, `poc-server-quality-v1`, `poc-server-zh-v1`), the pin overrides the
  preset's variant for that stage only; the preset's other variants and its provider pins stay.
- `<stage>` is one of `vad`, `asr`, `diarization`, `translation`, `tts`, `separation`, `audio-preparation`,
  `speech-enhancement`, `overlap-rescue`, `text-refinement-asr`, `lip-sync`, `lip-synthesis`. A malformed token or an
  unsupported stage exits with an argument error before any model loads.
- `<variant>` is the variant alias from `bundled-models.manifest.json` (`trackdub models status` shows what is
  installed). The variant must be installed for the selected model; seed it first with
  `trackdub models download <model-id> --variant <variant>`.
- If the variant exists but its files are missing from the model cache, the stage fails with a cache error
  (for example `Machine-local cache does not contain 'trt_rtx_mixed_fp16_fp32\encoder_model.onnx'`). An alias
  that matches no variant of the chosen model is ignored: the planner keeps its default choice and reports no
  error, so confirm the model and variant actually used in the run output.
- Variants are not provider pins. Combine with `--execution-provider` / `--require-execution-provider` when the
  variant only works on one provider (for instance MADLAD `trt-fp16` on TensorRT or TensorRT-RTX).

```bash
trackdub run pipeline --media in.mp4 --source-language es --target-language en   --execution-provider tensorrt --require-execution-provider   --variant translation:trt-fp16
```

## References

- [tensorrt-rtx-ep-abi-plugin.md](tensorrt-rtx-ep-abi-plugin.md): plugin bundle, install, license, smoke
- [windows-ml-stage-provider-matrix.md](windows-ml-stage-provider-matrix.md): per-stage allow-lists and smoke history
- [ADR-0002](../decisions/ADR-0002-windows-ml-provider-strategy.md): provider strategy

### AMD GPU hardware evidence probe on Windows

`amdgpu` names the Windows ML catalog's `AMDGPUExecutionProvider`; it does not
alias `migraphx` or `rocm`. On Linux, keep using `migraphx` for the existing
MIGraphX/ROCm routes. On Windows, AMDGPU is the promoted forward AMD route
(see "AMDGPU on Windows (promoted AMD route)" above):
discovery reports it via the catalog probe, the planner orders it ahead of
DirectML on AMD hardware, and it is included in non-GenAI stage allow-lists.
Bundled GenAI exports are excluded from AMDGPU. Hardware validation on Radeon
hardware is pending until evidence is recorded; install requires explicit
`AmdGpuLicenseAccepted` consent.

Use the Windows build on Windows 11 24H2 or later with a supported AMD GPU and
driver. See [Microsoft's AMD GPU catalog requirements](https://learn.microsoft.com/windows/ai/new-windows-ml/supported-execution-providers#amd-gpu-amd).
Install goes through the Windows ML catalog (Microsoft Store for Windows ML
2.5.96+); `Trackdub.GenAiProbe`-style explicit device selection is not required
for the promoted route.

To collect hardware evidence from this checkout, run the opt-in FP32 MatMul
probe. Review [AMD's license terms](https://learn.microsoft.com/windows/ai/new-windows-ml/third-party-notices)
before setting the acceptance flag; omit
that flag to require an already-installed catalog provider.

```powershell
$env:TRACKDUB_AMDGPU_EVIDENCE_DIR = Join-Path (Get-Location) 'artifacts/amdgpu'
$env:TRACKDUB_AMDGPU_ACCEPT_LICENSE = '1' # Only after reviewing and accepting AMD's terms
Get-ComputerInfo -Property WindowsProductName,OsBuildNumber
Get-CimInstance Win32_VideoController | Select-Object Name,DriverVersion
dotnet test --project tests/Trackdub.Inference.Onnx.Tests -f net11.0-windows10.0.19041.0 --filter-method '*MatMulExecutesOnHardPinnedAmdGpu*'
```

Preserve the ORT JSON profile and the OS, adapter, driver, and commit identity.
The probe requires correct output with CPU fallback disabled and at least one
profiled node attributed to `AMDGPUExecutionProvider`. This proves the test
graph ran on the EP; it does not certify a dubbing stage or GenAI model.
