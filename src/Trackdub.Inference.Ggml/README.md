# Trackdub.Inference.Ggml

GGML-family native inference backends for Trackdub. This project holds the vendor-neutral
GGML/Vulkan interop core and the engines that bind GGML runtimes such as audio.cpp and
whisper.cpp.

## Current scope

- `Vulkan/VulkanDevices.cs` — enumerates Vulkan devices through the system loader and reproduces
  ggml's device numbering (`GGML_VK_VISIBLE_DEVICES`, 16-bit-storage filtering, duplicate-driver
  ranking, and LUID/PCI matching against the domain device list), except that software/virtual fallback
  devices deliberately do not count as GPUs.
- `AudioCpp/AudioCppNative.cs` and `AudioCpp/AudioCppLibraryLocator.cs` — the versioned C-API
  binding and library locator for [audio.cpp](https://github.com/0xShug0/audio.cpp), the ggml-based
  runtime used by the SAM-Audio Vulkan lane.
- `Whisper/` — the exact-version binding, library locator, runtime session, engine adapter,
  provider-policy contribution, readiness probe, and smoke tester for
  [whisper.cpp](https://github.com/ggml-org/whisper.cpp) on Vulkan.

The audio.cpp lane lives here too: `AudioCpp/` (runtime, Vulkan host, readiness probe and smoke
tester) and `SamAudio/` (the Vulkan separator and engine). The parts it shares with the ONNX lane
(engine base class, separator contracts, windowing, stem outputs) are in
`Trackdub.Inference/SamAudio`, and the WAV and resampling helpers are in `Trackdub.Inference/Audio`.
`GgmlVulkanAvailabilityProvider` merges the two runtimes' readiness behind the neutral
`IVulkanAvailabilityProvider`, which ONNX discovery consumes.

The whisper.cpp ASR engine is registered from this project for explicit model selection only; it is
not part of automatic ASR planning. SAM-Audio Vulkan's provider and engine-family policy rules are
declared here too, and it likewise runs only when a request names it. `GgmlRuntimePlanContributor` labels
both lanes' plans with the `ggml` backend.

## Native libraries

Trackdub does not download either GGML-native library. Install each Vulkan build manually.

### audio.cpp

- extract the release archive into the `audiocpp-vulkan` folder of Trackdub's component cache, or
- set `TRACKDUB_AUDIOCPP_DIR` to the folder containing `audiocpp.dll` / `libaudiocpp.so`.

`TRACKDUB_AUDIOCPP_DEVICE` overrides the planned Vulkan device number for SAM-Audio.

### whisper.cpp

Build whisper.cpp v1.9.6 with Vulkan enabled and `-DWHISPER_BUILD_IS_DEV=OFF`, copy
`whisper.dll` / `libwhisper.so` and every required `ggml*` companion library into one folder, then either:

- copy that folder into the `whispercpp-vulkan` folder of Trackdub's component cache, or
- set `TRACKDUB_WHISPERCPP_DIR` to it.

`TRACKDUB_WHISPERCPP_DEVICE` overrides the planned Vulkan device number for ASR. The exact build
layout and troubleshooting behavior are documented in `docs/reference/gpu-execution-providers.md`.
