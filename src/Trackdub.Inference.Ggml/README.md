# Trackdub.Inference.Ggml

GGML-family native inference backends for Trackdub. This project holds the vendor-neutral
GGML/Vulkan interop core and will host engines that bind GGML runtimes such as whisper.cpp and
llama.cpp.

## Current scope

- `Vulkan/VulkanDevices.cs` — enumerates Vulkan devices through the system loader and reproduces
  ggml's device numbering (`GGML_VK_VISIBLE_DEVICES`, 16-bit-storage filtering, duplicate-driver
  ranking, and LUID/PCI matching against the domain device list).
- `AudioCpp/AudioCppNative.cs` and `AudioCpp/AudioCppLibraryLocator.cs` — the versioned C-API
  binding and library locator for [audio.cpp](https://github.com/0xShug0/audio.cpp), the ggml-based
  runtime used by the SAM-Audio Vulkan lane.

The SAM-Audio engine, its readiness probe and its smoke tester remain in
`Trackdub.Inference.Onnx` (`AudioCpp/` and `SamAudio/SamAudioVulkan*`) and consume this core through
a project reference. No engine is registered from this project yet.

## Native library

Trackdub does not download the audio.cpp library. Install the Vulkan build manually:

- extract the release archive into the `audiocpp-vulkan` folder of Trackdub's component cache, or
- set `TRACKDUB_AUDIOCPP_DIR` to the folder containing `audiocpp.dll` / `libaudiocpp.so`.

`TRACKDUB_AUDIOCPP_DEVICE` overrides the planned Vulkan device number. See
`docs/reference/gpu-execution-providers.md` for the full device-selection and troubleshooting
behavior.
