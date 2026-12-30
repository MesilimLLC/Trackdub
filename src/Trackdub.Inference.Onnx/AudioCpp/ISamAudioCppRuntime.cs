using Trackdub.Inference.Ggml.Vulkan;

namespace Trackdub.Inference.Onnx.AudioCpp;

/// <summary>Opens SAM-Audio on audio.cpp's Vulkan backend.</summary>
internal interface ISamAudioCppRuntime
{
    /// <summary>
    /// Loads the GGUF at <paramref name="modelPath"/> onto the GPU with <paramref name="plannedDeviceIndex"/>, or onto the
    /// first usable discrete GPU when that one is not visible to Vulkan. Never opens a GPU excluded for the current run.
    /// When <paramref name="strictAdmission"/> is true, device overrides that select a different GPU than the planned one
    /// are rejected to preserve the strict VRAM admission floor.
    /// </summary>
    Task<ISamAudioCppSession> OpenAsync(string modelPath, int? plannedDeviceIndex, bool strictAdmission, CancellationToken cancellationToken);
}

/// <summary>The native side: the Vulkan loader and the audio.cpp library. The seam that lets tests run without either.</summary>
internal interface IAudioCppVulkanHost
{
    IReadOnlyList<VulkanDevice> Devices();

    /// <summary>Throws when the model did not land on <paramref name="device"/>.</summary>
    ISamAudioCppSession Open(string modelPath, VulkanDeviceChoice device);
}

internal interface ISamAudioCppSession : IDisposable
{
    /// <summary>The GPU the session runs on, as the driver names it.</summary>
    string DeviceDescription { get; }

    string LibraryVersion { get; }

    /// <summary>
    /// Separates one mono 48 kHz window into what the prompt describes and everything else. Both outputs may be longer
    /// than the input, because the codec pads it to whole latent frames.
    /// </summary>
    SamAudioCppStems Separate(float[] samples, SamAudioCppSettings settings);
}

internal sealed record SamAudioCppSettings(string Prompt, int Seed, int Steps);

internal sealed record SamAudioCppStems(float[] Target, float[] Residual);
