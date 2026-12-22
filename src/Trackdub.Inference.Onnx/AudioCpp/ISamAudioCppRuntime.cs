namespace Trackdub.Inference.Onnx.AudioCpp;

/// <summary>Opens SAM-Audio on audio.cpp's Vulkan backend. The seam that lets tests run without the native library.</summary>
internal interface ISamAudioCppRuntime
{
    /// <summary>Loads the GGUF at <paramref name="modelPath"/> onto the GPU. Throws when it did not land on Vulkan.</summary>
    ISamAudioCppSession Open(string modelPath);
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
