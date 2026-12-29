using Trackdub.Domain;

namespace Trackdub.Contracts;

public interface ISpeechAudioEnhancementService
{
    Task<SpeechAudioEnhancementResult> EnhanceAsync(
        SpeechAudioEnhancementRequest request,
        CancellationToken cancellationToken);
}

public sealed record SpeechAudioEnhancementRequest(
    string SourceAudioPath,
    string DestinationPath,
    SpeechAudioEnhancementOptions? Options = null);

public sealed record SpeechAudioEnhancementResult(
    string OutputPath,
    double DurationSeconds,
    int SampleRate,
    int ChannelCount,
    long SampleFrames,
    SpeechAudioEnhancementBackend Backend = SpeechAudioEnhancementBackend.Ffmpeg,
    string? BackendProfile = null,
    string? SelectedExecutionProvider = null,
    string? FallbackReason = null);

/// <summary>
/// Options controlling which audio enhancement backend and profile to use.
/// </summary>
public sealed record SpeechAudioEnhancementOptions(
    bool EnableNvidiaAfx,
    NvidiaAfxProfile NvidiaAfxProfile,
    float NvidiaAfxIntensityRatio,
    /// <summary>
    /// Optional far-end reference WAV path required by <see cref="NvidiaAfxProfile.AcousticEchoCancellation"/>.
    /// </summary>
    string? FarEndReferenceAudioPath = null,
    /// <summary>
    /// Preferred ONNX execution provider for the DeepFilterNet backend (for example
    /// TensorRT RTX on Windows NVIDIA or CUDA on Linux). Null keeps the historical
    /// CPU execution. AFX and FFmpeg backends ignore this preference.
    /// </summary>
    ExecutionProviderKind? PreferredExecutionProvider = null,
    /// <summary>
    /// When true, a requested <see cref="PreferredExecutionProvider"/> is a hard
    /// requirement instead of a soft preference that may fall back.
    /// </summary>
    bool RequirePreferredExecutionProvider = false)
{
    /// <summary>
    /// Default options: NVIDIA AFX disabled, noise+reverb profile, full intensity.
    /// </summary>
    public static SpeechAudioEnhancementOptions Default { get; } =
        new(EnableNvidiaAfx: false, NvidiaAfxProfile: NvidiaAfxProfile.NoiseAndReverb, NvidiaAfxIntensityRatio: 1.0f);

    public static SpeechAudioEnhancementOptions FromStudioSettings(StudioSettings settings)
    {
        ArgumentNullException.ThrowIfNull(settings);
        float intensity = settings.NvidiaAfxIntensityRatio;
        if (float.IsNaN(intensity) || float.IsInfinity(intensity))
        {
            intensity = 1.0f;
        }

        intensity = Math.Clamp(intensity, 0f, 1f);
        return new SpeechAudioEnhancementOptions(
            settings.EnableNvidiaAfx,
            settings.NvidiaAfxProfile,
            intensity,
            FarEndReferenceAudioPath: null);
    }
}

/// <summary>
/// Identifies which backend processed the audio enhancement.
/// </summary>
public enum SpeechAudioEnhancementBackend
{
    /// <summary>FFmpeg-based loudness normalisation (always available).</summary>
    Ffmpeg = 0,

    /// <summary>NVIDIA RTXVoice / AFX SDK.</summary>
    NvidiaAfx = 1,

    /// <summary>DeepFilterNet ONNX model.</summary>
    DeepFilterNet = 2,
}
