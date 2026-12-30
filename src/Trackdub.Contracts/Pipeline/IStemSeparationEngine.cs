namespace Trackdub.Contracts.Pipeline;

public interface IStemSeparationEngine
{
    Task<StemSeparationResult> SeparateAsync(
        StemSeparationRequest request,
        IProgress<StemSeparationProgress>? progress,
        CancellationToken cancellationToken);
}

public sealed record StemSeparationRequest(
    string SourceAudioPath,
    string VocalsOutputPath,
    string AmbianceOutputPath,
    string? PreferredModelAlias = null,
    IReadOnlyDictionary<string, string>? Metadata = null,
    string? MusicOutputPath = null,
    string? SoundEffectsOutputPath = null,
    IReadOnlyDictionary<string, string>? RawStemOutputPaths = null,
    string? PreferredExecutionProvider = null,
    bool RequirePreferredExecutionProvider = false,
    string? PreferredModelVariantAlias = null,
    StemSeparationPrompt? Prompt = null,
    bool RequireVerifiedModelIntegrity = false);

/// <summary>Optional conditioning for a model that supports target prompts.</summary>
public sealed record StemSeparationPrompt(string? Text = null, StemSeparationVideoPrompt? Video = null,
    StemSeparationTemporalPrompt? Temporal = null);

public enum StemSeparationAnchorKind { Include, Exclude }

/// <summary>A half-open span on the exact resampled mono 48 kHz model-input clock.</summary>
public sealed record StemSeparationAnchor(long StartSample48Khz, long EndSample48Khz, StemSeparationAnchorKind Kind);

/// <summary>SourceAudioSha256 identifies the audio file before deterministic mono mixing and
/// resampling. SampleCount48Khz identifies the resulting complete model-input timeline.</summary>
public sealed record StemSeparationTemporalPrompt(string SourceAudioSha256, long SampleCount48Khz,
    IReadOnlyList<StemSeparationAnchor> Spans, Guid? VisualMapRevisionId = null);

/// <summary>Timestamped, masked source frames aligned to the extracted audio's time origin.</summary>
public sealed record StemSeparationVideoPrompt(IReadOnlyList<StemSeparationVideoFrame> Frames);

/// <summary>The timestamp and path to a masked frame in normalized 336 × 336 CHW float32 RGB format.</summary>
public sealed record StemSeparationVideoFrame(double TimestampSeconds, string PixelsPath);

public sealed partial record StemSeparationResult(
    double DurationSeconds,
    int SampleRate,
    int ChannelCount,
    IReadOnlyDictionary<string, string>? Metadata = null);

public sealed record StemSeparationProgress(
    int CompletedChunks,
    int TotalChunks,
    double ChunkStartSeconds,
    double ChunkEndSeconds,
    bool IsFinalizing = false,
    bool IsPersistingArtifacts = false)
{
    public double PercentComplete => TotalChunks <= 0
        ? 0d
        : Math.Clamp(CompletedChunks / (double)TotalChunks, 0d, 1d);
}
