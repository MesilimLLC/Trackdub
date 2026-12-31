using Trackdub.Contracts;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain.Media;

namespace Trackdub.Application.Transcripts;

/// <summary>Evidence required only by explicit source-clock review operations.</summary>
public static class ExplicitOverlapEvidence
{
    // Encoders may round the decoded tail to a packet boundary; this tolerance never permits a
    // shifted start or an extraction that extends beyond the actual audio coverage.
    private const double TailToleranceSeconds = 0.05;

    public static ProjectArtifact ResolveOriginalMix(TranscriptProjectState state, MediaAsset media,
        double startSeconds, double endSeconds)
    {
        if (!media.HasAudio || state.ProjectState.SourceReference is not { } reference ||
            !string.Equals(reference.Fingerprint.Sha256, media.FingerprintSha256, StringComparison.OrdinalIgnoreCase) ||
            reference.Fingerprint.SizeBytes != media.SourceSizeBytes || reference.Probe.AudioStreams is not [var stream] ||
            !double.IsFinite(stream.DurationSeconds) || stream.DurationSeconds <= 0 ||
            stream.EndSeconds is not double streamEnd || !double.IsFinite(streamEnd) || stream.SampleRate <= 0 ||
            Math.Abs(streamEnd - stream.DurationSeconds) > 1d / stream.SampleRate)
            throw new InvalidDataException("Explicit overlap requires one verified zero-origin original audio stream.");

        var normalized = state.ProjectState.Artifacts.Where(a => a.Kind == ArtifactKind.NormalizedAudio &&
            a.MediaAssetId == media.Id && a.ProjectId == media.ProjectId).OrderByDescending(a => a.CreatedAtUtc).FirstOrDefault()
            ?? throw new InvalidOperationException("The original normalized mix is unavailable.");
        if (normalized.SampleRate != 48000 || normalized.ChannelCount is not (1 or 2) ||
            normalized.DurationSeconds is not double duration || !double.IsFinite(duration) ||
            Math.Abs(duration - stream.DurationSeconds) > TailToleranceSeconds || !double.IsFinite(startSeconds) ||
            !double.IsFinite(endSeconds) || startSeconds < 0 || endSeconds <= startSeconds ||
            endSeconds > Math.Min(streamEnd, duration) || endSeconds > media.DurationSeconds)
            throw new InvalidDataException("The requested range is outside the verified normalized source clock.");
        return normalized;
    }

    public static async Task VerifyAsync(MediaAsset media, ProjectArtifact audio, IArtifactStore store,
        IFileFingerprintService fingerprints, CancellationToken token)
    {
        await VerifyFileAsync(media.SourceFilePath, media.FingerprintSha256, media.SourceSizeBytes, fingerprints, token).ConfigureAwait(false);
        await VerifyFileAsync(store.GetPath(audio.RelativePath), audio.Sha256, audio.SizeBytes, fingerprints, token).ConfigureAwait(false);
    }

    private static async Task VerifyFileAsync(string path, string expected, long size, IFileFingerprintService fingerprints, CancellationToken token)
    {
        if (expected is not { Length: 64 } || !expected.All(char.IsAsciiHexDigit) || size <= 0)
            throw new InvalidDataException("Explicit overlap source has no valid pinned fingerprint.");
        fingerprints.Invalidate(path);
        var actual = await fingerprints.ComputeAsync(path, token).ConfigureAwait(false);
        if (actual.SizeBytes != size || !string.Equals(actual.Sha256, expected, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Explicit overlap source bytes changed after ingest or normalization.");
    }

    public static void VerifyClip(ProjectArtifact audio, AudioClipExtractionResult clip, double startSeconds, double endSeconds)
    {
        if (clip.SampleRate != audio.SampleRate || clip.ChannelCount != audio.ChannelCount ||
            clip.SampleRate <= 0 || !double.IsFinite(clip.DurationSeconds) || clip.DurationSeconds <= 0)
            throw new InvalidDataException("Explicit overlap clip sample clock differs from the original normalized mix.");
        long expected = checked((long)Math.Ceiling(endSeconds * clip.SampleRate) - (long)Math.Floor(startSeconds * clip.SampleRate));
        if (Math.Abs((clip.DurationSeconds * clip.SampleRate) - expected) > 1e-5)
            throw new InvalidDataException("Explicit overlap clip does not cover the complete requested source interval.");
    }
}
