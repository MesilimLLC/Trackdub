using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.SemanticPrompts;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Application.SemanticPrompts;

public sealed record SemanticTrackerPixelBox(double Left, double Top, double Right, double Bottom);

/// <summary>Keep this lease alive throughout separation. The frame files are temporary.</summary>
public sealed class SemanticSamPromptLease : IAsyncDisposable
{
    private IVisualConditioningFrameLease? lease;
    private readonly StemSeparationPrompt prompt;

    internal SemanticSamPromptLease(IVisualConditioningFrameLease lease, StemSeparationPrompt prompt)
    {
        this.lease = lease;
        this.prompt = prompt;
    }

    public StemSeparationPrompt Prompt => lease is not null
        ? prompt : throw new ObjectDisposedException(nameof(SemanticSamPromptLease));

    public IReadOnlyList<StagedVisualConditioningFrame> Frames => lease?.Frames
        ?? throw new ObjectDisposedException(nameof(SemanticSamPromptLease));

    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref lease, null) is { } owned)
        {
            await owned.DisposeAsync().ConfigureAwait(false);
        }
    }
}

/// <summary>Bridges semantic proposals into existing tracking and separation contracts.
/// The caller owns the reviewed seed-to-track association and must keep the verified model lease alive.
/// This service cannot confirm a speaker, create missing visual artifacts or authorize video repair.</summary>
public sealed class SemanticSamPromptService(IVisualConditioningFrameStager stager)
{
    /// <summary>Fuse positive CED sound proposals with the exact Florence frame; no speaker is confirmed.</summary>
    public SemanticScenePromptPlan PlanFromAudioEvents(AudioEventTaggingEvidence audio, VisualInterval derivativeRange,
        string expectedAudioHash, VisualSemanticEvidence visual) =>
        SemanticAudioEventHandoff.PlanAtFrame(audio, derivativeRange, expectedAudioHash, visual);

    /// <summary>Build a suggested target descriptor from a selected crop and source-aligned sound evidence.</summary>
    public SemanticTargetDescription DescribeFromAudioEvents(AudioEventTaggingEvidence audio, VisualInterval derivativeRange,
        string expectedAudioHash, SemanticPersonSeed seed, SemanticTargetCaption? crop) =>
        SemanticAudioEventHandoff.DescribeTarget(audio, derivativeRange, expectedAudioHash, seed, crop);

    /// <summary>Converts a proposal for the exact same decoded pixels into a SAM3 XYXY box.</summary>
    public static SemanticTrackerPixelBox CreateTrackerBox(SemanticPersonSeed seed, VisualSourceKey source,
        long originalPts, string frameSha256, int width, int height)
    {
        ArgumentNullException.ThrowIfNull(seed);
        _ = SemanticPromptPlanner.DescribeSelectedTarget(seed, null, null);
        if (source != seed.Source || originalPts != seed.SourcePts ||
            !string.Equals(frameSha256, seed.FrameSha256, StringComparison.OrdinalIgnoreCase) ||
            width != seed.FrameWidth || height != seed.FrameHeight)
        {
            throw new ArgumentException("Tracker seed does not match the verified decoded frame.");
        }
        return new(seed.Left * width, seed.Top * height, seed.Right * width, seed.Bottom * height);
    }

    /// <summary>Combines a reviewed visual prompt with positive source-clock anchors. The audio derivative must
    /// cover the very same source range as the staged masks. The runtime verifies its file hash again.</summary>
    public async Task<SemanticSamPromptLease> StageReviewedWithAnchorsAsync(SemanticTargetDescription suggestion,
        Guid reviewedSeedTrackId, VisualConditioningStagingRequest request, VisualMapRevision revision,
        string audioSha256, long sampleCount48Khz, IReadOnlyList<SourceSpeakerActivity> speakerEvidence,
        IReadOnlyList<VisualInterval> speechEvidence, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(revision);
        if (revision.Id != request.RevisionId || request.RegionAudioOriginPts != request.Range.Start)
        {
            throw new ArgumentException("Audio anchors and visual conditioning must use the same exact review revision and audio origin.");
        }
        var temporal = SemanticTemporalAnchorPlanner.Plan(revision, request.Source, request.SpeakerId, request.Range,
            audioSha256, sampleCount48Khz, speakerEvidence, speechEvidence);
        return await StageReviewedCoreAsync(suggestion, reviewedSeedTrackId, request,
            temporal.Spans.Count == 0 ? null : temporal, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Only the existing reviewed identity/activity/mask stager may supply visual conditioning.
    /// A semantic caption never substitutes for the selected, independently mapped track.</summary>
    public Task<SemanticSamPromptLease> StageReviewedAsync(SemanticTargetDescription suggestion,
        Guid reviewedSeedTrackId, VisualConditioningStagingRequest request, CancellationToken cancellationToken) =>
        StageReviewedCoreAsync(suggestion, reviewedSeedTrackId, request, null, cancellationToken);

    private async Task<SemanticSamPromptLease> StageReviewedCoreAsync(SemanticTargetDescription suggestion,
        Guid reviewedSeedTrackId, VisualConditioningStagingRequest request, StemSeparationTemporalPrompt? temporal,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(suggestion);
        ArgumentNullException.ThrowIfNull(request);
        cancellationToken.ThrowIfCancellationRequested();
        var seed = suggestion.Seed;
        if (!SemanticPromptPlanner.IsSupportedTargetDescription(suggestion) || reviewedSeedTrackId == Guid.Empty ||
            request.SpeakerId == Guid.Empty || request.RevisionId == Guid.Empty || seed.Source != request.Source ||
            request.Kind != VisualConditioningKind.SegmentationMasks ||
            request.Range.Start > seed.SourcePts || seed.SourcePts >= request.Range.End)
        {
            throw new ArgumentException("Semantic target does not match the reviewed conditioning request.");
        }

        // An aligned caption from one part of a scene cannot choose the sound for a longer span.
        string description = suggestion.AudioOrigin is not null &&
            suggestion.AudioInputSha256 is { Length: 64 } hash && hash.All(char.IsAsciiHexDigit) &&
            suggestion.AudioSourceRange is VisualInterval range && range.Contains(request.Range)
                ? suggestion.Description : "speech";
        return await StageFramesAsync(description, reviewedSeedTrackId, request, temporal, cancellationToken).ConfigureAwait(false);
    }

    // Optional semantic models may be absent; never invent their output. The existing reviewed
    // visual stager must still provide the exact track and mask lease before using generic text+video.
    internal Task<SemanticSamPromptLease> StageGenericReviewedAsync(Guid reviewedTrackId,
        VisualConditioningStagingRequest request, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (reviewedTrackId == Guid.Empty || request.SpeakerId == Guid.Empty ||
            request.RevisionId == Guid.Empty || request.Kind != VisualConditioningKind.SegmentationMasks)
            throw new ArgumentException("Generic visual prompt requires a reviewed target request.");
        return StageFramesAsync("speech", reviewedTrackId, request, null, cancellationToken);
    }

    private async Task<SemanticSamPromptLease> StageFramesAsync(string description, Guid reviewedTrackId,
        VisualConditioningStagingRequest request, StemSeparationTemporalPrompt? temporal, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        var frames = await stager.StageAsync(request, cancellationToken).ConfigureAwait(false);
        try
        {
            if (frames.TrackId != reviewedTrackId || frames.RevisionId != request.RevisionId ||
                frames.Kind != VisualConditioningKind.SegmentationMasks)
                throw new InvalidOperationException("Semantic target is not the staged reviewed track.");
            var video = frames.CreateSamTvPrompt();
            if (video.Frames.Count == 0)
                throw new InvalidOperationException("Semantic target has no staged visual frames.");
            return new(frames, new(description, video, temporal));
        }
        catch
        {
            await frames.DisposeAsync().ConfigureAwait(false);
            throw;
        }
    }
}
