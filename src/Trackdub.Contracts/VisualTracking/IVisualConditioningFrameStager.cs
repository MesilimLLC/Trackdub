using System.Collections.Immutable;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Contracts.VisualTracking;

/// <summary>Explicit request anchored to the source PTS corresponding to region-audio zero.
/// The caller must independently verify this audio-to-source alignment. SourceFramePts is the
/// once-enumerated source timeline required by rebased inference staging.</summary>
public sealed record VisualConditioningStagingRequest(
    VisualSourceKey Source, Guid RevisionId, Guid SpeakerId, VisualInterval Range,
    long RegionAudioOriginPts, VisualConditioningKind Kind,
    VisualFrameGridAnchor GridAnchor = VisualFrameGridAnchor.SourceOrigin,
    VisualInterval? InferenceRange = null,
    ImmutableArray<long> SourceFramePts = default);

public sealed record StagedVisualConditioningFrame(long SourcePts, double RegionTimestampSeconds, string Path, string Sha256);

public interface IVisualConditioningFrameLease : IAsyncDisposable
{
    Guid RevisionId { get; }
    Guid TrackId { get; }
    VisualConditioningKind Kind { get; }
    IReadOnlyList<StagedVisualConditioningFrame> Frames { get; }

    /// <summary>Creates the existing SAM-Audio TV prompt while this lease owns the frame paths.
    /// Keep the lease alive through inference; this is not a separation result.</summary>
    StemSeparationVideoPrompt CreateSamTvPrompt();

    /// <summary>Creates a mouth-conditioned overlap target for the exact speaker and track selected
    /// when this lease was staged. Rechecks the current revision before handing off. Keep the lease
    /// alive through inference; the caller must still verify audio/source alignment. This target is
    /// not proof that a model output belongs to that speaker or authorization for video edits.</summary>
    Task<OverlapRescueTarget> CreateMouthOverlapTargetAsync(CancellationToken cancellationToken);
}

public interface IVisualConditioningFrameStager
{
    /// <summary>Stages a complete exact grid or rejects the request. No interpolation, identity
    /// inference, audio alignment claim or synthesis approval is implied.</summary>
    Task<IVisualConditioningFrameLease> StageAsync(
        VisualConditioningStagingRequest request, CancellationToken cancellationToken);
}
