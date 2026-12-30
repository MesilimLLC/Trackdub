using System.Collections.Immutable;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Contracts.VisualTracking;

public enum TrackedAsdFaceCropStatus { Ready, MissingSourceFrame, MissingObservation, UnsafeBounds, CompetingFace }

/// <summary>Candidate 112x112 grayscale face crop, distinct from a mouth-only conditioning crop.</summary>
public sealed record TrackedAsdFaceCrop(VisualInterval Range, long? SourceFramePts,
    TrackedAsdFaceCropStatus Status, byte[]? Pixels);

public sealed record TrackedAsdFaceCropBatch(VisualSourceKey Source, Guid TrackId,
    string TrackProducerVersion, string Recipe, VisualFrameGridPlan Mapping,
    ImmutableArray<TrackedAsdFaceCrop> Frames);

/// <summary>Deterministic geometry conditioning for developer active-speaker measurement.
/// Caller verifies source bytes and original PTS, and reviews the track selection.
/// This provider does not detect speaking, infer a person's identity, or authorize an edit.</summary>
public interface ITrackedAsdFaceCropProvider
{
    Task<TrackedAsdFaceCropBatch> ExtractAsync(VisualMap map, Guid trackId, VisualFrameGridPlan plan,
        IAsyncEnumerable<SourceRgbaFrame> frames, CancellationToken cancellationToken);
    /// <summary>Streams each decoded source frame once for a bounded set of tracks in one shot.</summary>
    Task<ImmutableArray<TrackedAsdFaceCropBatch>> ExtractManyAsync(VisualMap map, IReadOnlyList<Guid> trackIds,
        VisualFrameGridPlan plan, IAsyncEnumerable<SourceRgbaFrame> frames, CancellationToken cancellationToken);
}
