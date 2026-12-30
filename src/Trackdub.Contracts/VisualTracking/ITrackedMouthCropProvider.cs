using System.Collections.Immutable;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Contracts.VisualTracking;

public enum TrackedMouthCropStatus { Ready, MissingObservation, UnusableLandmarks, UnsafeCrop, CompetingFace, MissingSourceFrame }

/// <summary>One exact source-grid cell. Null pixels are explicit gaps, never a replacement face.</summary>
public sealed record TrackedMouthCrop(VisualInterval Range, TrackedMouthCropStatus Status, byte[]? Pixels,
    long? SourceObservationPts = null)
{
    /// <summary>Inner lip distance divided by mouth width. Null when unavailable, never gap-filled.</summary>
    public double? Aperture { get; init; }
}

public sealed record TrackedMouthCropBatch(VisualSourceKey Source, Guid TrackId, string ProducerVersion,
    string Recipe, ImmutableArray<TrackedMouthCrop> Frames, VisualFrameGridPlan? Mapping = null);

/// <summary>Produces diagnostic visual mouth evidence for one existing track on exact 25 fps source PTS.
/// Does not infer active speaking, speaker identity, visibility behind occluders or edit approval.</summary>
public interface ITrackedMouthCropProvider
{
    Task<TrackedMouthCropBatch> ExtractAsync(VisualMap map, Guid trackId, VisualInterval range,
        IAsyncEnumerable<SourceRgbaFrame> frames, CancellationToken cancellationToken);

    /// <summary>Produces 25 fps target-grid crops from the plan's distinct original source frames.
    /// The caller verifies the source bytes, decoder PTS and the plan's original PTS hash.</summary>
    Task<TrackedMouthCropBatch> ExtractMappedAsync(VisualMap map, Guid trackId, VisualFrameGridPlan plan,
        IAsyncEnumerable<SourceRgbaFrame> frames, CancellationToken cancellationToken);
}
