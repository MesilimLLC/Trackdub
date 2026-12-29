using System.Collections.Immutable;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Contracts.VisualTracking;

public enum TrackedMouthCropStatus { Ready, MissingObservation, UnusableLandmarks, UnsafeCrop, CompetingFace }

/// <summary>One exact source-grid cell. Null pixels are explicit gaps, never a replacement face.</summary>
public sealed record TrackedMouthCrop(VisualInterval Range, TrackedMouthCropStatus Status, byte[]? Pixels);

public sealed record TrackedMouthCropBatch(VisualSourceKey Source, Guid TrackId, string ProducerVersion,
    string Recipe, ImmutableArray<TrackedMouthCrop> Frames);

/// <summary>Produces diagnostic visual mouth evidence for one existing track on exact 25 fps source PTS.
/// Does not infer active speaking, speaker identity, visibility behind occluders or edit approval.</summary>
public interface ITrackedMouthCropProvider
{
    Task<TrackedMouthCropBatch> ExtractAsync(VisualMap map, Guid trackId, VisualInterval range,
        IAsyncEnumerable<SourceRgbaFrame> frames, CancellationToken cancellationToken);
}
