namespace Trackdub.Domain.VisualTracking;

public enum VisualConditioningKind { MouthFrames, SegmentationMasks, SpeakerEnrollment }
public enum VisualConditioningGapReason { Missing, Occluded, Uncertain, OffScreen, Unusable }

/// <summary>Content-addressed evidence in the map source timebase. Not authorization to synthesize a voice.</summary>
public sealed record VisualConditioningArtifact(
    VisualConditioningKind Kind, Guid? TrackId, Guid? SpeakerId, VisualInterval Range,
    string Sha256, long ByteCount, string ProducerVersion, string Recipe, string? ModelSha256)
{
    public string RelativePath => $"artifacts/visual-conditioning/sha256/{Sha256.ToLowerInvariant()}.bin";
}

/// <summary>Explicit absence of usable conditioning. Never substitute another track.</summary>
public sealed record VisualConditioningGap(
    VisualConditioningKind Kind, Guid? TrackId, Guid? SpeakerId, VisualInterval Range,
    VisualConditioningGapReason Reason);
