namespace Trackdub.Domain.Speakers;

/// <summary>
/// Unpadded, half-open source-time evidence. Observed speaker IDs are predictions,
/// not verified distinct people or proof of an exact simultaneous speaker count.
/// </summary>
public sealed record RawOverlapEvidence(
    double StartSeconds,
    double EndSeconds,
    IReadOnlyList<Guid> ObservedSpeakerIds,
    IReadOnlyList<Guid> ContributingTurnIds,
    IReadOnlyList<Guid> FlaggedTurnIds)
{
    public int ObservedDistinctSpeakerCount => ObservedSpeakerIds.Count;
    public bool HasDiarizationOverlapFlag => FlaggedTurnIds.Count > 0;
    public bool HasDistinctSpeakerIntersection => ObservedDistinctSpeakerCount > 1;

    /// <summary>Neither signal provides an independently verified exact count.</summary>
    public int? EstimatedSpeakerCount => null;
}
