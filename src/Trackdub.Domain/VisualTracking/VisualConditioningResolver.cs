using System.Collections.Immutable;

namespace Trackdub.Domain.VisualTracking;

public enum VisualConditioningSelectionStatus
{
    EvidenceSelected,
    SourceMismatch,
    UnsupportedKind,
    MissingBinding,
    AmbiguousIdentity,
    MissingActivity,
    ExplicitGap,
    IncompleteCoverage
}

/// <summary>An evidence selection only. Consumers must verify bytes and model-specific timing,
/// consent, readiness and edit authorization independently.</summary>
public sealed record VisualConditioningSelection(
    Guid RevisionId, Guid SpeakerId, Guid? TrackId, VisualInterval Range,
    VisualConditioningSelectionStatus Status, ImmutableArray<VisualConditioningArtifact> Artifacts);

public static class VisualConditioningResolver
{
    /// <summary>Select one confirmed track for an exact source-time span. Never infer identity
    /// from proximity, output order, other tracks or merely the presence of a face.</summary>
    public static VisualConditioningSelection SelectVisual(
        VisualMapRevision revision, VisualSourceKey expectedSource, Guid speakerId,
        VisualInterval range, VisualConditioningKind kind)
    {
        ArgumentNullException.ThrowIfNull(revision);
        ArgumentNullException.ThrowIfNull(expectedSource);
        revision.Map.Validate();
        var map = revision.Map;
        VisualConditioningSelection Reject(VisualConditioningSelectionStatus status, Guid? trackId = null) =>
            new(revision.Id, speakerId, trackId, range, status, []);

        expectedSource.Validate();
        if (speakerId == Guid.Empty || !new VisualInterval(expectedSource.OriginPts,
                expectedSource.OriginPts + expectedSource.DurationPts).Contains(range))
        {
            throw new ArgumentException("Target speaker and source interval must be valid.");
        }
        if (map.Source != expectedSource)
        {
            return Reject(VisualConditioningSelectionStatus.SourceMismatch);
        }
        if (kind is not (VisualConditioningKind.MouthFrames or VisualConditioningKind.SegmentationMasks))
        {
            return Reject(VisualConditioningSelectionStatus.UnsupportedKind);
        }

        var bindings = map.Bindings.Where(b => b.SpeakerId == speakerId &&
            b.Status == BindingStatus.Confirmed && b.Range.Intersects(range)).ToArray();
        var tracks = bindings.Select(b => b.TrackId).Distinct().ToArray();
        if (tracks.Length > 1)
        {
            // Split the request at a reviewed shot boundary rather than borrowing another face.
            return Reject(VisualConditioningSelectionStatus.AmbiguousIdentity);
        }
        if (tracks.Length == 0 || !Covers(bindings.Select(b => b.Range), range))
        {
            return Reject(VisualConditioningSelectionStatus.MissingBinding);
        }

        Guid selectedTrack = tracks[0];
        if (map.Activity.Any(a => a.Range.Intersects(range) &&
            ((a.SpeakerId == speakerId && (a.TrackId != selectedTrack ||
                a.Status is ActivityStatus.Uncertain or ActivityStatus.OffScreen)) ||
             (a.TrackId == selectedTrack && a.SpeakerId != speakerId))))
        {
            return Reject(VisualConditioningSelectionStatus.AmbiguousIdentity, selectedTrack);
        }
        var activity = map.Activity.Where(a => a.SpeakerId == speakerId && a.TrackId == selectedTrack &&
            a.Status is ActivityStatus.Visible or ActivityStatus.Overlap).Select(a => a.Range);
        if (!Covers(activity, range))
        {
            return Reject(VisualConditioningSelectionStatus.MissingActivity, selectedTrack);
        }
        if (map.ConditioningGaps.Any(g => g.Kind == kind && g.TrackId == selectedTrack && g.Range.Intersects(range)))
        {
            return Reject(VisualConditioningSelectionStatus.ExplicitGap, selectedTrack);
        }

        var artifacts = map.ConditioningArtifacts.Where(a => a.Kind == kind && a.TrackId == selectedTrack &&
            a.Range.Intersects(range)).OrderBy(a => a.Range.Start).ToImmutableArray();
        if (!Covers(artifacts.Select(a => a.Range), range))
        {
            return Reject(VisualConditioningSelectionStatus.IncompleteCoverage, selectedTrack);
        }

        return new(revision.Id, speakerId, selectedTrack, range, VisualConditioningSelectionStatus.EvidenceSelected, artifacts);
    }

    /// <summary>True when the intervals together cover the whole range. Adjacent
    /// intervals are valid coverage; a gap is not.</summary>
    public static bool Covers(IEnumerable<VisualInterval> intervals, VisualInterval range)
    {
        ArgumentNullException.ThrowIfNull(intervals);
        long end = range.Start;
        foreach (var interval in intervals.OrderBy(i => i.Start))
        {
            if (interval.End <= end)
            {
                continue;
            }
            if (interval.Start > end)
            {
                return false;
            }
            end = interval.End;
            if (end >= range.End)
            {
                return true;
            }
        }
        return false;
    }
}
