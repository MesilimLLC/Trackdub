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
    /// <summary>Selects one confirmed track and compatible activity for an exact source-time span
    /// without requiring conditioning artifacts. Used by mask preparation and upfront validation.</summary>
    public static VisualConditioningSelection SelectReviewedTarget(
        VisualMapRevision revision, VisualSourceKey expectedSource, Guid speakerId, VisualInterval range)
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

        return new(revision.Id, speakerId, selectedTrack, range, VisualConditioningSelectionStatus.EvidenceSelected, []);
    }

    /// <summary>Select one confirmed track for an exact source-time span. Never infer identity
    /// from proximity, output order, other tracks or merely the presence of a face.</summary>
    public static VisualConditioningSelection SelectVisual(
        VisualMapRevision revision, VisualSourceKey expectedSource, Guid speakerId,
        VisualInterval range, VisualConditioningKind kind)
    {
        ArgumentNullException.ThrowIfNull(revision);
        ArgumentNullException.ThrowIfNull(expectedSource);
        revision.Map.Validate();
        expectedSource.Validate();
        if (speakerId == Guid.Empty || !new VisualInterval(expectedSource.OriginPts,
                expectedSource.OriginPts + expectedSource.DurationPts).Contains(range))
        {
            throw new ArgumentException("Target speaker and source interval must be valid.");
        }
        if (revision.Map.Source != expectedSource)
        {
            return new(revision.Id, speakerId, null, range, VisualConditioningSelectionStatus.SourceMismatch, []);
        }
        if (kind is not (VisualConditioningKind.MouthFrames or VisualConditioningKind.SegmentationMasks))
        {
            return new(revision.Id, speakerId, null, range, VisualConditioningSelectionStatus.UnsupportedKind, []);
        }

        var target = SelectReviewedTarget(revision, expectedSource, speakerId, range);
        if (target.Status != VisualConditioningSelectionStatus.EvidenceSelected)
        {
            return target;
        }

        var map = revision.Map;
        Guid selectedTrack = target.TrackId!.Value;
        if (map.ConditioningGaps.Any(g => g.Kind == kind && g.TrackId == selectedTrack && g.Range.Intersects(range)))
        {
            return new(revision.Id, speakerId, selectedTrack, range, VisualConditioningSelectionStatus.ExplicitGap, []);
        }

        var artifacts = map.ConditioningArtifacts.Where(a => a.Kind == kind && a.TrackId == selectedTrack &&
            a.Range.Intersects(range)).OrderBy(a => a.Range.Start).ToImmutableArray();
        if (!Covers(artifacts.Select(a => a.Range), range))
        {
            return new(revision.Id, speakerId, selectedTrack, range, VisualConditioningSelectionStatus.IncompleteCoverage, []);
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
