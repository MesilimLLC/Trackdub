using System.Collections.Immutable;

namespace Trackdub.Domain.VisualTracking;

public sealed record VisualFaceFrame(long Pts, ImmutableArray<VisualObservation> Detections,
    bool IsSourceGap = false);

public enum FaceTrackIssueKind { OutsideShot, FrameGap, NoDetection, AmbiguousAssociation, TrackLost, NoSourceFrame }
public sealed record FaceTrackIssue(long Pts, FaceTrackIssueKind Kind, Guid? ShotId, Guid? TrackId = null);

public sealed record ShotFaceTrackResult(
    ImmutableArray<VisualTrack> Tracks, ImmutableArray<FaceTrackIssue> Issues);

/// <summary>Conservative geometry-only association for adjacent decoded frames inside known shots.
/// Tracks are visual proposals, not speaker identities. No cross-shot or lost-track reidentification.</summary>
public static class ShotFaceTrackBuilder
{
    public static ShotFaceTrackResult Build(VisualSourceKey source, ImmutableArray<VisualShot> shots,
        IReadOnlyList<VisualFaceFrame> frames, string providerVersion, long maximumFrameGapPts,
        double minimumConfidence, double minimumIntersectionOverUnion)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(frames);
        ArgumentException.ThrowIfNullOrWhiteSpace(providerVersion);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maximumFrameGapPts);
        if (!(minimumConfidence >= 0 && minimumConfidence <= 1))
        {
            throw new ArgumentOutOfRangeException(nameof(minimumConfidence));
        }
        if (!(minimumIntersectionOverUnion > 0 && minimumIntersectionOverUnion <= 1))
        {
            throw new ArgumentOutOfRangeException(nameof(minimumIntersectionOverUnion));
        }
        new VisualMap(source, shots, [], [], []).Validate();
        var orderedShots = shots.OrderBy(s => s.Range.Start).ToArray();
        var completed = new List<TrackState>();
        var active = new List<TrackState>();
        var issues = ImmutableArray.CreateBuilder<FaceTrackIssue>();
        Guid? shotId = null;
        long? previousPts = null;
        bool previousWasSourceGap = false;
        int shotIndex = 0;

        foreach (var frame in frames)
        {
            if (frame.Pts <= previousPts || frame.Pts < source.OriginPts ||
                (Int128)frame.Pts - source.OriginPts >= source.DurationPts ||
                (frame.IsSourceGap ? !frame.Detections.IsDefaultOrEmpty : frame.Detections.IsDefault || frame.Detections.Length > 64))
            {
                throw new ArgumentException("Face frames must be ordered, unique and inside the source.");
            }
            if (!frame.IsSourceGap)
            {
                foreach (var point in frame.Detections)
                {
                    if (point.Pts != frame.Pts ||
                        !(point.X >= 0 && point.Y >= 0 && point.Width > 0 && point.Height > 0 &&
                          point.X + point.Width <= 1 && point.Y + point.Height <= 1 && point.Width * point.Height > 0 &&
                          point.Confidence >= 0 && point.Confidence <= 1))
                    {
                        throw new ArgumentException("Invalid source-aligned normalized face detection.");
                    }
                }
            }

            while (shotIndex < orderedShots.Length && frame.Pts >= orderedShots[shotIndex].Range.End)
            {
                shotIndex++;
            }
            Guid? currentShot = shotIndex < orderedShots.Length && frame.Pts >= orderedShots[shotIndex].Range.Start
                ? orderedShots[shotIndex].Id : null;
            if (currentShot != shotId)
            {
                active.Clear();
                shotId = currentShot;
            }
            else if (!frame.IsSourceGap && !previousWasSourceGap && previousPts is long previous &&
                (Int128)frame.Pts - previous > maximumFrameGapPts)
            {
                issues.Add(new(frame.Pts, FaceTrackIssueKind.FrameGap, shotId));
                active.Clear();
            }
            previousPts = frame.Pts;
            previousWasSourceGap = frame.IsSourceGap;

            if (frame.IsSourceGap)
            {
                issues.Add(shotId is Guid gapShot
                    ? new(frame.Pts, FaceTrackIssueKind.NoSourceFrame, gapShot)
                    : new(frame.Pts, FaceTrackIssueKind.OutsideShot, null));
                active.Clear();
                continue;
            }
            if (shotId is not Guid insideShot)
            {
                issues.Add(new(frame.Pts, FaceTrackIssueKind.OutsideShot, null));
                active.Clear();
                continue;
            }
            var candidates = frame.Detections.Where(d => d.Confidence >= minimumConfidence).ToArray();
            if (candidates.Length == 0)
            {
                issues.Add(new(frame.Pts, FaceTrackIssueKind.NoDetection, shotId));
                active.Clear();
                continue;
            }

            // Build a bipartite overlap graph; only mutually unique edges may extend a track.
            // If two detectable objects cross or the same face has competing detections, stop
            // those tracks rather than selecting a winner by index or tiny score differences.
            var matches = active.Select(t => Enumerable.Range(0, candidates.Length)
                .Where(i => Iou(t.Points[^1], candidates[i]) >= minimumIntersectionOverUnion).ToArray()).ToArray();
            var owners = Enumerable.Range(0, candidates.Length)
                .Select(i => Enumerable.Range(0, active.Count).Where(j => matches[j].Contains(i)).ToArray()).ToArray();
            var next = new List<TrackState>();
            bool ambiguous = false;
            // Overlapping simultaneous boxes can also be duplicate detections. Do not open
            // multiple allegedly distinct tracks from them, even on the first frame.
            var overlapsCandidate = Enumerable.Range(0, candidates.Length).Select(i =>
                Enumerable.Range(0, candidates.Length).Any(j => j != i &&
                    Iou(candidates[i], candidates[j]) >= minimumIntersectionOverUnion)).ToArray();
            for (int i = 0; i < candidates.Length; i++)
            {
                if (overlapsCandidate[i])
                {
                    ambiguous = true;
                    continue;
                }
                TrackState state;
                if (owners[i].Length == 1 && matches[owners[i][0]].Length == 1)
                {
                    state = active[owners[i][0]];
                }
                else if (owners[i].Length != 0)
                {
                    ambiguous = true;
                    continue;
                }
                else
                {
                    state = new(Guid.NewGuid(), insideShot);
                    completed.Add(state);
                }
                state.Points.Add(candidates[i]);
                next.Add(state);
            }
            if (ambiguous)
            {
                issues.Add(new(frame.Pts, FaceTrackIssueKind.AmbiguousAssociation, shotId));
            }
            foreach (var lost in active.Where(t => !next.Contains(t)))
            {
                issues.Add(new(frame.Pts, FaceTrackIssueKind.TrackLost, shotId, lost.Id));
            }
            active = next;
        }

        var tracks = completed.Select(t => new VisualTrack(t.Id, t.Shot, "face", providerVersion,
            t.Points.ToImmutableArray())).ToImmutableArray();
        new VisualMap(source, shots, tracks, [], []).Validate();
        return new(tracks, issues.ToImmutable());
    }

    private static double Iou(VisualObservation first, VisualObservation second)
    {
        if (first.X.Equals(second.X) && first.Y.Equals(second.Y) &&
            first.Width.Equals(second.Width) && first.Height.Equals(second.Height))
        {
            return 1;
        }
        double width = Math.Max(0, Math.Min(first.X + first.Width, second.X + second.Width) - Math.Max(first.X, second.X));
        double height = Math.Max(0, Math.Min(first.Y + first.Height, second.Y + second.Height) - Math.Max(first.Y, second.Y));
        double intersection = width * height;
        double union = (first.Width * first.Height) + (second.Width * second.Height) - intersection;
        return union > 0 ? intersection / union : 0;
    }

    private sealed record TrackState(Guid Id, Guid Shot)
    {
        public List<VisualObservation> Points { get; } = [];
    }
}
