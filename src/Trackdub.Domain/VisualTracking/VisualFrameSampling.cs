using System.Collections.Immutable;

namespace Trackdub.Domain.VisualTracking;

/// <summary>Real-frame sampling for one shot. Empty cells are explicit source gaps.</summary>
public sealed record VisualFrameSamplingPlan(
    VisualShot Shot,
    IReadOnlyList<VisualFrameGridCell> Cells,
    IReadOnlyList<long?> Selected,
    IReadOnlyList<long> RealPts);

/// <summary>Builds shot-local sampling geometry and selects only real source PTS.
/// Fixed-rate mode uses the requested fps grid; target-count mode divides the
/// shot into an exact number of equal rational source-clock cells.</summary>
public static class VisualFrameSamplingPlanner
{
    public static VisualFrameSamplingPlan Plan(VisualSourceKey source, VisualShot shot,
        IReadOnlyList<long> timeline, FaceTrackSamplingPolicy policy)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(shot);
        ArgumentNullException.ThrowIfNull(timeline);
        ArgumentNullException.ThrowIfNull(policy);
        policy.Validate();
        ValidateTimeline(source, timeline);

        IReadOnlyList<VisualFrameGridCell> cells = policy.TargetFramesPerShot is int target
            ? VisualFrameGridPlan.CalculateTargetCountCells(source, shot, shot.Range, target)
            : VisualFrameGridPlan.CalculateShotLocalCells(source, shot, shot.Range, policy.SampleFps);
        if (cells.Count > policy.MaximumFramesPerShot)
        {
            throw new InvalidDataException("Shot sampling exceeds the configured per-shot frame bound.");
        }

        var selected = new long?[cells.Count];
        var realPts = ImmutableArray.CreateBuilder<long>();
        int cursor = 0;
        long? lastSelected = null;
        for (int index = 0; index < cells.Count; index++)
        {
            var cell = cells[index];
            while (cursor < timeline.Count && timeline[cursor] < cell.TargetRange.Start)
            {
                cursor++;
            }
            long? best = null;
            Int128 bestDistance = default;
            int scan = cursor;
            Int128 midpointTwice = (Int128)cell.TargetRange.Start + cell.TargetRange.End;
            for (; scan < timeline.Count && timeline[scan] < cell.TargetRange.End; scan++)
            {
                long candidate = timeline[scan];
                if (lastSelected.HasValue && candidate <= lastSelected.Value)
                {
                    continue;
                }
                Int128 distance = Int128.Abs(((Int128)candidate * 2) - midpointTwice);
                if (best is null || distance < bestDistance ||
                    (distance == bestDistance && candidate < best.Value))
                {
                    best = candidate;
                    bestDistance = distance;
                }
            }
            cursor = scan;
            selected[index] = best;
            if (best is long pts)
            {
                realPts.Add(pts);
                lastSelected = pts;
            }
        }
        return new(shot, cells, selected, realPts.ToImmutable());
    }

    private static void ValidateTimeline(VisualSourceKey source, IReadOnlyList<long> timeline)
    {
        long? previous = null;
        foreach (long pts in timeline)
        {
            if ((previous.HasValue && pts <= previous.Value) || pts < source.OriginPts ||
                (Int128)pts - source.OriginPts >= source.DurationPts)
            {
                throw new ArgumentException(
                    "Source frame PTS must be strictly ordered and inside the source.", nameof(timeline));
            }
            previous = pts;
        }
    }
}
