using Trackdub.Domain.VisualTracking;

namespace Trackdub.Domain.Tests;

public sealed class VisualFrameGridPlanTests
{
    private readonly VisualSourceKey source = new(Guid.NewGuid(), Guid.NewGuid(), new string('a', 64),
        0, 1, 30000, 0, 90000, 1920, 1080, 0, 1, 1, "test");

    [Fact]
    public void MapsThirtyFpsToTwentyFiveWithExactOriginalPts()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 90000));
        long[] pts = Enumerable.Range(0, 90).Select(i => i * 1000L).ToArray();
        var plan = VisualFrameGridPlan.Build(source, shot, new(0, 90000), 25, 600, pts);
        Assert.Equal(75, plan.Cells.Length);
        Assert.Equal(75, plan.Cells.Select(c => c.SourcePts).Distinct().Count());
        Assert.All(plan.Cells, c => Assert.Contains(c.SourcePts!.Value, pts));
        Assert.Equal(400, plan.Cells.Max(c => Math.Abs(c.SourcePts!.Value - c.TargetRange.Start)));
        Assert.Equal(1200, plan.Cells[1].TargetRange.Start);
        Assert.Equal(1000, plan.Cells[1].SourcePts);
        plan.Validate(source, shot);
    }

    [Fact]
    public void SparseSourceCreatesGapsAndNeverReusesOrBorrowsAcrossWindow()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 90000));
        var plan = VisualFrameGridPlan.Build(source, shot, new(1200, 4800), 25, 600, [1000, 2500, 5000]);
        Assert.Null(plan.Cells[0].SourcePts);
        Assert.Equal(2500, plan.Cells[1].SourcePts);
        Assert.Null(plan.Cells[2].SourcePts);
        Assert.Throws<ArgumentException>(() => (plan with
        {
            Cells = [plan.Cells[0], plan.Cells[1], plan.Cells[2] with { SourcePts = 2500 }]
        }).Validate(source, shot));
    }

    [Fact]
    public void RequiresExactGridAndSingleShot()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 4800));
        Assert.Throws<ArgumentException>(() => VisualFrameGridPlan.Build(source, shot, new(0, 6000), 25, 500, [0, 1000]));
        Assert.Throws<ArgumentException>(() => VisualFrameGridPlan.Build(source, shot, new(1, 4800), 25, 500, [0, 1000]));
        Assert.Throws<ArgumentException>(() => VisualFrameGridPlan.Build(source, shot, new(0, 4800), 25, 700, [0, 1000]));
        Assert.Throws<ArgumentException>(() => VisualFrameGridPlan.Build(source, shot, new(0, 4800), 25, 500, [1000, 0]));
    }

    [Fact]
    public void ShotLocalGridAnchorsAtShotStartAndUsesRealPts()
    {
        var source90 = source with { TimeBaseDenominator = 90000, DurationPts = 180000 };
        var shot = new VisualShot(Guid.NewGuid(), new(1000, 50000));
        long[] pts = [1000, 12000, 23500, 35000, 46000, 48000];

        var plan = VisualFrameGridPlan.BuildShotLocal(source90, shot, shot.Range, 4, 11250, pts);

        Assert.Equal(VisualFrameGridAnchor.ShotStart, plan.Anchor);
        Assert.Equal(3, plan.Cells.Length);
        Assert.Equal(new VisualInterval(1000, 23500), plan.Cells[0].TargetRange);
        Assert.Equal(new VisualInterval(23500, 46000), plan.Cells[1].TargetRange);
        Assert.Equal(new VisualInterval(46000, 50000), plan.Cells[2].TargetRange);
        Assert.Equal([12000, 35000, 48000], plan.Cells.Select(c => c.SourcePts));
        Assert.Equal([false, false, true], plan.Cells.Select(c => c.IsPartialEdge));
        Assert.All(plan.Cells, c => Assert.Null(c.TimestampSeconds));
        plan.Validate(source90, shot);
    }

    [Fact]
    public void ShotLocalGridClipsRequestedRangeAndMarksBothShortEdges()
    {
        var source90 = source with { TimeBaseDenominator = 90000, DurationPts = 180000 };
        var shot = new VisualShot(Guid.NewGuid(), new(1000, 50000));
        long[] pts = [10000, 20000, 30000, 40000, 47000];

        var plan = VisualFrameGridPlan.BuildShotLocal(source90, shot, new(10000, 48000), 4, 11250, pts);

        Assert.Equal(new VisualInterval(10000, 23500), plan.Cells[0].TargetRange);
        Assert.Equal(new VisualInterval(23500, 46000), plan.Cells[1].TargetRange);
        Assert.Equal(new VisualInterval(46000, 48000), plan.Cells[2].TargetRange);
        Assert.Equal([true, false, true], plan.Cells.Select(c => c.IsPartialEdge));
        Assert.Equal([20000, 30000, 47000], plan.Cells.Select(c => c.SourcePts));
    }

    [Fact]
    public void ShotLocalGridUsesRationalCellsAndRealVfrPts()
    {
        var source2997 = source with { TimeBaseNumerator = 1001, TimeBaseDenominator = 30000 };
        var shot = new VisualShot(Guid.NewGuid(), new(0, 90000));
        long[] pts = [3, 10, 18, 25, 29];

        var plan = VisualFrameGridPlan.BuildShotLocal(source2997, shot, new(0, 30), 4, 3, pts);

        Assert.Equal(5, plan.Cells.Length);
        Assert.Equal(new VisualInterval(0, 7), plan.Cells[0].TargetRange);
        Assert.Equal(new VisualInterval(7, 14), plan.Cells[1].TargetRange);
        Assert.Equal(new VisualInterval(14, 22), plan.Cells[2].TargetRange);
        Assert.Equal(new VisualInterval(22, 29), plan.Cells[3].TargetRange);
        Assert.Equal(new VisualInterval(29, 30), plan.Cells[4].TargetRange);
        Assert.Equal(pts, plan.Cells.Select(c => c.SourcePts!.Value));
        Assert.True(plan.Cells[^1].IsPartialEdge);
        Assert.All(plan.Cells, c => Assert.Contains(c.SourcePts!.Value, pts));
    }

    [Fact]
    public void ShotLocalGridRecordsGapInsteadOfBorrowingAdjacentFrame()
    {
        var source90 = source with { TimeBaseDenominator = 90000, DurationPts = 180000 };
        var shot = new VisualShot(Guid.NewGuid(), new(0, 4800));

        var plan = VisualFrameGridPlan.BuildShotLocal(source90, shot, shot.Range, 4, 11250, [6000]);

        var cell = Assert.Single(plan.Cells);
        Assert.Null(cell.SourcePts);
        Assert.True(cell.IsPartialEdge);
    }

    [Fact]
    public void TargetCountGridUsesExactRationalBoundaries()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 1000));

        var cells = VisualFrameGridPlan.CalculateTargetCountCells(source, shot, shot.Range, 3);

        Assert.Equal(
            [new VisualInterval(0, 333), new VisualInterval(333, 666), new VisualInterval(666, 1000)],
            cells.Select(cell => cell.TargetRange));
        Assert.All(cells, cell => Assert.False(cell.IsPartialEdge));
    }

    [Fact]
    public void TargetCountGridPreservesNonZeroRangeStart()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(500, 1500));

        var cells = VisualFrameGridPlan.CalculateTargetCountCells(source, shot, shot.Range, 3);

        Assert.Equal(
            [new VisualInterval(500, 833), new VisualInterval(833, 1166), new VisualInterval(1166, 1500)],
            cells.Select(cell => cell.TargetRange));
        Assert.All(cells, cell => Assert.False(cell.IsPartialEdge));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(10001)]
    public void TargetCountGridRejectsOutOfRangeFrameCounts(int frameCount)
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 20000));

        Assert.Throws<ArgumentOutOfRangeException>(() =>
            VisualFrameGridPlan.CalculateTargetCountCells(source, shot, shot.Range, frameCount));
    }

    [Fact]
    public void TargetCountGridRejectsFrameCountAboveTickLength()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(100, 102));

        Assert.Throws<ArgumentException>(() =>
            VisualFrameGridPlan.CalculateTargetCountCells(source, shot, shot.Range, 3));
    }

    [Fact]
    public void SamplingPlannerReturnsImmutableTargetCountPlan()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 800));
        var policy = new FaceTrackSamplingPolicy(4, 40, .5, .3, 10, TargetFramesPerShot: 4);

        var plan = VisualFrameSamplingPlanner.Plan(source, shot, [100, 300, 500, 700], policy);

        Assert.Equal(4, plan.Cells.Count);
        Assert.Equal([100, 300, 500, 700], plan.RealPts);
        Assert.Equal(new long?[] { 100, 300, 500, 700 }, plan.Selected);
        Assert.IsType<System.Collections.Immutable.ImmutableArray<long?>>(plan.Selected);
    }

    [Fact]
    public void SamplingPlannerRejectsUnorderedDuplicateAndOutOfSourcePts()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 800));
        var policy = new FaceTrackSamplingPolicy(4, 40, .5, .3, 10, TargetFramesPerShot: 2);

        Assert.Throws<ArgumentException>(() =>
            VisualFrameSamplingPlanner.Plan(source, shot, [300, 100], policy));
        Assert.Throws<ArgumentException>(() =>
            VisualFrameSamplingPlanner.Plan(source, shot, [100, 100], policy));
        Assert.Throws<ArgumentException>(() =>
            VisualFrameSamplingPlanner.Plan(source, shot, [-1, 100], policy));
        Assert.Throws<ArgumentException>(() =>
            VisualFrameSamplingPlanner.Plan(source, shot, [100, source.DurationPts], policy));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    public void SamplingPolicyRejectsNonPositiveTargetFrameCount(int target)
    {
        var policy = new FaceTrackSamplingPolicy(4, 40, .5, .3, 10, TargetFramesPerShot: target);

        Assert.Throws<ArgumentOutOfRangeException>(() => policy.Validate());
    }

    [Fact]
    public void InferenceGridRebasesToEffectiveRangeAndUsesZeroBasedTimestamps()
    {
        var source90 = source with { TimeBaseDenominator = 90000, DurationPts = 180000 };
        var shot = new VisualShot(Guid.NewGuid(), new(1000, 50000));
        long[] pts = [1000, 12000, 23500, 35000, 46000, 48000];

        var plan = VisualFrameGridPlan.BuildInference(source90, shot, shot.Range, 4, 11250, pts);

        Assert.Equal(VisualFrameGridAnchor.InferenceRange, plan.Anchor);
        Assert.Equal(3, plan.Cells.Length);
        Assert.Equal([0d, .25d, .5d], plan.Cells.Select(c => c.TimestampSeconds));
        Assert.Equal(new VisualInterval(46000, 50000), plan.Cells[^1].TargetRange);
        Assert.True(plan.Cells[^1].IsPartialEdge);
        Assert.Equal(12000, plan.Cells[0].SourcePts);
        plan.Validate(source90, shot);
    }

    [Fact]
    public void InferenceGridRejectsMissingFirstRealFrame()
    {
        var source90 = source with { TimeBaseDenominator = 90000, DurationPts = 180000 };
        var shot = new VisualShot(Guid.NewGuid(), new(1000, 50000));
        long[] pts = [23500, 35000, 48000];

        Assert.Throws<InvalidDataException>(() =>
            VisualFrameGridPlan.BuildInference(source90, shot, shot.Range, 4, 11250, pts));
    }

    [Fact]
    public void ShotLocalGridDoesNotEmitACellThatEndsAtTheRequestedStart()
    {
        var rational = source with { TimeBaseNumerator = 1001, TimeBaseDenominator = 30000 };
        var shot = new VisualShot(Guid.NewGuid(), new(0, 90000));
        long[] pts = [10, 18];

        var plan = VisualFrameGridPlan.BuildShotLocal(rational, shot, new(7, 22), 4, 1, pts);

        Assert.Equal(2, plan.Cells.Length);
        Assert.Equal(new VisualInterval(7, 14), plan.Cells[0].TargetRange);
        Assert.Equal(new VisualInterval(14, 22), plan.Cells[1].TargetRange);
        Assert.All(plan.Cells, cell => Assert.True(cell.TargetRange.End > cell.TargetRange.Start));
        Assert.Equal(pts, plan.Cells.Select(cell => cell.SourcePts!.Value));
        plan.Validate(rational, shot);
    }
}
