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
}
