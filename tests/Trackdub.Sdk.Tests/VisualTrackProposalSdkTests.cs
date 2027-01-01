using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.VisualTracking;
using Trackdub.Sdk;

namespace Trackdub.Sdk.Tests;

public sealed class VisualTrackProposalSdkTests
{
    private readonly VisualSourceKey source = new(Guid.NewGuid(), Guid.NewGuid(), new string('a', 64),
        0, 1, 1000, 0, 1000, 64, 64, 0, 1, 1, "test");

    [Fact]
    public void ShotLocalSamplingUsesRealPtsAndMarksMissingCellsAsSourceGaps()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(100, 220));
        long[] timeline = [0, 120, 160, 900];
        var policy = new FaceTrackSamplingPolicy(25, 40, .5, .3, 10);

        var plan = TrackdubSession.BuildSamplingPlan(source, shot, timeline, policy);
        var merged = TrackdubSession.MergeFrames(plan, new SourceFaceCandidates(source, "provider",
            [new(120, [Box(120)]), new(160, [Box(160)])]));

        Assert.Equal([120, 160], plan.RealPts);
        Assert.Equal(3, plan.Cells.Count);
        Assert.Equal(new long?[] { 120, 160, null }, plan.Selected);
        Assert.Equal(3, merged.Length);
        Assert.False(merged[0].IsSourceGap);
        Assert.False(merged[1].IsSourceGap);
        Assert.True(merged[2].IsSourceGap);
        Assert.Equal(180, merged[2].Pts);
        Assert.Empty(merged[2].Detections);
    }

    [Fact]
    public void TargetFrameSamplingSelectsTheRequestedCountAcrossTheShot()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 800));
        long[] timeline = [0, 100, 200, 300, 400, 500, 600, 700];
        var policy = new FaceTrackSamplingPolicy(4, 40, .5, .3, 10)
        {
            TargetFramesPerShot = 4,
        };

        var plan = TrackdubSession.BuildSamplingPlan(source, shot, timeline, policy);

        Assert.Equal(4, plan.Cells.Count);
        Assert.Equal([100, 300, 500, 700], plan.RealPts);
        Assert.Equal(new long?[] { 100, 300, 500, 700 }, plan.Selected);
    }

    [Fact]
    public void TargetFrameSamplingMarksEmptyCellsAsSourceGaps()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 800));
        long[] timeline = [100, 500];
        var policy = new FaceTrackSamplingPolicy(4, 40, .5, .3, 10)
        {
            TargetFramesPerShot = 4,
        };

        var plan = TrackdubSession.BuildSamplingPlan(source, shot, timeline, policy);
        var merged = TrackdubSession.MergeFrames(plan, new SourceFaceCandidates(source, "provider",
            [new(100, []), new(500, [])]));

        Assert.Equal(new long?[] { 100, null, 500, null }, plan.Selected);
        Assert.Equal([100, 500], plan.RealPts);
        Assert.Equal(4, merged.Length);
        Assert.True(merged[1].IsSourceGap);
        Assert.True(merged[3].IsSourceGap);
        Assert.Equal(200, merged[1].Pts);
        Assert.Equal(600, merged[3].Pts);
    }

    [Fact]
    public void TargetFrameSamplingRejectsCountAboveThePerShotBound()
    {
        var policy = new FaceTrackSamplingPolicy(4, 40, .5, .3, 3)
        {
            TargetFramesPerShot = 4,
        };

        Assert.Throws<ArgumentOutOfRangeException>(() => policy.Validate());
    }

    [Fact]
    public void TargetFrameCountChangesSamplingPolicyIdentity()
    {
        var four = new FaceTrackSamplingPolicy(4, 40, .5, .3, 10)
        {
            TargetFramesPerShot = 4,
        };
        var eight = four with { TargetFramesPerShot = 8 };

        Assert.NotEqual(
            VisualTrackProposalHashing.SamplingPolicySha256(four),
            VisualTrackProposalHashing.SamplingPolicySha256(eight));
    }

    [Fact]
    public void TargetFrameCountSeparatesFromFixedRateAndIgnoresSampleFps()
    {
        var fixedRate = new FaceTrackSamplingPolicy(4, 40, .5, .3, 10);
        var targetAt4 = fixedRate with { TargetFramesPerShot = 4 };
        var targetAt25 = targetAt4 with { SampleFps = 25 };

        Assert.NotEqual(
            VisualTrackProposalHashing.SamplingPolicySha256(fixedRate),
            VisualTrackProposalHashing.SamplingPolicySha256(targetAt4));
        Assert.Equal(
            VisualTrackProposalHashing.SamplingPolicySha256(targetAt4),
            VisualTrackProposalHashing.SamplingPolicySha256(targetAt25));
    }

    [Fact]
    public void TwoShotTargetCountSamplingNeverBorrowsAcrossTheCut()
    {
        var first = new VisualShot(Guid.NewGuid(), new(0, 400));
        var second = new VisualShot(Guid.NewGuid(), new(400, 800));
        long[] timeline = [50, 150, 250, 350, 450, 550, 650, 750];
        var policy = new FaceTrackSamplingPolicy(4, 40, .5, .3, 10, TargetFramesPerShot: 2);

        var a = TrackdubSession.BuildSamplingPlan(source, first, timeline, policy);
        var b = TrackdubSession.BuildSamplingPlan(source, second, timeline, policy);

        Assert.Equal([50, 250], a.RealPts);
        Assert.Equal([450, 650], b.RealPts);
        Assert.DoesNotContain(a.RealPts, pts => pts >= first.Range.End);
        Assert.DoesNotContain(b.RealPts, pts => pts < second.Range.Start);
        Assert.Empty(a.RealPts.Intersect(b.RealPts));
    }

    [Fact]
    public void TwoShotSamplingNeverBorrowsAcrossTheCut()
    {
        var first = new VisualShot(Guid.NewGuid(), new(0, 100));
        var second = new VisualShot(Guid.NewGuid(), new(100, 200));
        long[] timeline = [0, 50, 100, 150];
        var policy = new FaceTrackSamplingPolicy(25, 40, .5, .3, 10);

        var a = TrackdubSession.BuildSamplingPlan(source, first, timeline, policy);
        var b = TrackdubSession.BuildSamplingPlan(source, second, timeline, policy);

        Assert.Equal([0, 50], a.RealPts);
        Assert.Equal([100, 150], b.RealPts);
        Assert.DoesNotContain(a.RealPts, pts => pts >= first.Range.End);
        Assert.DoesNotContain(b.RealPts, pts => pts < second.Range.Start);
    }

    [Fact]
    public void SamplingRejectsCellsBeyondThePerShotBound()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 200));
        var policy = new FaceTrackSamplingPolicy(25, 40, .5, .3, 2);
        Assert.Throws<InvalidDataException>(() =>
            TrackdubSession.BuildSamplingPlan(source, shot, [0, 50, 100, 150], policy));
    }

    [Fact]
    public void MergeRejectsDetectorOutputThatMissesARealFrame()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(100, 220));
        var plan = TrackdubSession.BuildSamplingPlan(source, shot, [120, 160],
            new FaceTrackSamplingPolicy(25, 40, .5, .3, 10));
        var candidates = new SourceFaceCandidates(source, "provider", [new(120, [Box(120)])]);
        Assert.Throws<InvalidDataException>(() => TrackdubSession.MergeFrames(plan, candidates));
    }

    [Fact]
    public void EmptyShotSelectionUsesAllReviewedShotsInSourceOrder()
    {
        var a = new VisualShot(Guid.NewGuid(), new(0, 100));
        var b = new VisualShot(Guid.NewGuid(), new(100, 200));
        var map = new VisualMap(source, [a, b], [], [], []);
        Assert.Equal([a.Id, b.Id], TrackdubSession.SelectProposalShots(map, []).Select(shot => shot.Id));
        Assert.Equal([b.Id], TrackdubSession.SelectProposalShots(map, [b.Id]).Select(shot => shot.Id));
    }

    [Fact]
    public void DecodeBatchesSplitA1080pUnionAtTheSharedByteBound()
    {
        var hd = source with { Width = 1920, Height = 1080 };
        long[] union = Enumerable.Range(0, 600).Select(index => (long)index).ToArray();

        var batches = TrackdubSession.BatchFrameRequests(hd, union);

        Assert.Equal([517, 83], batches.Select(batch => batch.Length));
        Assert.Equal(union, batches.SelectMany(batch => batch));
    }

    [Fact]
    public void DecodeBatchesSplitAtTheSharedFrameBound()
    {
        long[] union = Enumerable.Range(0, ExactSourceFrameLimits.MaxFramesPerRequest + 1)
            .Select(index => (long)index).ToArray();

        var batches = TrackdubSession.BatchFrameRequests(source, union);

        Assert.Equal([ExactSourceFrameLimits.MaxFramesPerRequest, 1],
            batches.Select(batch => batch.Length));
        Assert.Equal(union, batches.SelectMany(batch => batch));
    }

    [Theory]
    [InlineData(3840, 2160, 129)]
    [InlineData(4096, 4096, 64)]
    public void DecodeBatchesUseTheFourKByteBound(int width, int height, int expected)
    {
        var fourK = source with { Width = width, Height = height };
        long[] union = Enumerable.Range(0, expected + 1).Select(index => (long)index).ToArray();

        var batches = TrackdubSession.BatchFrameRequests(fourK, union);

        Assert.Equal([expected, 1], batches.Select(batch => batch.Length));
        Assert.Equal(union, batches.SelectMany(batch => batch));
    }

    private static VisualObservation Box(long pts) => new(pts, .1, .2, .2, .2, .9);
}
