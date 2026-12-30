using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Domain.VisualTracking;
using Trackdub.Inference.Onnx.FaceAnalysis;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class TrackedAsdFaceCropProviderTests
{
    private static readonly VisualInterval Range = new(0, 1200);
    private static TurnFrame SolidFrame() => new(Enumerable.Repeat((byte)128, 100 * 100 * 4).ToArray(), 100, 100);

    [Fact]
    public void FullFaceCropHasCorrectSizeAndNeutralBorderNotRepeatedEdgePixels()
    {
        var inside = TrackedAsdFaceCropProvider.Crop(SolidFrame(), Range, 0, new FaceRegion(20, 20, 50, 50), []);
        Assert.Equal(TrackedAsdFaceCropStatus.Ready, inside.Status);
        Assert.Equal(112 * 112, inside.Pixels!.Length);
        Assert.All(inside.Pixels, p => Assert.Equal((byte)128, p));
        var border = TrackedAsdFaceCropProvider.Crop(SolidFrame(), Range, 0, new FaceRegion(0, 0, 20, 40), []);
        Assert.Equal(TrackedAsdFaceCropStatus.Ready, border.Status);
        Assert.Contains((byte)110, border.Pixels!);
        Assert.Contains((byte)128, border.Pixels!);
    }

    [Fact]
    public void RejectsTinyOutOfViewAndCompetingCrops()
    {
        var tiny = TrackedAsdFaceCropProvider.Crop(SolidFrame(), Range, 0, new FaceRegion(20, 20, 10, 10), []);
        Assert.Equal(TrackedAsdFaceCropStatus.UnsafeBounds, tiny.Status);
        Assert.Null(tiny.Pixels);
        var outside = TrackedAsdFaceCropProvider.Crop(SolidFrame(), Range, 0, new FaceRegion(0, 70, 5, 30), []);
        Assert.Equal(TrackedAsdFaceCropStatus.UnsafeBounds, outside.Status);
        var competing = TrackedAsdFaceCropProvider.Crop(SolidFrame(), Range, 0, new FaceRegion(20, 20, 50, 50),
            [new FaceRegion(45, 40, 30, 30)]);
        Assert.Equal(TrackedAsdFaceCropStatus.CompetingFace, competing.Status);
        Assert.Null(competing.Pixels);
    }

    [Fact]
    public async Task PreservesMappedPtsAndDistinguishesMissingImageFromMissingObservation()
    {
        var source = new VisualSourceKey(Guid.NewGuid(), Guid.NewGuid(), new string('a', 64),
            0, 1, 30000, 0, 90000, 100, 100, 0, 1, 1, "test");
        var shot = new VisualShot(Guid.NewGuid(), new(0, 3600));
        var track = new VisualTrack(Guid.NewGuid(), shot.Id, "face", "verified-test",
            [new VisualObservation(0, .2, .2, .5, .5, .95)]);
        var map = new VisualMap(source, [shot], [track], [], []);
        var plan = VisualFrameGridPlan.Build(source, shot, new(0, 3600), 25, 600, [0, 2500]);
        var provider = new TrackedAsdFaceCropProvider();
        var batch = await provider.ExtractAsync(map, track.Id, plan, Frames(0, 2500),
            TestContext.Current.CancellationToken);
        Assert.Equal(plan, batch.Mapping);
        Assert.Equal(TrackedAsdFaceCropStatus.Ready, batch.Frames[0].Status);
        Assert.Equal(0L, batch.Frames[0].SourceFramePts);
        Assert.Equal(TrackedAsdFaceCropStatus.MissingSourceFrame, batch.Frames[1].Status);
        Assert.Null(batch.Frames[1].SourceFramePts);
        Assert.Equal(TrackedAsdFaceCropStatus.MissingObservation, batch.Frames[2].Status);
        Assert.Equal(2500L, batch.Frames[2].SourceFramePts);
        Assert.Null(batch.Frames[1].Pixels);
        Assert.Null(batch.Frames[2].Pixels);
        await Assert.ThrowsAsync<InvalidDataException>(() => provider.ExtractAsync(map, track.Id, plan,
            Frames(0, 2400), TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task MultipleTracksShareExactlyOneDecodeStreamAndPreserveOrder()
    {
        var source = new VisualSourceKey(Guid.NewGuid(), Guid.NewGuid(), new string('a', 64),
            0, 1, 30000, 0, 90000, 100, 100, 0, 1, 1, "test");
        var shot = new VisualShot(Guid.NewGuid(), new(0, 2400));
        var first = new VisualTrack(Guid.NewGuid(), shot.Id, "face", "verified-test",
            [new(0, .05, .15, .25, .25, .95), new(1200, .05, .15, .25, .25, .95)]);
        var second = new VisualTrack(Guid.NewGuid(), shot.Id, "face", "verified-test",
            [new(0, .65, .15, .25, .25, .95), new(1200, .65, .15, .25, .25, .95)]);
        var map = new VisualMap(source, [shot], [first, second], [], []);
        var plan = VisualFrameGridPlan.Build(source, shot, shot.Range, 25, 0, [0, 1200]);
        int enumerations = 0, decoded = 0;
        async IAsyncEnumerable<SourceRgbaFrame> Counting()
        {
            enumerations++;
            await foreach (var frame in Frames(0, 1200))
            {
                decoded++;
                yield return frame;
            }
        }
        var provider = new TrackedAsdFaceCropProvider();
        var outputs = await provider.ExtractManyAsync(map, [second.Id, first.Id], plan, Counting(),
            TestContext.Current.CancellationToken);
        Assert.Equal(1, enumerations);
        Assert.Equal(2, decoded);
        Assert.Equal(new[] { second.Id, first.Id }, outputs.Select(o => o.TrackId));
        Assert.All(outputs, o => Assert.All(o.Frames, f => Assert.Equal(TrackedAsdFaceCropStatus.Ready, f.Status)));
        await Assert.ThrowsAsync<ArgumentException>(() => provider.ExtractManyAsync(map,
            [first.Id, first.Id], plan, Counting(), TestContext.Current.CancellationToken));
        Assert.Equal(1, enumerations);
    }

    [Fact]
    public async Task ReportsAggregateLimitBeforeDecoding()
    {
        var source = new VisualSourceKey(Guid.NewGuid(), Guid.NewGuid(), new string('a', 64),
            0, 1, 25, 0, 2500, 100, 100, 0, 1, 1, "test");
        var shot = new VisualShot(Guid.NewGuid(), new(0, 2500));
        VisualTrack Track() => new(Guid.NewGuid(), shot.Id, "face", "test", [new(0, .1, .1, .2, .2, .9)]);
        var map = new VisualMap(source, [shot], [Track(), Track(), Track()], [], []);
        var plan = VisualFrameGridPlan.Build(source, shot, shot.Range, 25, 0, [0L]);
        var error = await Assert.ThrowsAsync<NotSupportedException>(() =>
            new TrackedAsdFaceCropProvider().ExtractManyAsync(map, map.Tracks.Select(t => t.Id).ToArray(),
                plan, Frames(), TestContext.Current.CancellationToken));
        Assert.Contains("5000", error.Message);
    }

    [Fact]
    public void NonFiniteBoundsNeverYieldFacePixels()
    {
        var crop = TrackedAsdFaceCropProvider.Crop(SolidFrame(), Range, 0,
            new FaceRegion(10, 10, double.NaN, 30), []);
        Assert.Equal(TrackedAsdFaceCropStatus.UnsafeBounds, crop.Status);
        Assert.Null(crop.Pixels);
    }

    private static async IAsyncEnumerable<SourceRgbaFrame> Frames(params long[] pts)
    {
        foreach (long value in pts)
        {
            await Task.Yield();
            yield return new(value, 100, 100, SolidFrame().Rgba);
        }
    }
}
