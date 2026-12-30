using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Domain.VisualTracking;
using Trackdub.Inference.Onnx.FaceAnalysis;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class PinnedTrackedMouthCropProviderTests
{
    private static TurnFrame Frame() => new(Enumerable.Repeat((byte)128, 100 * 100 * 4).ToArray(), 100, 100);
    private static FaceLandmarkResult Mesh(float x, float y, bool occluded = false)
    {
        var pts = new (float X, float Y)[478];
        pts[13] = (x, y - 2);
        pts[14] = (x, y + 2);
        pts[FaceMeshTopology.MouthCornerLeft] = (x - 10, y);
        pts[FaceMeshTopology.MouthCornerRight] = (x + 10, y);
        return new(true, true, occluded, 478, pts);
    }

    [Fact]
    public void ExtractsExactGray96PixelsFromSelectedLandmarks()
    {
        var crop = PinnedTrackedMouthCropProvider.Crop(Frame(), new(0, 4), new FaceRegion(10, 10, 80, 80), Mesh(50, 60), []);
        Assert.Equal(TrackedMouthCropStatus.Ready, crop.Status);
        Assert.Equal(.2, crop.Aperture!.Value, 6);
        Assert.Equal(96 * 96, crop.Pixels!.Length);
        Assert.All(crop.Pixels, p => Assert.Equal((byte)128, p));
    }

    [Fact]
    public void MissingOccludedOutOfBoundsOrCompetingFaceNeverYieldsPixels()
    {
        var f = Frame();
        Assert.Equal(TrackedMouthCropStatus.UnusableLandmarks,
            PinnedTrackedMouthCropProvider.Crop(f, new(0, 4), new FaceRegion(0, 0, 100, 100), Mesh(50, 60, true), []).Status);
        var outside = PinnedTrackedMouthCropProvider.Crop(f, new(0, 4), new FaceRegion(0, 0, 100, 100), Mesh(12, 60), []);
        Assert.Equal(TrackedMouthCropStatus.UnsafeCrop, outside.Status);
        Assert.Null(outside.Pixels);
        var competing = PinnedTrackedMouthCropProvider.Crop(f, new(0, 4), new FaceRegion(0, 0, 100, 100), Mesh(50, 60),
            [new FaceRegion(60, 50, 30, 30)]);
        Assert.Equal(TrackedMouthCropStatus.CompetingFace, competing.Status);
        Assert.Null(competing.Pixels);
    }
    [Fact]
    public async Task MappedSourceFramesPreserveOriginalClockAndGaps()
    {
        var cells = System.Collections.Immutable.ImmutableArray.Create(
            new VisualMappedFrame(new(0, 1200), 0),
            new VisualMappedFrame(new(1200, 2400), null),
            new VisualMappedFrame(new(2400, 3600), 2500));
        var actual = new List<(VisualMappedFrame Mapping, SourceRgbaFrame? Frame)>();
        await foreach (var pair in PinnedTrackedMouthCropProvider.ReadMappedFramesAsync(cells, Frames(0, 2500), TestContext.Current.CancellationToken))
        {
            actual.Add(pair);
        }
        Assert.Equal(3, actual.Count);
        Assert.Equal(0L, actual[0].Frame!.Pts);
        Assert.Null(actual[1].Frame);
        Assert.Equal(2500L, actual[2].Frame!.Pts);
        Assert.Equal(2400L, actual[2].Mapping.TargetRange.Start);
    }

    [Theory]
    [InlineData(1, 2500, false)]
    [InlineData(0, 2400, false)]
    [InlineData(0, 2500, true)]
    public async Task MappedSourceFramesRejectShiftAndExtra(long first, long second, bool extra)
    {
        var cells = System.Collections.Immutable.ImmutableArray.Create(
            new VisualMappedFrame(new(0, 1200), 0),
            new VisualMappedFrame(new(1200, 2400), null),
            new VisualMappedFrame(new(2400, 3600), 2500));
        await Assert.ThrowsAsync<InvalidDataException>(async () =>
        {
            await foreach (var _ in PinnedTrackedMouthCropProvider.ReadMappedFramesAsync(
                cells, extra ? Frames(first, second, 3000) : Frames(first, second), TestContext.Current.CancellationToken)) { }
        });
    }

    private static async IAsyncEnumerable<SourceRgbaFrame> Frames(params long[] timestamps)
    {
        foreach (long timestamp in timestamps)
        {
            await Task.Yield();
            yield return new(timestamp, 1, 1, new byte[4]);
        }
    }
}
