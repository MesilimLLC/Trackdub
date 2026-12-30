using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Inference.Onnx.FaceAnalysis;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class PinnedTrackedMouthCropProviderTests
{
    private static TurnFrame Frame() => new(Enumerable.Repeat((byte)128, 100 * 100 * 4).ToArray(), 100, 100);
    private static FaceLandmarkResult Mesh(float x, float y, bool occluded = false)
    {
        var pts = new (float X, float Y)[478];
        pts[FaceMeshTopology.MouthCornerLeft] = (x - 10, y);
        pts[FaceMeshTopology.MouthCornerRight] = (x + 10, y);
        return new(true, true, occluded, 478, pts);
    }

    [Fact]
    public void ExtractsExactGray96PixelsFromSelectedLandmarks()
    {
        var crop = PinnedTrackedMouthCropProvider.Crop(Frame(), new(0, 4), new FaceRegion(10, 10, 80, 80), Mesh(50, 60), []);
        Assert.Equal(TrackedMouthCropStatus.Ready, crop.Status);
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
}
