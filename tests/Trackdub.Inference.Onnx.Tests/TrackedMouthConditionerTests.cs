using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Onnx.FaceAnalysis;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class TrackedMouthConditionerTests
{
    [Fact]
    public void Crop_preserves_source_clock_aperture_and_grayscale_and_rejects_gaps()
    {
        var frame = new TurnFrame(Enumerable.Repeat((byte)107, 100 * 100 * 4).ToArray(), 100, 100);
        var points = new (float X, float Y)[478];
        points[61] = (40, 50);
        points[291] = (60, 50);
        points[13] = (50, 48);
        points[14] = (50, 52);
        var mesh = new FaceLandmarkResult(true, true, false, 478, points);
        var track = Guid.NewGuid();
        var result = TrackedMouthConditioner.Crop(track, 2700, frame, mesh);
        Assert.NotNull(result);
        Assert.Equal(track, result.TrackId);
        Assert.Equal(2700, result.Pts);
        Assert.Equal(.2, result.Aperture, 5);
        Assert.Equal(9216, result.Gray96.Length);
        Assert.All(result.Gray96, p => Assert.Equal(107, p));
        Assert.Null(TrackedMouthConditioner.Crop(track, 2700, frame, mesh with { MouthOccluded = true }));
        Assert.Null(TrackedMouthConditioner.Crop(track, 2700, frame, mesh with { IsStable = false }));
        points[61] = (0, 50);
        Assert.Null(TrackedMouthConditioner.Crop(track, 2700, frame, mesh));
    }
}
