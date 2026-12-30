using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Inference.Onnx.FaceAnalysis;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class PinnedSourceFaceCandidateDetectorTests
{
    [Fact]
    public void NormalizesAllCandidatesAndClipsOnlyToDisplayBounds()
    {
        var frame = new SourceRgbaFrame(100, 100, 100, []);
        var result = PinnedSourceFaceCandidateDetector.Normalize(frame,
            [new(true, .9, new FaceRegion(-10, 20, 30, 30)), new(true, .8, new FaceRegion(60, 30, 30, 30))]);
        Assert.Equal(2, result.Length);
        Assert.Equal(100, result[0].Pts);
        Assert.Equal(0, result[0].X);
        Assert.Equal(.2, result[0].Width, 6);
        Assert.Equal(.6, result[1].X, 6);
    }

    [Fact]
    public void InvalidModelOutputDoesNotLookLikeAnEmptyFrame()
    {
        var frame = new SourceRgbaFrame(100, 100, 100, []);
        Assert.Throws<InvalidDataException>(() => PinnedSourceFaceCandidateDetector.Normalize(frame,
            [new(true, double.NaN, new FaceRegion(0, 0, 10, 10))]));
    }
}
