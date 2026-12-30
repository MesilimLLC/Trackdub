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

    [Fact]
    public void PanoramicWindowsCoverBothEdgesAndBoundWork()
    {
        var starts = PinnedSourceFaceCandidateDetector.WindowStarts(3200, 360);
        Assert.Equal(0, starts[0]);
        Assert.Equal(2840, starts[^1]);
        Assert.All(starts.Zip(starts.Skip(1)), pair => Assert.InRange(pair.Second - pair.First, 1, 234));
        Assert.Throws<NotSupportedException>(() => PinnedSourceFaceCandidateDetector.WindowStarts(5000, 100));
    }

    [Fact]
    public void OverlappingWindowsRetainOneObservationPerFace()
    {
        var best = new Trackdub.Domain.VisualTracking.VisualObservation(123, .3, .2, .05, .4, .95);
        var neighbor = best with { X = .4 };
        var duplicate = best with { X = .305, Confidence = .7 };
        var result = PinnedSourceFaceCandidateDetector.SuppressDuplicates([duplicate, best, neighbor]);
        Assert.Equal([best, neighbor], result.ToArray());
    }

    [Fact]
    public void LastTileStaysInsideDisplayAndDegenerateAreasAreDropped()
    {
        var face = new Trackdub.Domain.VisualTracking.VisualObservation(123, .313, .2, .687, .4, .95);
        var mapped = PinnedSourceFaceCandidateDetector.ToDisplay(face, 1200, 720, 1920);
        Assert.InRange(mapped.X + mapped.Width, .999999999999, 1);
        var tiny = mapped with { Width = double.Epsilon, Height = double.Epsilon };
        Assert.Equal(mapped, Assert.Single(PinnedSourceFaceCandidateDetector.SuppressDuplicates([tiny, mapped])));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task DetectAsyncEmitsOneResultPerInputPtsInBothScanWideFramesModes(bool scanWideFrames)
    {
        var detector = new PinnedSourceFaceCandidateDetector(null!, null!, null!) { ScanWideFrames = scanWideFrames };
        var source = new Trackdub.Domain.VisualTracking.VisualSourceKey(
            Guid.NewGuid(), Guid.NewGuid(), new string('a', 64), 0, 1, 25, 0, 10, 200, 100, 0, 1, 1, "test");
        byte[] rgba = new byte[200 * 100 * 4];
        Array.Fill(rgba, (byte)255);

        async IAsyncEnumerable<SourceRgbaFrame> Frames()
        {
            yield return new(0, 200, 100, rgba);
            yield return new(2, 200, 100, rgba);
            yield return new(5, 200, 100, rgba);
            await Task.CompletedTask;
        }

        var result = await detector.DetectFramesAsync(source, "test-version", Frames(),
            (pixels, _) => Task.FromResult<IReadOnlyList<FaceDetectionResult>>(
                [new(true, .9, new FaceRegion(10, 10, 20, 20))]),
            TestContext.Current.CancellationToken);

        Assert.Equal([0L, 2L, 5L], result.Frames.Select(f => f.Pts).ToArray());
        Assert.All(result.Frames, frame => Assert.NotEmpty(frame.Detections));
    }
}
