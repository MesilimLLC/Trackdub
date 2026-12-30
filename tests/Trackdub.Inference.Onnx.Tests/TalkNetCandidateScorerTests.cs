using Trackdub.Inference.Onnx.ActiveSpeaking;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class TalkNetCandidateScorerTests
{
    [Fact]
    public void PreservesRawGrayscaleAndDoesNotRepeatFinalFrame()
    {
        const int pixels = 112 * 112;
        var frames = new byte[3 * pixels];
        Array.Fill(frames, (byte)13, 0, pixels);
        Array.Fill(frames, (byte)249, pixels, pixels);
        Array.Fill(frames, (byte)67, 2 * pixels, pixels);
        var prepared = TalkNetCandidateScorer.Prepare(new short[3 * 640], frames, 3,
            TestContext.Current.CancellationToken);
        Assert.Equal(2, prepared.Mfcc.UsableVideoFrames);
        Assert.Equal(1, prepared.Mfcc.UnscoredTrailingVideoFrames);
        Assert.Equal(2 * pixels, prepared.FacePixels.Length);
        Assert.All(prepared.FacePixels.Take(pixels), b => Assert.Equal(13f, b));
        Assert.All(prepared.FacePixels.Skip(pixels), b => Assert.Equal(249f, b));
    }

    [Fact]
    public void RejectsMouthSizeInsteadOfFullFaceAndMissingFrames()
    {
        Assert.Throws<ArgumentException>(() => TalkNetCandidateScorer.Prepare(new short[1280],
            new byte[2 * 96 * 96], 2, TestContext.Current.CancellationToken));
        Assert.Throws<ArgumentException>(() => TalkNetCandidateScorer.Prepare(new short[1280],
            new byte[112 * 112], 2, TestContext.Current.CancellationToken));
    }
}
