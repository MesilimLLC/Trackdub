using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Onnx.SamAudio;

namespace Trackdub.Inference.Onnx.Tests.SamAudio;

public sealed class SamAudioTemporalAnchorTests
{
    private static StemSeparationTemporalPrompt Prompt(params StemSeparationAnchor[] spans) =>
        new(new string('a', 64), 10000, spans);

    [Fact]
    public void AuthorClockClipsAtWindowAndUsesCeilingForBothBoundaries()
    {
        var prompt = Prompt(new StemSeparationAnchor(1921, 5761, StemSeparationAnchorKind.Include),
            new(7680, 10000, StemSeparationAnchorKind.Exclude));
        var tensors = SamAudioTemporalAnchors.Align(prompt, 1920, 7680, 4);
        Assert.Equal(new long[] { 0, 3, 1, 2 }, tensors.Ids);
        Assert.Equal(new long[] { 0, 2, 2, 3 }, tensors.Alignment);
    }

    [Fact]
    public void EmptyWindowUsesNullAndPadsOnlyBeyondValidCodecFrames()
    {
        var tensors = SamAudioTemporalAnchors.Align(Prompt(new StemSeparationAnchor(7680, 10000, StemSeparationAnchorKind.Include)),
            0, 1921, 4);
        Assert.Equal(new long[] { 0, 3 }, tensors.Ids);
        Assert.Equal(new long[] { 0, 0, 1, 1 }, tensors.Alignment);
    }

    [Fact]
    public void OneHopSpanAlignsToExactlyOneFrame()
    {
        // A span of exactly one hop (1920 samples) covers exactly one codec frame
        // under the documented ceil-for-both-endpoints convention.
        var prompt = Prompt(new StemSeparationAnchor(1920, 3840, StemSeparationAnchorKind.Include));
        var tensors = SamAudioTemporalAnchors.Align(prompt, 0, 3840, 2);
        Assert.Equal(new long[] { 0, 3, 1 }, tensors.Ids);
        Assert.Equal(new long[] { 0, 2 }, tensors.Alignment);
    }

    [Fact]
    public void OppositeOverlappingSpansAreRejected()
    {
        Assert.Throws<ArgumentException>(() => SamAudioTemporalAnchors.Validate(
            Prompt(new StemSeparationAnchor(0, 5000, StemSeparationAnchorKind.Include), new(4000, 6000, StemSeparationAnchorKind.Exclude)), 10000));
    }

    [Fact]
    public void WrongDerivativeLengthIsRejected()
    {
        Assert.Throws<ArgumentException>(() => SamAudioTemporalAnchors.Validate(
            Prompt(new StemSeparationAnchor(0, 5000, StemSeparationAnchorKind.Include)), 9999));
    }
}
