using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Onnx.SamAudio;

namespace Trackdub.Inference.Onnx.Tests.SamAudio;

public sealed class SamAudioVisualFallbackTests
{
    [Fact]
    public void Creates_text_only_fallback_from_the_resolved_generic_visual_prompt()
    {
        var prompt = new StemSeparationPrompt(null, new StemSeparationVideoPrompt([new(0d, "unused")]));

        StemSeparationPrompt? fallback = SamAudioVisualFallback.CreateTextOnly(prompt);

        Assert.NotNull(fallback);
        Assert.Null(fallback.Video);
        Assert.Equal("A person speaking", fallback.Text);
    }

    [Fact]
    public void Explicit_visual_only_fallback_uses_generic_speech_not_empty_text()
    {
        var prompt = new StemSeparationPrompt("", new StemSeparationVideoPrompt([new(0d, "unused")]));

        StemSeparationPrompt? fallback = SamAudioVisualFallback.CreateTextOnly(prompt);

        Assert.NotNull(fallback);
        Assert.Equal("speech", fallback.Text);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("footsteps")]
    public void No_visual_frames_means_no_fallback_is_needed(string? text)
    {
        var prompt = new StemSeparationPrompt(text, new StemSeparationVideoPrompt([]));

        Assert.Null(SamAudioVisualFallback.CreateTextOnly(prompt));
        Assert.Null(SamAudioVisualFallback.CreateTextOnly(null));
    }
}
