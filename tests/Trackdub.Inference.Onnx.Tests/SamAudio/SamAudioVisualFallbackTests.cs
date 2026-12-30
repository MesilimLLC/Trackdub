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

    [Fact]
    public void Residual_health_checks_45db_boundary_silent_target_floor_and_empty_buffers()
    {
        Assert.Equal(0d, SamAudioResidualHealth.Rms([]));
        Assert.False(SamAudioResidualHealth.IsAnomalouslySilent([], []));

        // Silent target (below 1e-4 floor) must not trigger collapse even when residual is zero.
        Assert.False(SamAudioResidualHealth.IsAnomalouslySilent([5e-5f], [0f]));

        // Non-silent target with residual strictly below CollapseRatio triggers collapse;
        // residual at or above CollapseRatio is healthy.
        float belowBoundary = (float)(SamAudioResidualHealth.CollapseRatio * 0.99d);
        float aboveBoundary = (float)(SamAudioResidualHealth.CollapseRatio * 1.01d);
        Assert.True(SamAudioResidualHealth.IsAnomalouslySilent([1f], [belowBoundary]));
        Assert.False(SamAudioResidualHealth.IsAnomalouslySilent([1f], [aboveBoundary]));
    }

    [Fact]
    public void Visual_fallback_recovers_with_text_only_and_records_explicit_metadata()
    {
        var prompt = new StemSeparationPrompt(null, new StemSeparationVideoPrompt([new(0d, "unused")]));
        List<StemSeparationPrompt?> seenPrompts = [];

        (SamAudioSeparation separation, Dictionary<string, string> metadata) =
            SamAudioOnnxSeparator.SeparateWithVisualFallback(prompt, isSmallTv: true, p =>
            {
                seenPrompts.Add(p);
                return p?.Video is not null
                    ? new SamAudioSeparation([[1f]], [[0f]], 1, new Dictionary<string, string>(StringComparer.Ordinal)
                    {
                        [SamAudioSeparationRunner.SeedMetadataKey] = "2026",
                        [SamAudioSeparationRunner.ResidualRmsDbfsMetadataKey] = "-999.00",
                    })
                    : new SamAudioSeparation([[1f]], [[0.25f]], 1, new Dictionary<string, string>(StringComparer.Ordinal)
                    {
                        [SamAudioSeparationRunner.SeedMetadataKey] = "1234",
                        [SamAudioSeparationRunner.ResidualRmsDbfsMetadataKey] = "-12.04",
                    });
            });

        Assert.Equal(2, seenPrompts.Count);
        Assert.Null(seenPrompts[1]?.Video);
        Assert.Equal("A person speaking", seenPrompts[1]?.Text);
        Assert.Equal(0.25f, separation.Bed[0][0]);
        Assert.Equal("text-only-fallback", metadata["sam_audio_prompt_mode"]);
        Assert.Equal("native-residual-anomalously-silent", metadata["sam_audio_visual_fallback_reason"]);
        Assert.Equal("A person speaking", metadata["sam_audio_visual_fallback_text"]);
        Assert.Equal("2026", metadata["sam_audio_visual_seed"]);
        Assert.Equal("-999.00", metadata["sam_audio_visual_residual_rms_dbfs"]);
    }

    [Fact]
    public void Visual_fallback_keeps_primary_when_text_only_also_collapses()
    {
        var prompt = new StemSeparationPrompt(null, new StemSeparationVideoPrompt([new(0d, "unused")]));
        SamAudioSeparation primary = new([[1f]], [[0f]], 1, new Dictionary<string, string>(StringComparer.Ordinal)
        {
            [SamAudioSeparationRunner.SeedMetadataKey] = "2026",
            [SamAudioSeparationRunner.ResidualRmsDbfsMetadataKey] = "-999.00",
        });

        (SamAudioSeparation separation, Dictionary<string, string> metadata) =
            SamAudioOnnxSeparator.SeparateWithVisualFallback(prompt, isSmallTv: true, p =>
                p?.Video is not null ? primary : new SamAudioSeparation([[1f]], [[0f]], 1));

        Assert.Same(primary, separation);
        Assert.Equal("text+visual", metadata["sam_audio_prompt_mode"]);
        Assert.Equal("text-only-also-collapsed", metadata["sam_audio_visual_fallback"]);
        Assert.Equal("2026", metadata["sam_audio_visual_seed"]);
    }

    [Fact]
    public void Explicit_visual_only_prompt_records_visual_only_mode()
    {
        var prompt = new StemSeparationPrompt("", new StemSeparationVideoPrompt([new(0d, "unused")]));

        (_, Dictionary<string, string> metadata) =
            SamAudioOnnxSeparator.SeparateWithVisualFallback(prompt, isSmallTv: true, _ =>
                new SamAudioSeparation([[1f]], [[0.25f]], 1));

        Assert.Equal("visual-only", metadata["sam_audio_prompt_mode"]);
    }
}
