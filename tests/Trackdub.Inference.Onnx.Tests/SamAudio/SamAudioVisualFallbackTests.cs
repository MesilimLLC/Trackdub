using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Onnx.SamAudio;
using Trackdub.Inference.SamAudio;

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

    [Fact]
    public void Collapsed_visual_run_and_text_fallback_stay_within_three_passes_with_monotonic_progress()
    {
        var prompt = new StemSeparationPrompt(null, new StemSeparationVideoPrompt([new(0d, "unused")]));
        float[][] channels = [new float[30 * SamAudioModelConstants.SampleRate]];
        int stepsPerAttempt = SamAudioSeparationRunner.StepsPerAttempt(channels);
        List<StemSeparationProgress> reports = [];
        SamAudioProgressTracker tracker = new(
            new InlineProgress(reports.Add), stepsPerAttempt, SamAudioSeparationRunner.MaxAttempts + 1);
        CollapsingGraphs graphs = new();
        List<int> attemptBudgets = [];

        (SamAudioSeparation separation, Dictionary<string, string> metadata) =
            SamAudioOnnxSeparator.SeparateWithVisualFallback(prompt, isSmallTv: true, (p, maxAttempts) =>
            {
                attemptBudgets.Add(maxAttempts);
                return SamAudioSeparationRunner.RunWithProgress(
                    channels, graphs, tracker, maxAttempts, CancellationToken.None);
            });
        tracker.Complete();

        Assert.Equal([SamAudioSeparationRunner.MaxAttempts, 1], attemptBudgets);
        Assert.Equal(18, graphs.Decodes); // three attempts x six decoder chunks, never four attempts
        Assert.Equal(0f, separation.Bed[0][0]);
        Assert.Equal("text+visual", metadata["sam_audio_prompt_mode"]);
        Assert.Equal("text-only-also-collapsed", metadata["sam_audio_visual_fallback"]);
        SamAudioRunnerTests.AssertMonotonic(reports);
        Assert.Equal(stepsPerAttempt * (SamAudioSeparationRunner.MaxAttempts + 1), reports[^1].TotalChunks);
        Assert.Equal(reports[^1].TotalChunks, reports[^1].CompletedChunks);
        Assert.DoesNotContain(reports.Skip(1), report => report.CompletedChunks == 0);
    }

    private sealed class InlineProgress(Action<StemSeparationProgress> report) : IProgress<StemSeparationProgress>
    {
        public void Report(StemSeparationProgress value) => report(value);
    }

    private sealed class CollapsingGraphs : ISamAudioGraphs
    {
        public int Decodes { get; private set; }

        public float[] Encode(float[] paddedWave, CancellationToken cancellationToken) =>
            new float[paddedWave.Length / SamAudioModelConstants.HopLength * SamAudioModelConstants.FeatureChannels];

        public float[] Velocity(float time, float[] noisy, float[] features, CancellationToken cancellationToken) =>
            new float[noisy.Length];

        public (float[] Target, float[] Residual) Decode(
            float[] latent, int frames, float[] message, CancellationToken cancellationToken)
        {
            Decodes++;
            int samples = frames * SamAudioModelConstants.HopLength;
            return ([.. Enumerable.Repeat(1f, samples)], [.. Enumerable.Repeat(0f, samples)]);
        }
    }
}
