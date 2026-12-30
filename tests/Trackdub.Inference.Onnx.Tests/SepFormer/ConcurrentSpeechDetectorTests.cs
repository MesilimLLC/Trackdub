using Trackdub.Inference.Onnx.SepFormer;

namespace Trackdub.Inference.Onnx.Tests.SepFormer;

public sealed class ConcurrentSpeechDetectorTests
{
    [Fact]
    public async Task Rejects_empty_audio_and_invalid_samples_during_window_copy()
    {
        var error = await Assert.ThrowsAsync<ArgumentException>(() =>
            ConcurrentSpeechDetector.DetectAsync(new(), [], TestContext.Current.CancellationToken));
        Assert.Contains("empty", error.Message);
        Assert.Throws<ArgumentException>(() => SepFormerOnnxSeparator.CopyFiniteSamples([0, float.NaN], new float[2]));
        float[] padded = new float[3];
        SepFormerOnnxSeparator.CopyFiniteSamples([1, -1], padded);
        Assert.Equal(new float[] { 1, -1, 0 }, padded);
    }

    [Fact]
    public async Task Pooled_detector_runs_without_separation_and_clips_last_window()
    {
        string? model = Environment.GetEnvironmentVariable("TRACKDUB_TEST_OSD_MODEL");
        string? control = Environment.GetEnvironmentVariable("TRACKDUB_TEST_OSD_CONTROL_F32");
        Assert.SkipUnless(File.Exists(model) && File.Exists(control), "Requires the pinned OSD graph and an overlap control.");
        var plan = new Trackdub.Inference.Runtime.Planning.StageRuntimePlan
        {
            Stage = Trackdub.Domain.RuntimeStage.OverlapRescue,
            Status = Trackdub.Domain.StageRuntimePlanStatus.Ready,
            EngineFamily = "sepformer",
            ModelEntryPath = model,
            ExecutionProvider = Trackdub.Domain.ExecutionProviderKind.Cpu
        };
        float[] samples = System.Runtime.InteropServices.MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(control)).ToArray();
        Array.Resize(ref samples, samples.Length + 300);
        var result = await ConcurrentSpeechDetector.DetectAsync(plan, samples, TestContext.Current.CancellationToken);
        Assert.NotEmpty(result.RawOverlapSamples);
        Assert.Contains(result.Frames, frame => frame.EstimatedSpeakerCount == 2);
        Assert.Equal(360, result.Frames[0].StartSample);
        Assert.Equal(samples.Length, result.Frames[^1].EndSample);
        Assert.All(result.Frames.Zip(result.Frames.Skip(1)), pair =>
            Assert.Equal(pair.First.EndSample, pair.Second.StartSample));
        Assert.Equal(new[] { (0, 360) }, result.UnscoredSampleRanges);
        Assert.False(string.IsNullOrWhiteSpace(result.SelectedProvider));

        var full = await ConcurrentSpeechDetector.DetectAsync(plan, samples[..160000], TestContext.Current.CancellationToken);
        Assert.Equal(159390, full.Frames[^1].EndSample);
        Assert.Equal(new[] { (0, 360), (159390, 160000) }, full.UnscoredSampleRanges);

        var shortResult = await ConcurrentSpeechDetector.DetectAsync(plan, samples[..700], TestContext.Current.CancellationToken);
        Assert.Equal(new[] { (0, 360) }, shortResult.UnscoredSampleRanges);
        Assert.Equal(700, shortResult.Frames[^1].EndSample);

        var tooShort = await ConcurrentSpeechDetector.DetectAsync(plan, samples[..360], TestContext.Current.CancellationToken);
        Assert.Empty(tooShort.Frames);
        Assert.Empty(tooShort.RawOverlapSamples);
        Assert.Equal(new[] { (0, 360) }, tooShort.UnscoredSampleRanges);
    }

    [Fact]
    public void Estimates_count_mass_without_assigning_identities_or_counting_padded_tail()
    {
        float[] probabilities =
        [
            1, 0, 0, 0, 0, 0, 0,
            0, .3f, .3f, .4f, 0, 0, 0,
            .1f, 0, .1f, .1f, .2f, .2f, .3f,
            .3f, .4f, 0, 0, .3f, 0, 0,
            0, 0, 0, 0, 1, 0, 0
        ];
        var frames = new List<ConcurrentSpeechFrame>();
        var full = new float[589 * 7];
        probabilities.CopyTo(full, 0);
        for (int frame = 5; frame < 589; frame++)
        {
            full[frame * 7] = 1;
        }

        var spans = PyannoteOverlapDecoder.DecodeWindow(Array.ConvertAll(full, MathF.Log), 589, 100, 160000, 1300, .5f, frames);
        Assert.Equal(new int?[] { 0, 1, 2, null }, frames.Select(f => f.EstimatedSpeakerCount));
        Assert.Equal(1400, frames[^1].EndSample);
        Assert.Equal((1000, 1270), Assert.Single(spans));
        Assert.Equal(.7f, frames[2].OverlapProbability, 5);
    }
}
