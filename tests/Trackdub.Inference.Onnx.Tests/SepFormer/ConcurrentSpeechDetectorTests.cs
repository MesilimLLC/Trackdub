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
        Assert.Equal(samples.Length, result.Frames[^1].EndSample);
        Assert.False(string.IsNullOrWhiteSpace(result.SelectedProvider));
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
        var spans = PyannoteOverlapDecoder.DecodeWindow(Array.ConvertAll(probabilities, MathF.Log), 5, 100, 50, 37, .5f, frames);
        Assert.Equal(new int?[] { 0, 1, 2, null }, frames.Select(f => f.EstimatedSpeakerCount));
        Assert.Equal(137, frames[^1].EndSample);
        Assert.Equal((120, 130), Assert.Single(spans));
        Assert.Equal(.7f, frames[2].OverlapProbability, 5);
    }
}
