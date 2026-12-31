using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Audio;
using Trackdub.Inference.Ggml.AudioCpp;
using Trackdub.Inference.Ggml.SamAudio;
using Trackdub.Inference.Ggml.Tests.AudioCpp;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Inference.SamAudio;

namespace Trackdub.Inference.Ggml.Tests.SamAudio;

public sealed class SamAudioVulkanStemSeparationEngineTests : IDisposable
{
    private readonly string directory = Directory.CreateDirectory(Path.Join(Path.GetTempPath(), Guid.NewGuid().ToString("N"))).FullName;

    public void Dispose() => Directory.Delete(directory, recursive: true);

    [Fact]
    public async Task A_stereo_source_is_downmixed_to_one_official_mono_model_stream()
    {
        FakeSamAudioCppRuntime runtime = new();
        float[] left = [.. Enumerable.Repeat(1f, 4800)];
        float[] right = new float[4800];
        StemSeparationRequest request = Request(left, right);

        StemSeparationResult result = await SeparateAsync(runtime, request);

        float[] modelInput = Assert.Single(runtime.Inputs);
        Assert.Equal(4800, modelInput.Length);
        Assert.All(modelInput, sample => Assert.Equal(0.5f, sample, 1e-4f));
        Assert.Equal((1, 4800), Shape(request.VocalsOutputPath));
        Assert.Equal((1, 4800), Shape(request.AmbianceOutputPath));
        Assert.Equal(1, result.ChannelCount);
        Assert.Equal(1, result.ChannelCountOf("vocals"));
        Assert.Equal(1, result.ChannelCountOf("ambiance"));
        Assert.Equal(48000, result.SampleRate);
        Assert.Equal("vulkan", result.Metadata!["selected_provider"]);
        Assert.Equal("audiocpp", result.Metadata["runner"]);
        Assert.Equal("Test Radeon", result.Metadata["device"]);
        Assert.Equal([ModelPath], runtime.OpenedModels);
        Assert.Equal(1, runtime.Disposed);
    }

    [Fact]
    public async Task Stereo_44k_source_is_averaged_before_one_model_resample()
    {
        const int sourceRate = 44100;
        float[] left = [.. Enumerable.Range(0, sourceRate / 10).Select(static i => MathF.Sin(i * 0.173f) * 0.8f)];
        float[] right = [.. Enumerable.Range(0, sourceRate / 10).Select(static i => MathF.Cos(i * 0.097f) * 0.7f)];
        FakeSamAudioCppRuntime runtime = new();

        await SeparateAsync(runtime, Request(sourceRate, left, right));

        float[] modelInput = Assert.Single(runtime.Inputs);
        float[] sourceMean = left.Zip(right, static (l, r) => (Pcm16(l) + Pcm16(r)) * 0.5f).ToArray();
        float[] expected = AudioResampler.Resample(sourceMean, sourceRate, SamAudioConstants.SampleRate);
        Assert.Equal(expected, modelInput);
    }

    [Fact]
    public async Task Overlapping_windows_are_joined_without_changing_the_signal()
    {
        float[] wave = [.. Enumerable.Range(0, SamAudioVulkanSeparator.WindowSamples + 48000).Select(static i => 0.5f * MathF.Sin(i * 0.01f))];
        FakeSamAudioCppRuntime runtime = new();
        List<StemSeparationProgress> reports = [];

        SamAudioSeparation separated = await new SamAudioVulkanSeparator(runtime).SeparateAsync(
            new SamAudioSeparatorRequest(directory, Plan(), [wave]), new InlineProgress(reports.Add), TestContext.Current.CancellationToken);

        Assert.Equal(2, separated.WindowCount);
        Assert.Equal(wave.Length, separated.Speech[0].Length);
        Assert.All(wave.Zip(separated.Speech[0]), static pair => Assert.Equal(pair.First, pair.Second, 1e-4f));
        Assert.All(wave.Zip(separated.Bed[0]), static pair => Assert.Equal(-pair.First, pair.Second, 1e-4f));
        Assert.All(runtime.Runs, static run => Assert.Equal(("speech", 16), (run.Prompt, run.Steps)));
        Assert.Equal(3, reports.Count);
    }

    [Fact]
    public async Task Output_that_is_not_finite_fails_the_job_and_leaves_no_stems()
    {
        FakeSamAudioCppRuntime runtime = new()
        {
            Separate = static samples => new SamAudioCppStems([.. samples.Select(static _ => float.NaN)], samples),
        };
        StemSeparationRequest request = Request(new float[4800]);

        await Assert.ThrowsAsync<InvalidOperationException>(() => SeparateAsync(runtime, request));

        Assert.False(File.Exists(request.VocalsOutputPath));
        Assert.Equal(1, runtime.Disposed);
    }

    [Fact]
    public async Task Output_shorter_than_its_window_fails_the_job()
    {
        FakeSamAudioCppRuntime runtime = new() { Separate = static samples => new SamAudioCppStems(samples[1..], samples) };

        await Assert.ThrowsAsync<InvalidOperationException>(() => SeparateAsync(runtime, Request(new float[4800])));
    }

    [Fact]
    public async Task Cancelling_stops_before_the_next_window_and_frees_the_model()
    {
        using CancellationTokenSource cancellation = new();
        FakeSamAudioCppRuntime runtime = new()
        {
            Separate = samples =>
            {
                cancellation.Cancel();
                return new SamAudioCppStems(samples, samples);
            },
        };

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            SeparateAsync(runtime, Request(new float[4800], new float[4800]), cancellation.Token));

        Assert.Single(runtime.Runs);
        Assert.Equal(1, runtime.Disposed);
    }

    [Fact]
    public async Task The_run_summary_reports_the_backend_the_plan_named()
    {
        SamAudioVulkanStemSeparationEngine engine = new(new SamAudioVulkanSeparator(new FakeSamAudioCppRuntime()));

        await engine.SeparateAsync(
            Request(new float[4800]),
            Plan() with { BackendId = RuntimeBackendIds.Ggml, BackendVersion = "0.4.2" },
            null,
            TestContext.Current.CancellationToken);

        Assert.Equal(RuntimeBackendIds.Ggml, engine.LastExecutionSummary!.BackendId);
        Assert.Equal("0.4.2", engine.LastExecutionSummary.BackendVersion);
    }

    [Fact]
    public async Task A_plan_for_the_onnx_lane_is_rejected()
    {
        FakeSamAudioCppRuntime runtime = new();

        await Assert.ThrowsAsync<InvalidOperationException>(() => new SamAudioVulkanStemSeparationEngine(new SamAudioVulkanSeparator(runtime))
            .SeparateAsync(Request(new float[4800]), Plan() with { EngineFamily = "sam-audio" }, null, TestContext.Current.CancellationToken));

        Assert.Empty(runtime.OpenedModels);
    }

    private string ModelPath => Path.Join(directory, "model.gguf");

    private StageRuntimePlan Plan() => new()
    {
        Stage = RuntimeStage.Separation,
        Status = StageRuntimePlanStatus.Ready,
        EngineFamily = SamAudioVulkanStemSeparationEngine.EngineFamilyName,
        ExecutionProvider = ExecutionProviderKind.Vulkan,
        ModelEntryPath = ModelPath,
    };

    private Task<StemSeparationResult> SeparateAsync(
        FakeSamAudioCppRuntime runtime, StemSeparationRequest request, CancellationToken? cancellationToken = null) =>
        new SamAudioVulkanStemSeparationEngine(new SamAudioVulkanSeparator(runtime))
            .SeparateAsync(request, Plan(), null, cancellationToken ?? TestContext.Current.CancellationToken);

    private StemSeparationRequest Request(params float[][] channels) =>
        Request(SamAudioConstants.SampleRate, channels);

    private StemSeparationRequest Request(int sampleRate, params float[][] channels)
    {
        string source = Path.Join(directory, "source.wav");
        File.WriteAllBytes(source, WaveAudioWriter.EncodePcm16(channels, sampleRate));
        return new StemSeparationRequest(source, Path.Join(directory, "vocals.wav"), Path.Join(directory, "ambiance.wav"));
    }

    private static float Pcm16(float value) =>
        (short)Math.Clamp(value * 32767f, short.MinValue, short.MaxValue) / 32768f;

    /// <summary>Channel count and frames, from a canonical 44-byte 16-bit WAV header.</summary>
    private static (int Channels, int Frames) Shape(string path)
    {
        byte[] wav = File.ReadAllBytes(path);
        int channels = BitConverter.ToUInt16(wav, 22);
        return (channels, (wav.Length - 44) / sizeof(short) / channels);
    }

    private sealed class InlineProgress(Action<StemSeparationProgress> report) : IProgress<StemSeparationProgress>
    {
        public void Report(StemSeparationProgress value) => report(value);
    }
}
