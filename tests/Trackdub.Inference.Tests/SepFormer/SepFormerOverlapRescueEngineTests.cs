using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Audio;
using Trackdub.Inference.Onnx.Audio;
using Trackdub.Inference.Onnx.SepFormer;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Tests.SepFormer;

public sealed class SepFormerOverlapRescueEngineTests : IDisposable
{
    private readonly string tempDir = Path.Join(Path.GetTempPath(), $"sepformer-overlap-tests-{Guid.NewGuid():N}");

    public SepFormerOverlapRescueEngineTests() => Directory.CreateDirectory(tempDir);

    public void Dispose()
    {
        try { Directory.Delete(tempDir, recursive: true); }
        catch { /* best-effort */ }
    }

    [Fact]
    public async Task RescueAsync_WritesSourceCandidatePaths()
    {
        string regionPath = Path.Join(tempDir, "region.wav");
        string candidate0Path = Path.Join(tempDir, "candidate-0.wav");
        string candidate1Path = Path.Join(tempDir, "candidate-1.wav");

        await WriteSilenceWavAsync(regionPath, sampleRate: 16000, durationSamples: 800);

        float[] source0 = new float[800];
        float[] source1 = new float[800];

        var fakeSeparator = new CapturingSepFormerSeparator(
            new SepFormerSeparation(source0, source1, 16000, ChunkCount: 1));

        var plan = new StageRuntimePlan
        {
            Stage = RuntimeStage.OverlapRescue,
            Status = StageRuntimePlanStatus.Ready,
            EngineFamily = SepFormerOverlapRescueEngine.EngineFamilyName,
            ModelId = "tonythethompson/sepformer-whamr16k-onnx",
            ModelAlias = "sepformer",
            ModelEntryPath = Path.Join(tempDir, "sepformer.onnx"),
            ExecutionProvider = ExecutionProviderKind.Cpu
        };

        File.WriteAllText(plan.ModelEntryPath, "stub");

        var engine = new SepFormerOverlapRescueEngine(fakeSeparator);
        var request = new OverlapRescueRequest(
            regionPath,
            candidate0Path,
            candidate1Path,
            RegionStartSeconds: 1.0,
            RegionEndSeconds: 2.0,
            PreferredModelAlias: "sepformer");

        OverlapRescueResult result = await engine.RescueAsync(request, plan, progress: null, CancellationToken.None);

        Assert.True(File.Exists(candidate0Path));
        Assert.True(File.Exists(candidate1Path));
        Assert.Equal(16000, result.SampleRate);
        Assert.NotNull(engine.LastExecutionSummary);
    }

    [Fact]
    public async Task RescueAsync_ThrowsWhenPlanNotReady()
    {
        string regionPath = Path.Join(tempDir, "region-blocked.wav");
        await WriteSilenceWavAsync(regionPath, sampleRate: 16000, durationSamples: 160);

        var plan = new StageRuntimePlan
        {
            Stage = RuntimeStage.OverlapRescue,
            Status = StageRuntimePlanStatus.Blocked,
            EngineFamily = SepFormerOverlapRescueEngine.EngineFamilyName
        };

        var engine = new SepFormerOverlapRescueEngine(new CapturingSepFormerSeparator(
            new SepFormerSeparation([], [], 16000, 0)));

        var request = new OverlapRescueRequest(
            regionPath,
            Path.Join(tempDir, "c0.wav"),
            Path.Join(tempDir, "c1.wav"),
            RegionStartSeconds: 0,
            RegionEndSeconds: 0.5);

        var ex = await Assert.ThrowsAsync<InvalidOperationException>(() =>
            engine.RescueAsync(request, plan, progress: null, CancellationToken.None));

        Assert.Contains("not ready", ex.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public async Task RescueAsync_AttenuatesBothSourcesBeforePcm16PreservingRelativeLevels()
    {
        string region = Path.Join(tempDir, "gain-region.wav");
        string path0 = Path.Join(tempDir, "gain-0.wav");
        string path1 = Path.Join(tempDir, "gain-1.wav");
        await WriteSilenceWavAsync(region, 16000, 4);
        float[] src0 = [20f, -10f, 0f, 5f];
        float[] src1 = [2f, -1f, 0f, 0.5f];
        var engine = new SepFormerOverlapRescueEngine(new CapturingSepFormerSeparator(
            new SepFormerSeparation(src0, src1, 16000, 1)));
        var plan = new StageRuntimePlan
        {
            Stage = RuntimeStage.OverlapRescue,
            Status = StageRuntimePlanStatus.Ready,
            EngineFamily = SepFormerOverlapRescueEngine.EngineFamilyName,
            ModelEntryPath = Path.Join(tempDir, "sepformer.onnx"),
            ExecutionProvider = ExecutionProviderKind.Cpu
        };
        var result = await engine.RescueAsync(new OverlapRescueRequest(region, path0, path1, 0, 4d / 16000), plan, null, CancellationToken.None);
        Assert.True(result.Metadata!.ContainsKey("pcm16_output_gain"));
        using var output0 = await WaveAudioReader.ReadMonoPcm16Async(path0, CancellationToken.None);
        using var output1 = await WaveAudioReader.ReadMonoPcm16Async(path1, CancellationToken.None);
        float[] a = new float[4], b = new float[4];
        output0.ReadMonoSamples(0, a);
        output1.ReadMonoSamples(0, b);
        Assert.InRange(a[0], 0.998f, 0.9991f);
        Assert.InRange(b[0], 0.0998f, 0.1f);
        Assert.InRange(a[1], -0.5f, -0.499f);
        Assert.All(a.Concat(b), sample => Assert.True(Math.Abs(sample) < 1f));
    }

    [Fact]
    public void ApplyCommonPcm16Gain_RejectsNonFiniteAndDoesNotBoostQuietAudio()
    {
        float[] a = [0f, 0.1f], b = [0f, -0.2f];
        Assert.Equal(1f, SepFormerOverlapRescueEngine.ApplyCommonPcm16Gain(a, b));
        Assert.Equal(0.1f, a[1]);
        Assert.Equal(-0.2f, b[1]);
        Assert.Throws<InvalidDataException>(() => SepFormerOverlapRescueEngine.ApplyCommonPcm16Gain([float.NaN], b));
        Assert.Throws<InvalidDataException>(() => SepFormerOverlapRescueEngine.ApplyCommonPcm16Gain([float.PositiveInfinity], b));
    }

    private static async Task WriteSilenceWavAsync(string path, int sampleRate, int durationSamples)
    {
        float[] silence = new float[durationSamples];
        await WaveAudioWriter.WriteMonoPcm16Async(path, silence, sampleRate, CancellationToken.None);
    }

    private sealed class CapturingSepFormerSeparator(SepFormerSeparation? fixedResult) : ISepFormerSeparator
    {
        public SepFormerRegionRequest? LastRegionRequest { get; private set; }

        public Task<SepFormerSeparation> SeparateAsync(
            SepFormerSeparatorRequest request,
            IProgress<StemSeparationProgress>? progress,
            CancellationToken cancellationToken) =>
            Task.FromResult(fixedResult ?? new SepFormerSeparation(
                new float[request.Samples.Length],
                new float[request.Samples.Length],
                request.SampleRate,
                1));

        public Task<SepFormerSeparation> SeparateRegionAsync(
            SepFormerRegionRequest request,
            CancellationToken cancellationToken)
        {
            LastRegionRequest = request;
            SepFormerSeparation result = fixedResult ?? new SepFormerSeparation(
                new float[request.Samples.Length],
                new float[request.Samples.Length],
                request.SampleRate,
                1);

            return Task.FromResult(result);
        }
    }
}
