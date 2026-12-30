using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.OverlapRescue;
using Trackdub.Inference.Onnx.Worker;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Tests.SepFormer;

public sealed class MultiSourceOverlapRescueTests
{
    [Fact]
    public void StitcherAlignsThreePermutedTracksAtTrueOverlap()
    {
        var random = new Random(29);
        float[] input = Enumerable.Range(0, 100).Select(_ => (float)random.NextDouble() - 0.5f).ToArray();
        float[][] tracks = [input, input.Reverse().ToArray(), input.Select((x, i) => i % 2 == 0 ? x : -x).ToArray()];
        int calls = 0;
        float[][] result = FixedWindowOverlapStitcher.Run(input, 40, 10, 3, (_, start) =>
        {
            float[][] block = tracks.Select(track =>
            {
                var output = new float[40];
                track.AsSpan(start, Math.Min(40, track.Length - start)).CopyTo(output);
                return output;
            }).ToArray();
            return calls++ == 0 ? block : [block[2], block[0], block[1]];
        }, true, CancellationToken.None, out bool warning);

        Assert.False(warning);
        Assert.Equal(3, result.Length);
        for (int index = 0; index < 3; index++)
        {
            Assert.All(result[index].Zip(tracks[index]), pair => Assert.InRange(Math.Abs(pair.First - pair.Second), 0f, 1e-6f));
        }
    }

    [Fact]
    public void StitcherMarksSilentPermutationAsAmbiguous()
    {
        float[][] silent = [new float[40], new float[40], new float[40]];
        (_, bool ambiguous) = FixedWindowOverlapStitcher.Align(silent, silent, 30, 10);
        Assert.True(ambiguous);
    }

    [Fact]
    public void StitcherRejectsMalformedOutput()
    {
        Assert.Throws<InvalidOperationException>(() =>
            FixedWindowOverlapStitcher.Run(new float[100], 40, 10, 3,
                (_, _) => [new float[40], new float[39], new float[40]],
                true, CancellationToken.None, out _));
    }

    [Fact]
    public void VisualTargetRequiresCompleteTimestampedCrops()
    {
        var target = new OverlapRescueTarget(Guid.NewGuid(), VisualTrackId: Guid.NewGuid(), MouthFrames: []);
        Assert.False(OverlapMouthFrames.TryRead(target, 16000, 16000, out float[]? frames, out string reason));
        Assert.Null(frames);
        Assert.Contains("missing", reason, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public async Task NativeAdaptersRejectWrongConditioningBeforeModelAccess()
    {
        var request = new OverlapRescueRequest("region.wav", "a.wav", "b.wav", 0, 4);
        var plan = new StageRuntimePlan
        {
            Stage = RuntimeStage.OverlapRescue,
            Status = StageRuntimePlanStatus.Ready,
            EngineFamily = Libri3MixOverlapRescueEngine.EngineFamilyName,
            ModelEntryPath = "not-a-model.onnx"
        };
        await Assert.ThrowsAsync<NotSupportedException>(() =>
            new Libri3MixOverlapRescueEngine().RescueAsync(request, plan, null, CancellationToken.None));
        await Assert.ThrowsAsync<NotSupportedException>(() =>
            new AvMossFormerOverlapRescueEngine().RescueAsync(request,
                plan with { EngineFamily = AvMossFormerOverlapRescueEngine.EngineFamilyName }, null, CancellationToken.None));
    }

    [Fact]
    public async Task RealLibri3Model_ProducesThreeNativeStems()
    {
        string? model = Environment.GetEnvironmentVariable("TRACKDUB_TEST_LIBRI3_ONNX");
        string? fixture = Environment.GetEnvironmentVariable("TRACKDUB_TEST_OVERLAP_AUDIO");
        Assert.SkipUnless(File.Exists(model) && File.Exists(fixture), "Opt-in prepared model and PCM16 fixture required.");
        string directory = Path.Join(Path.GetTempPath(), $"trackdub-multi-overlap-{Guid.NewGuid():N}");
        Directory.CreateDirectory(directory);
        try
        {
            string[] paths = Enumerable.Range(0, 3).Select(i => Path.Join(directory, $"candidate-{i}.wav")).ToArray();
            var request = new OverlapRescueRequest(fixture!, paths[0], paths[1], 0, 4)
            {
                Sources = paths.Select((path, i) => new OverlapRescueSourceRequest(i, path)).ToArray()
            };
            var plan = new StageRuntimePlan
            {
                Stage = RuntimeStage.OverlapRescue,
                Status = StageRuntimePlanStatus.Ready,
                EngineFamily = Libri3MixOverlapRescueEngine.EngineFamilyName,
                ModelEntryPath = model,
                ExecutionProvider = OptInProvider(),
                HasExplicitProviderPreference = true,
                RequirePreferredExecutionProvider = true
            };
            using var worker = CreateOptInWorker();
            var engine = new Libri3MixOverlapRescueEngine(worker);
            OverlapRescueResult result = await engine.RescueAsync(request, plan, null, TestContext.Current.CancellationToken);
            Assert.Equal(3, result.CandidateOutcomes!.Count);
            Assert.Equal(8000, result.SampleRate);
            Assert.All(paths, path => Assert.True(new FileInfo(path).Length > 44 && File.ReadAllBytes(path).Skip(44).Any(static value => value != 0)));
            Assert.Equal(OptInProvider().ToString(), engine.LastExecutionSummary!.SelectedProvider, ignoreCase: true);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }
    [Fact]
    public void VisualTargetRejectsModifiedMouthFrame()
    {
        string path = Path.Join(Path.GetTempPath(), $"trackdub-mouth-{Guid.NewGuid():N}.bin");
        try
        {
            byte[] pixels = new byte[96 * 96];
            File.WriteAllBytes(path, pixels);
            var target = new OverlapRescueTarget(Guid.NewGuid(), VisualTrackId: Guid.NewGuid(),
                MouthFrames: [new(0, path, new string('0', 64))]);
            Assert.False(OverlapMouthFrames.TryRead(target, 640, 16000, out _, out string reason));
            Assert.Contains("hash", reason, StringComparison.OrdinalIgnoreCase);
            target = target with
            {
                MouthFrames = [new(0, path, Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(pixels)))]
            };
            Assert.True(OverlapMouthFrames.TryRead(target, 640, 16000, out float[]? frames, out _));
            Assert.Equal(112 * 112, frames!.Length);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData(false, false)]
    [InlineData(true, false)]
    [InlineData(true, true)]
    public async Task RealVisualModel_RescuesVisibleTargetAndSkipsOffscreenTarget(bool falcon, bool single)
    {
        string? model = Environment.GetEnvironmentVariable(falcon ? "TRACKDUB_TEST_FALCON_ONNX" : "TRACKDUB_TEST_AV_MOSSFORMER_ONNX");
        string? fixture = Environment.GetEnvironmentVariable("TRACKDUB_TEST_AV_OVERLAP_AUDIO");
        string? framesRoot = Environment.GetEnvironmentVariable("TRACKDUB_TEST_AV_MOUTH_ROOT");
        Assert.SkipUnless(File.Exists(model) && File.Exists(fixture) && Directory.Exists(framesRoot),
            "Opt-in prepared model, PCM16 fixture and mouth frames required.");
        string directory = Path.Join(Path.GetTempPath(), $"trackdub-av-overlap-{Guid.NewGuid():N}");
        Directory.CreateDirectory(directory);
        try
        {
            OverlapRescueMouthFrame[] frames = Directory.GetFiles(framesRoot!, "*.bin")
                .OrderBy(static path => path, StringComparer.Ordinal)
                .Select((path, index) => new OverlapRescueMouthFrame(index / 25d, path,
                    Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(File.ReadAllBytes(path)))))
                .ToArray();
            string visible = Path.Join(directory, "visible.wav");
            string offscreen = Path.Join(directory, "offscreen.wav");
            var target = new OverlapRescueTarget(Guid.NewGuid(), VisualTrackId: Guid.NewGuid(), MouthFrames: frames);
            var request = new OverlapRescueRequest(fixture!, visible, single ? string.Empty : offscreen, 0, 4)
            {
                Sources = single
                    ? [new(0, visible, target)]
                    :
                    [
                        new(0, visible, target),
                        new(1, offscreen, new OverlapRescueTarget(Guid.NewGuid()))
                    ]
            };
            var plan = new StageRuntimePlan
            {
                Stage = RuntimeStage.OverlapRescue,
                Status = StageRuntimePlanStatus.Ready,
                EngineFamily = falcon ? FalconOverlapRescueEngine.EngineFamilyName : AvMossFormerOverlapRescueEngine.EngineFamilyName,
                ModelEntryPath = model,
                ExecutionProvider = OptInProvider(),
                HasExplicitProviderPreference = true,
                RequirePreferredExecutionProvider = true
            };
            using var worker = CreateOptInWorker();
            FixedWindowOverlapRescueEngine engine = falcon ? new FalconOverlapRescueEngine(worker) : new AvMossFormerOverlapRescueEngine(worker);
            OverlapRescueResult result = await engine.RescueAsync(request, plan, null, TestContext.Current.CancellationToken);
            Assert.Equal(OverlapRescueCandidateStatus.Completed, result.CandidateOutcomes![0].Status);
            if (single)
            {
                Assert.Single(result.CandidateOutcomes);
            }
            else
            {
                Assert.Equal(OverlapRescueCandidateStatus.Skipped, result.CandidateOutcomes[1].Status);
            }
            Assert.True(new FileInfo(visible).Length > 44 && File.ReadAllBytes(visible).Skip(44).Any(static value => value != 0));
            Assert.False(File.Exists(offscreen));
            Assert.Equal(OptInProvider().ToString(), engine.LastExecutionSummary!.SelectedProvider, ignoreCase: true);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }
    [Fact]
    public void FalconMouthProfileCenterCropsAndNormalizesPinnedFrames()
    {
        string path = Path.Join(Path.GetTempPath(), $"trackdub-falcon-mouth-{Guid.NewGuid():N}.bin");
        try
        {
            byte[] pixels = new byte[96 * 96];
            for (int y = 4; y < 92; y++)
            {
                pixels.AsSpan((y * 96) + 4, 88).Fill(200);
            }
            File.WriteAllBytes(path, pixels);
            var target = new OverlapRescueTarget(Guid.NewGuid(), VisualTrackId: Guid.NewGuid(),
                MouthFrames: [new(0, path, Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(pixels)))]);
            Assert.True(OverlapMouthFrames.TryRead(target, 640, 16000, out float[]? frames, out _, falcon: true));
            Assert.Equal(88 * 88, frames!.Length);
            Assert.All(frames, value => Assert.Equal(((200f / 255f) - 0.421f) / 0.165f, value, 5));
            float[] window = OverlapMouthFrames.Window(frames, 0, 32000, 16000, falcon: true);
            Assert.Equal(50 * 88 * 88, window.Length);
            Assert.Equal(frames[0], window[^1]);
        }
        finally
        {
            File.Delete(path);
        }
    }
    [Fact]
    public void SingleTargetWorkerPathsDoNotResolveAbsentSecondPath()
    {
        var request = new OverlapRescueRequest("input.wav", "output.wav", string.Empty, 0, 2)
        {
            Sources = [new(0, "output.wav", new OverlapRescueTarget(Guid.NewGuid()))]
        };
        OverlapRescueRequest worker = FixedWindowOverlapRescueEngine.WithFullPaths(request, request.GetSources());
        Assert.Empty(worker.SourceCandidate1OutputPath);
        Assert.Equal(Path.GetFullPath("output.wav"), Assert.Single(worker.GetSources()).OutputPath);
    }
    private static InferenceWorkerClient? CreateOptInWorker() =>
        OptInProvider() == ExecutionProviderKind.Cuda &&
        Environment.GetEnvironmentVariable("TRACKDUB_INFERENCE_WORKER_PATH") is { Length: > 0 } path
            ? new InferenceWorkerClient(path)
            : null;

    private static ExecutionProviderKind OptInProvider() =>
        Environment.GetEnvironmentVariable("TRACKDUB_TEST_OVERLAP_PROVIDER")?.ToLowerInvariant() switch
        {
            null or "cpu" => ExecutionProviderKind.Cpu,
            "cuda" => ExecutionProviderKind.Cuda,
            _ => throw new InvalidOperationException("The opt-in native overlap test supports CPU or CUDA.")
        };
}
