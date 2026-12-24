using Microsoft.Extensions.DependencyInjection;
using Trackdub.Application.LipSynthesis;
using Trackdub.Application.Pipeline;
using Trackdub.Application.Transcripts;
using Trackdub.Composition.LipSynthesis;
using Trackdub.Contracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Domain.StageRuns;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Media.LipSynthesis.NvidiaMaxine;
using Trackdub.TestDoubles;

namespace Trackdub.Composition.Tests.LipSynthesis;

/// <summary>
/// The lip-synthesis stage skips every turn without the face models, so readiness must ask for them
/// even when LatentSync itself is installed.
/// </summary>
public sealed class LipSynthesisCompanionReadinessTests
{
    [Theory]
    [InlineData(false, false, LipSynthesisModelRequirements.FaceDetectorManifestAlias)]
    [InlineData(false, true, LipSynthesisModelRequirements.FaceDetectorManifestAlias)]
    [InlineData(true, false, LipSynthesisModelRequirements.FaceLandmarksManifestAlias)]
    public async Task MissingFaceModel_RequiresDownload(bool detector, bool landmarks, string firstMissingModel)
    {
        await using var host = new ReadinessHost { DetectorInstalled = detector, LandmarksInstalled = landmarks };

        StageReadiness stage = await host.EvaluateAsync();

        Assert.Equal(StageNames.LipSynthesis, stage.StageName);
        Assert.Equal(ReadinessState.DownloadRequired, stage.Status);
        Assert.Equal("download", stage.ResolveAction);
        Assert.Equal(firstMissingModel, stage.ModelId);
        Assert.Equal("latentsync-1.6", stage.ModelAlias);
        Assert.Equal(!detector, stage.Detail!.Contains(LipSynthesisModelRequirements.FaceDetectorManifestAlias, StringComparison.Ordinal));
        Assert.Equal(!landmarks, stage.Detail.Contains(LipSynthesisModelRequirements.FaceLandmarksManifestAlias, StringComparison.Ordinal));
    }

    [Fact]
    public async Task UnverifiedLatentSync_StillRequiresMissingFaceModels()
    {
        await using var host = new ReadinessHost { ExecutionProvider = ExecutionProviderKind.Cuda };

        Assert.Equal(ReadinessState.DownloadRequired, (await host.EvaluateAsync()).Status);

        host.DetectorInstalled = host.LandmarksInstalled = true;
        Assert.Equal(ReadinessState.Unverified, (await host.EvaluateAsync()).Status);
    }

    [Fact]
    public async Task FaceModelChanges_AreSeenWithoutInvalidatingTheCache()
    {
        await using var host = new ReadinessHost { DetectorInstalled = true, LandmarksInstalled = true };
        Assert.Equal(ReadinessState.Ready, (await host.EvaluateAsync()).Status);

        host.DetectorInstalled = false;
        Assert.Equal(ReadinessState.DownloadRequired, (await host.EvaluateAsync()).Status);

        host.DetectorInstalled = true;
        Assert.Equal(ReadinessState.Ready, (await host.EvaluateAsync()).Status);
        Assert.Equal(1, host.PlanCalls);
    }

    [Fact]
    public async Task BlockedLatentSync_KeepsItsOwnReason()
    {
        await using var host = new ReadinessHost
        {
            PlanStatus = StageRuntimePlanStatus.Blocked,
            Fallback = new RuntimePlanFallback(RuntimePlanFallbackCode.CommercialSafeExcluded),
        };

        Assert.Equal(ReadinessState.CommercialBlocked, (await host.EvaluateAsync()).Status);
    }

    [Fact]
    public async Task OtherStages_IgnoreTheFaceModels()
    {
        await using var host = new ReadinessHost();

        Assert.Equal(ReadinessState.Ready, (await host.EvaluateAsync(RuntimeStage.LipSync)).Status);
    }

    [Theory]
    [InlineData(null, ReadinessState.Ready)]
    [InlineData("nvidia-maxine-lipsync-es", ReadinessState.Ready)]
    [InlineData("latentsync-1.6", ReadinessState.DownloadRequired)]
    public async Task MaxineInstalled_AsksForFaceModelsOnlyWhenLatentSyncIsSelected(string? alias, ReadinessState expected)
    {
        await using var host = new ReadinessHost { MaxineInstalled = true, Alias = alias };

        Assert.Equal(expected, (await host.EvaluateAsync()).Status);
    }

    private sealed class ReadinessHost : IAsyncDisposable
    {
        private readonly ServiceProvider provider;

        public ReadinessHost()
        {
            var services = new ServiceCollection();
            services.AddTrackdub();
            services.AddSingleton<IRuntimePlanner>(new FakeRuntimePlanner { PlanHandler = Plan });
            services.AddSingleton<ILipSynthesisEngine>(new PreferredLipSynthesisEngine(
            [
                new StubEngine(NvidiaMaxineLipSynthesisEngine.ProviderIdValue, () => MaxineInstalled),
                new StubEngine("latentsync-onnx", () => true),
            ]));
            services.AddSingleton<IFaceDetector>(new StubDetector(() => DetectorInstalled));
            services.AddSingleton<IFaceLandmarkProvider>(new StubLandmarks(() => LandmarksInstalled));
            provider = services.BuildServiceProvider();
        }

        public bool DetectorInstalled { get; set; }

        public bool LandmarksInstalled { get; set; }

        public bool MaxineInstalled { get; init; }

        public string? Alias { get; init; }

        public StageRuntimePlanStatus PlanStatus { get; init; } = StageRuntimePlanStatus.Ready;

        public RuntimePlanFallback? Fallback { get; init; }

        public ExecutionProviderKind ExecutionProvider { get; init; } = ExecutionProviderKind.Cpu;

        public int PlanCalls { get; private set; }

        public async Task<StageReadiness> EvaluateAsync(RuntimeStage stage = RuntimeStage.LipSynthesis)
        {
            var selections = new RuntimeModelSelections(AsrModelOverride.Auto, false,
                new Dictionary<string, ExecutionProviderKind>(), LipSynthesisModelAlias: Alias);
            PipelineReadinessReport report = await provider.GetRequiredService<IPipelineReadinessService>()
                .EvaluateAsync([stage], selections, state: null, TestContext.Current.CancellationToken);
            return Assert.Single(report.Stages);
        }

        public ValueTask DisposeAsync() => provider.DisposeAsync();

        private StageRuntimePlan Plan(StageRuntimePlanningRequest request)
        {
            PlanCalls++;
            return new StageRuntimePlan
            {
                Stage = request.Stage,
                Status = PlanStatus,
                ModelId = "ByteDance/LatentSync-1.6",
                ModelAlias = "latentsync-1.6",
                ExecutionProvider = ExecutionProvider,
                Fallback = Fallback,
            };
        }
    }

    private sealed class StubDetector(Func<bool> isInstalled) : IFaceDetector
    {
        public bool IsAvailable => isInstalled();

        public Task<FaceDetectionResult> DetectPrimaryFaceAsync(FaceAnalysisRequest request, CancellationToken cancellationToken) =>
            throw new NotSupportedException();
    }

    private sealed class StubLandmarks(Func<bool> isInstalled) : IFaceLandmarkProvider
    {
        public bool IsAvailable => isInstalled();

        public Task<FaceLandmarkResult> DetectLandmarksAsync(FaceAnalysisRequest request, CancellationToken cancellationToken) =>
            throw new NotSupportedException();
    }

    private sealed class StubEngine(string providerId, Func<bool> isInstalled) : ILipSynthesisEngine
    {
        public bool IsAvailable => isInstalled();

        public bool IsExperimental => false;

        public string ProviderId => providerId;

        public string ModelId => providerId + "-model";

        public Task<LipSynthesisResult> SynthesizeTurnAsync(LipSynthesisRequest request, CancellationToken cancellationToken) =>
            throw new NotSupportedException();
    }
}
