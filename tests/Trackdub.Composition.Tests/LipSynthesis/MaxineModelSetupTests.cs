using Microsoft.Extensions.DependencyInjection;
using Trackdub.Application.Pipeline;
using Trackdub.Application.Transcripts;
using Trackdub.Contracts;
using Trackdub.Contracts.Licensing;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Composition.LipSynthesis;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Media.LipSynthesis.NvidiaMaxine;
using Trackdub.TestDoubles;

namespace Trackdub.Composition.Tests.LipSynthesis;

/// <summary>
/// A local Maxine install replaces the LatentSync bundle but still needs the face models, so setup must not
/// ask for LatentSync first: declining that download ends setup before the face models are offered.
/// </summary>
public sealed class MaxineModelSetupTests
{
    [Theory]
    [InlineData(true, null, true, false, ReadinessState.Ready)]
    [InlineData(true, null, false, false, ReadinessState.DownloadRequired)]
    [InlineData(true, "nvidia-maxine-lipsync-es", true, false, ReadinessState.Ready)]
    [InlineData(true, "nvidia-maxine-lipsync-es", false, false, ReadinessState.DownloadRequired)]
    [InlineData(true, "nvidia-maxine-lipsync", true, false, ReadinessState.Ready)]
    [InlineData(true, "nvidia-maxine-lipsync", false, false, ReadinessState.DownloadRequired)]
    [InlineData(true, "latentsync-1.6", true, true, ReadinessState.DownloadRequired)]
    [InlineData(false, null, true, true, ReadinessState.DownloadRequired)]
    public async Task LatentSyncIsAskedForOnlyWhenItWouldRun(
        bool maxineAvailable, string? alias, bool faceModelsInstalled, bool asksForLatentSync, ReadinessState expected)
    {
        var services = new ServiceCollection();
        services.AddTrackdub();
        services.AddSingleton<IRuntimePlanner>(new FakeRuntimePlanner
        {
            PlanHandler = request => new StageRuntimePlan
            {
                Stage = request.Stage,
                Status = StageRuntimePlanStatus.DownloadRequired,
                ModelId = "ByteDance/LatentSync-1.6",
                ModelAlias = "latentsync-1.6",
            },
        });
        services.AddSingleton<ILipSynthesisEngine>(new PreferredLipSynthesisEngine(
        [
            new StubLipSynthesisEngine(NvidiaMaxineLipSynthesisEngine.ProviderIdValue, () => maxineAvailable),
            new StubLipSynthesisEngine("latentsync-onnx", () => true),
        ]));
        services.AddSingleton<IFaceDetector>(new StubFaceDetector(() => faceModelsInstalled));
        services.AddSingleton<IFaceLandmarkProvider>(new StubFaceLandmarkProvider(() => faceModelsInstalled));
        await using ServiceProvider provider = services.BuildServiceProvider();
        await using AsyncServiceScope scope = provider.CreateAsyncScope();

        RequiredRuntimeModelStatus? missing = await scope.ServiceProvider.GetRequiredService<IRuntimeModelBootstrapService>()
            .GetRequiredModelStatusAsync(new RuntimeModelRequest(RuntimeStage.LipSynthesis, alias), TestContext.Current.CancellationToken);
        var selections = new RuntimeModelSelections(AsrModelOverride.Auto, false,
            new Dictionary<string, ExecutionProviderKind>(), LipSynthesisModelAlias: alias);
        PipelineReadinessReport report = await scope.ServiceProvider.GetRequiredService<IPipelineReadinessService>()
            .EvaluateAsync([RuntimeStage.LipSynthesis], selections, state: null, TestContext.Current.CancellationToken);

        Assert.Equal(asksForLatentSync, missing is not null);
        Assert.Equal(expected, Assert.Single(report.Stages).Status);
    }
}
