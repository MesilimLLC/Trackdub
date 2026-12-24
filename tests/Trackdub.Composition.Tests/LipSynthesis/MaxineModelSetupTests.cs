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
/// A local Maxine install brings its own models, so setup must not ask for the LatentSync bundle first:
/// declining that download ends setup before the face models are offered.
/// </summary>
public sealed class MaxineModelSetupTests
{
    [Theory]
    [InlineData(true, null, false)]
    [InlineData(true, "nvidia-maxine-lipsync-es", false)]
    [InlineData(true, "latentsync-1.6", true)]
    [InlineData(false, null, true)]
    public async Task LatentSyncIsAskedForOnlyWhenItWouldRun(bool maxineAvailable, string? alias, bool asksForLatentSync)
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
            new StubEngine(NvidiaMaxineLipSynthesisEngine.ProviderIdValue, maxineAvailable),
            new StubEngine("latentsync-onnx", isAvailable: true),
        ]));
        await using ServiceProvider provider = services.BuildServiceProvider();
        await using AsyncServiceScope scope = provider.CreateAsyncScope();

        RequiredRuntimeModelStatus? missing = await scope.ServiceProvider.GetRequiredService<IRuntimeModelBootstrapService>()
            .GetRequiredModelStatusAsync(new RuntimeModelRequest(RuntimeStage.LipSynthesis, alias), TestContext.Current.CancellationToken);
        var selections = new RuntimeModelSelections(AsrModelOverride.Auto, false,
            new Dictionary<string, ExecutionProviderKind>(), LipSynthesisModelAlias: alias);
        PipelineReadinessReport report = await scope.ServiceProvider.GetRequiredService<IPipelineReadinessService>()
            .EvaluateAsync([RuntimeStage.LipSynthesis], selections, state: null, TestContext.Current.CancellationToken);

        Assert.Equal(asksForLatentSync, missing is not null);
        Assert.Equal(
            asksForLatentSync ? ReadinessState.DownloadRequired : ReadinessState.Ready,
            Assert.Single(report.Stages).Status);
    }

    private sealed class StubEngine(string providerId, bool isAvailable) : ILipSynthesisEngine
    {
        public bool IsAvailable => isAvailable;

        public bool IsExperimental => false;

        public string ProviderId => providerId;

        public string ModelId => providerId + "-model";

        public Task<LipSynthesisResult> SynthesizeTurnAsync(LipSynthesisRequest request, CancellationToken cancellationToken) =>
            throw new NotSupportedException();
    }
}
