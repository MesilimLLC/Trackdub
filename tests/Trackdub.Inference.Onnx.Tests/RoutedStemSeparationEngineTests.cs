using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Runtime.Routing;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class RoutedStemSeparationEngineTests
{
    [Theory]
    [InlineData("sam-audio-small-tv-onnx")]
    [InlineData("tonythethompson/sam-audio-small-tv-onnx")]
    [InlineData("  SAM-AUDIO-SMALL-TV-ONNX  ")]
    public async Task Equivalent_small_tv_selections_require_the_requested_model(string selection)
    {
        var planner = new SmallTvSetupPlanner();
        var engine = new RoutedStemSeparationEngine(planner, [new UnusedAdapter()]);
        var request = new StemSeparationRequest("source.wav", "vocals.wav", "ambiance.wav",
            PreferredModelAlias: selection, Prompt: new("footsteps"));

        InvalidOperationException exception = await Assert.ThrowsAsync<InvalidOperationException>(() =>
            engine.SeparateAsync(request, null, TestContext.Current.CancellationToken));

        Assert.Contains("Install Small TV before separating.", exception.Message, StringComparison.Ordinal);
    }

    private sealed class SmallTvSetupPlanner : IRuntimePlanner
    {
        public Task<StageRuntimePlan> PlanAsync(StageRuntimePlanningRequest request, CancellationToken cancellationToken = default) =>
            Task.FromResult(request.RequirePreferredModelAlias
                ? new StageRuntimePlan
                {
                    Stage = RuntimeStage.Separation,
                    Status = StageRuntimePlanStatus.Blocked,
                    Fallback = new(RuntimePlanFallbackCode.NoCompatibleVariant, "Install Small TV before separating."),
                }
                : new StageRuntimePlan
                {
                    Stage = RuntimeStage.Separation,
                    Status = StageRuntimePlanStatus.Ready,
                    ModelId = "spleeter",
                });
    }

    private sealed class UnusedAdapter : IStemSeparationEngineAdapter
    {
        public string EngineFamily => "sam-audio";

        public Task<StemSeparationResult> SeparateAsync(StemSeparationRequest request, IProgress<StemSeparationProgress>? progress,
            CancellationToken cancellationToken) => throw new NotSupportedException();

        public Task<StemSeparationResult> SeparateAsync(StemSeparationRequest request, StageRuntimePlan plan,
            IProgress<StemSeparationProgress>? progress, CancellationToken cancellationToken) => throw new NotSupportedException();
    }
}
