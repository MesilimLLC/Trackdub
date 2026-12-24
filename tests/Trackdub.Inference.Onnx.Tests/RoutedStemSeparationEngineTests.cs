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

    [Fact]
    public async Task Prompt_on_a_non_small_tv_runnable_plan_is_rejected_before_adapter_dispatch()
    {
        var adapter = new RecordingAdapter();
        var engine = new RoutedStemSeparationEngine(new RunnablePlanner("spleeter"), [adapter]);
        var request = new StemSeparationRequest("source.wav", "vocals.wav", "ambiance.wav", Prompt: new("footsteps"));

        InvalidOperationException exception = await Assert.ThrowsAsync<InvalidOperationException>(() =>
            engine.SeparateAsync(request, null, TestContext.Current.CancellationToken));

        Assert.Contains("does not support custom prompts", exception.Message, StringComparison.Ordinal);
        Assert.Equal(0, adapter.CallCount);
    }

    [Fact]
    public async Task Prompt_on_a_small_tv_runnable_plan_reaches_the_adapter_with_the_prompt()
    {
        var adapter = new RecordingAdapter();
        var engine = new RoutedStemSeparationEngine(new RunnablePlanner("sam-audio-small-tv-onnx"), [adapter]);
        var prompt = new StemSeparationPrompt("footsteps");
        var request = new StemSeparationRequest("source.wav", "vocals.wav", "ambiance.wav",
            PreferredModelAlias: "sam-audio-small-tv-onnx", Prompt: prompt);

        await engine.SeparateAsync(request, null, TestContext.Current.CancellationToken);

        Assert.Equal(1, adapter.CallCount);
        Assert.Same(prompt, adapter.LastRequest?.Prompt);
    }

    private sealed class RunnablePlanner(string modelId) : IRuntimePlanner
    {
        public Task<StageRuntimePlan> PlanAsync(StageRuntimePlanningRequest request, CancellationToken cancellationToken = default) =>
            Task.FromResult(new StageRuntimePlan
            {
                Stage = RuntimeStage.Separation,
                Status = StageRuntimePlanStatus.Ready,
                EngineFamily = "sam-audio",
                ModelId = modelId,
            });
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

    private sealed class RecordingAdapter : IStemSeparationEngineAdapter
    {
        public int CallCount { get; private set; }

        public StemSeparationRequest? LastRequest { get; private set; }

        public string EngineFamily => "sam-audio";

        public Task<StemSeparationResult> SeparateAsync(StemSeparationRequest request, IProgress<StemSeparationProgress>? progress,
            CancellationToken cancellationToken) => throw new NotSupportedException();

        public Task<StemSeparationResult> SeparateAsync(StemSeparationRequest request, StageRuntimePlan plan,
            IProgress<StemSeparationProgress>? progress, CancellationToken cancellationToken)
        {
            CallCount++;
            LastRequest = request;
            return Task.FromResult(new StemSeparationResult(1.0, 48000, 2));
        }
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
