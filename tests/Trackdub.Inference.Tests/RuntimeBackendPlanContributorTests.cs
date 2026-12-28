using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Tests;

public sealed class RuntimeBackendPlanContributorTests
{
    private static readonly StageRuntimePlanningRequest Request = new(RuntimeStage.Asr, "explicit-model");

    [Fact]
    public async Task NoContributors_PreservesManifestPlanAndRequest()
    {
        var fallback = new FallbackPlanner();
        var planner = new CompositeRuntimePlanner(fallback, []);

        StageRuntimePlan plan = await planner.PlanAsync(Request, TestContext.Current.CancellationToken);

        Assert.Same(fallback.Plan, plan);
        Assert.Same(Request, fallback.LastRequest);
    }

    [Fact]
    public async Task Contributors_AreOrderedByPriorityThenBackendIdAndStopOnFirstClaim()
    {
        var calls = new List<string>();
        var fallback = new FallbackPlanner();
        StageRuntimePlan claimed = CreatePlan("beta", StageRuntimePlanStatus.Ready);
        var planner = new CompositeRuntimePlanner(fallback,
        [
            new Contributor("last", 300, calls, CreatePlan("last", StageRuntimePlanStatus.Ready)),
            new Contributor("beta", 200, calls, claimed),
            new Contributor("alpha", 200, calls),
            new Contributor("first", 100, calls),
        ]);

        StageRuntimePlan plan = await planner.PlanAsync(Request, TestContext.Current.CancellationToken);

        Assert.Same(claimed, plan);
        Assert.Equal(["first", "alpha", "beta"], calls);
        Assert.Null(fallback.LastRequest);
    }

    [Theory]
    [InlineData(StageRuntimePlanStatus.Blocked)]
    [InlineData(StageRuntimePlanStatus.DownloadRequired)]
    public async Task ClaimedNonReadyPlan_DoesNotFallBack(StageRuntimePlanStatus status)
    {
        var calls = new List<string>();
        var fallback = new FallbackPlanner();
        StageRuntimePlan claimed = CreatePlan("native", status);
        var planner = new CompositeRuntimePlanner(fallback,
        [
            new Contributor("native", 100, calls, claimed),
            new Contributor("alternate", 200, calls, CreatePlan("alternate", StageRuntimePlanStatus.Ready)),
        ]);

        Assert.Same(claimed, await planner.PlanAsync(Request, TestContext.Current.CancellationToken));
        Assert.Equal(["native"], calls);
        Assert.Null(fallback.LastRequest);
    }

    [Fact]
    public async Task AllContributorsDecline_DelegatesToManifestPlanner()
    {
        var calls = new List<string>();
        var fallback = new FallbackPlanner();
        var planner = new CompositeRuntimePlanner(fallback, [new Contributor("native", 100, calls)]);

        Assert.Same(fallback.Plan, await planner.PlanAsync(Request, TestContext.Current.CancellationToken));
        Assert.Equal(["native"], calls);
        Assert.Same(Request, fallback.LastRequest);
    }

    [Theory]
    [InlineData("", "native")]
    [InlineData(" native", "other")]
    [InlineData("native", "NATIVE")]
    public void InvalidOrDuplicateBackendIds_AreRejected(string first, string second)
    {
        Assert.Throws<ArgumentException>(() => new CompositeRuntimePlanner(new FallbackPlanner(),
        [
            new Contributor(first, 100, []),
            new Contributor(second, 200, []),
        ]));
    }

    [Fact]
    public async Task ContributorCannotClaimAnotherBackendOrStage()
    {
        var fallback = new FallbackPlanner();
        var wrongBackend = new CompositeRuntimePlanner(fallback,
            [new Contributor("native", 100, [], CreatePlan("other", StageRuntimePlanStatus.Ready))]);
        var wrongStage = new CompositeRuntimePlanner(fallback,
            [new Contributor("native", 100, [], CreatePlan("native", StageRuntimePlanStatus.Ready) with { Stage = RuntimeStage.Tts })]);

        await Assert.ThrowsAsync<InvalidOperationException>(() => wrongBackend.PlanAsync(Request, TestContext.Current.CancellationToken));
        await Assert.ThrowsAsync<InvalidOperationException>(() => wrongStage.PlanAsync(Request, TestContext.Current.CancellationToken));
        Assert.Null(fallback.LastRequest);
    }

    [Fact]
    public async Task Cancellation_DoesNotInvokeContributorsOrFallback()
    {
        var calls = new List<string>();
        var fallback = new FallbackPlanner();
        var planner = new CompositeRuntimePlanner(fallback, [new Contributor("native", 100, calls)]);
        using var cancellation = new CancellationTokenSource();
        cancellation.Cancel();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => planner.PlanAsync(Request, cancellation.Token));
        Assert.Empty(calls);
        Assert.Null(fallback.LastRequest);
    }

    [Fact]
    public void InvalidatingComposite_RefreshesEachContributorAndFallback()
    {
        var fallback = new FallbackPlanner();
        var a = new Contributor("a", 100, []);
        var b = new Contributor("b", 200, []);
        var planner = new CompositeRuntimePlanner(fallback, [b, a]);

        planner.InvalidatePlanCache();

        Assert.Equal(1, a.Invalidations);
        Assert.Equal(1, b.Invalidations);
        Assert.Equal(1, fallback.Invalidations);
    }

    private static StageRuntimePlan CreatePlan(string backend, StageRuntimePlanStatus status) =>
        new() { Stage = RuntimeStage.Asr, BackendId = backend, Status = status };

    private sealed class Contributor(string backendId, int priority, List<string> calls, StageRuntimePlan? plan = null)
        : IRuntimeBackendPlanContributor
    {
        public string BackendId => backendId;
        public int Priority => priority;
        public int Invalidations { get; private set; }

        public Task<StageRuntimePlan?> TryPlanAsync(StageRuntimePlanningRequest request, CancellationToken cancellationToken = default)
        {
            Assert.Same(Request, request);
            calls.Add(BackendId);
            return Task.FromResult(plan);
        }

        public void InvalidatePlanCache() => Invalidations++;
    }

    private sealed class FallbackPlanner : IRuntimePlanner
    {
        public StageRuntimePlan Plan { get; } = CreatePlan(RuntimeBackendIds.Onnx, StageRuntimePlanStatus.Ready);
        public StageRuntimePlanningRequest? LastRequest { get; private set; }
        public int Invalidations { get; private set; }

        public Task<StageRuntimePlan> PlanAsync(StageRuntimePlanningRequest request, CancellationToken cancellationToken = default)
        {
            LastRequest = request;
            return Task.FromResult(Plan);
        }

        public void InvalidatePlanCache() => Invalidations++;
    }
}
