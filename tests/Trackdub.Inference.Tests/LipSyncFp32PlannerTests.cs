using Trackdub.Domain;
using Trackdub.Inference.Onnx.Runtime.Planning;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.TestDoubles;

namespace Trackdub.Inference.Tests;

/// <summary>
/// Regression tests for Devin 6iB: the FP32 forced aligner (engine family
/// onnx-qwen-forced-aligner, no phoneme timings) must not bypass the LipSync
/// engine-family allowlist (onnx-ctc-phoneme-aligner) via explicit alias selection.
/// LipSync always requires phoneme timings, which the Qwen aligners do not provide.
/// </summary>
public sealed class LipSyncFp32PlannerTests
{
    [Fact]
    public async Task LipSync_explicit_fp32_alias_is_blocked_not_substituted()
    {
        RuntimePlanner planner = CreatePlanner();

        // Explicitly require the FP32 aligner by its alias for the LipSync stage.
        // Because AllowExplicitEngineFamilyOverride=false for LipSync, the FP32 entry
        // is excluded by the engine-family gate. FilterPreferredModelAliasEntries then
        // finds no match, and the planner must return Blocked (NoCompatibleVariant)
        // rather than silently substituting the wav2vec2 phoneme aligner.
        StageRuntimePlan plan = await planner.PlanAsync(
            new StageRuntimePlanningRequest(
                RuntimeStage.LipSync,
                PreferredModelAlias: "qwen3-forced-aligner-0.6b-fp32-onnx",
                RequirePreferredModelAlias: true));

        Assert.Equal(StageRuntimePlanStatus.Blocked, plan.Status);
        Assert.NotEqual("qwen3-forced-aligner-0.6b-fp32-onnx", plan.ModelId);
        Assert.NotNull(plan.Fallback);
        Assert.Equal(RuntimePlanFallbackCode.NoCompatibleVariant, plan.Fallback.Code);
    }

    [Fact]
    public async Task LipSync_automatic_planning_selects_phoneme_aligner_not_fp32()
    {
        RuntimePlanner planner = CreatePlanner();

        // Automatic planning (RequirePreferredModelAlias=false): the FP32 entry is
        // excluded by the engine-family gate, and the planner may fall back to the
        // phoneme-capable wav2vec2 aligner. Since it is not cached, the status is
        // DownloadRequired.
        StageRuntimePlan plan = await planner.PlanAsync(
            new StageRuntimePlanningRequest(RuntimeStage.LipSync));

        Assert.NotEqual("qwen3-forced-aligner-0.6b-fp32-onnx", plan.ModelId);
        Assert.Equal("wav2vec2-lv60-espeak-cv-ft-onnx", plan.ModelId);
        Assert.Equal(StageRuntimePlanStatus.DownloadRequired, plan.Status);
    }

    private static RuntimePlanner CreatePlanner()
    {
        Assert.True(
            BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error),
            error);
        Assert.NotNull(registry);

        var hardware = new FakeHardwareProfileProvider
        {
            Profile = new HardwareProfile(
                "windows", "x64",
                HasGpu: true,
                GpuDescription: "Test GPU",
                DedicatedVramMb: 24_576,
                TotalRamMb: 32_768),
        };
        var discovery = new FakeExecutionProviderDiscovery(
        [
            new ExecutionProviderAvailability(ExecutionProviderKind.Cpu, true),
            new ExecutionProviderAvailability(ExecutionProviderKind.Cuda, true),
            new ExecutionProviderAvailability(ExecutionProviderKind.DirectMl, true),
        ]);
        var smoke = new FakeExecutionProviderSmokeTester();
        return new RuntimePlanner(
            registry!,
            hardware,
            discovery,
            smoke,
            new InMemoryModelCacheInventory([]));
    }

    private sealed class FakeHardwareProfileProvider : IHardwareProfileProvider
    {
        public HardwareProfile Profile { get; init; } = new("windows", "x64", HasGpu: false);

        public Task<HardwareProfile> GetCurrentAsync(CancellationToken cancellationToken = default) =>
            Task.FromResult(Profile);
    }

    private sealed class FakeExecutionProviderDiscovery(
        IReadOnlyList<ExecutionProviderAvailability> availabilities) : IExecutionProviderDiscovery
    {
        public Task<IReadOnlyList<ExecutionProviderAvailability>> DiscoverAsync(
            HardwareProfile hardwareProfile,
            CancellationToken cancellationToken = default) =>
            Task.FromResult(availabilities);
    }

    private sealed class FakeExecutionProviderSmokeTester : IExecutionProviderSmokeTester
    {
        public Task<ExecutionProviderSmokeTestResult> SmokeTestAsync(
            ExecutionProviderSmokeTestRequest request,
            CancellationToken cancellationToken = default) =>
            Task.FromResult(new ExecutionProviderSmokeTestResult(true));
    }
}
