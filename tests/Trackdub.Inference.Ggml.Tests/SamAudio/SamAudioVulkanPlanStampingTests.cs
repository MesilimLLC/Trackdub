using Trackdub.Contracts;
using Trackdub.Domain;
using Trackdub.Inference.Ggml.AudioCpp;
using Trackdub.Inference.Ggml.Runtime;
using Trackdub.Inference.Ggml.SamAudio;
using Trackdub.Inference.Ggml.Whisper;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Ggml.Tests.SamAudio;

public sealed class SamAudioVulkanPlanStampingTests
{
    private const string Family = SamAudioVulkanStemSeparationEngine.EngineFamilyName;
    private const string Version = "0.4.2";
    private static readonly string Sha = new('a', 64);
    private static readonly HardwareProfile Nvidia = new(
        "windows", "x64", true,
        GpuDriverVersion: "600.1",
        NvidiaGpuArchitecture: NvidiaGpuArchitectureBucket.Ada);

    [Theory]
    [InlineData(Family)]
    [InlineData("sam-audio-small-gguf")]
    public async Task Naming_it_labels_the_plan_ggml_with_the_audio_cpp_version(string alias)
    {
        StageRuntimePlan plan = (await Contributor(new(RunnablePlan())).TryPlanAsync(Request(alias), Token))!;

        Assert.Equal(RuntimeBackendIds.Ggml, plan.BackendId);
        Assert.Equal(Version, plan.BackendVersion);
        Assert.Equal(RuntimeAccelerationKind.Gpu, plan.PlannedAcceleration);
    }

    [Fact]
    public async Task A_blocked_named_request_is_ggml_and_keeps_the_planner_reason()
    {
        RuntimePlanFallback reason = new(RuntimePlanFallbackCode.ProviderUnavailable, "audio.cpp is not installed.");
        FakePlanner inner = new(RunnablePlan() with { Status = StageRuntimePlanStatus.Blocked, Fallback = reason });

        StageRuntimePlan plan = (await Contributor(inner).TryPlanAsync(Request(Family), Token))!;

        Assert.Equal(RuntimeBackendIds.Ggml, plan.BackendId);
        Assert.Equal(reason, plan.Fallback);
    }

    [Fact]
    public async Task A_planner_substitute_is_left_to_the_fallback_planner()
    {
        FakePlanner inner = new(RunnablePlan() with { EngineFamily = "spleeter", ExecutionProvider = ExecutionProviderKind.Cpu });

        Assert.Null(await Contributor(inner).TryPlanAsync(Request(Family), Token));
        Assert.False(inner.LastRequest!.RequirePreferredModelAlias);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("sam-audio")]
    [InlineData("spleeter")]
    public async Task Other_separation_requests_are_not_claimed(string? alias)
    {
        FakePlanner inner = new(RunnablePlan());

        Assert.Null(await Contributor(inner).TryPlanAsync(Request(alias), Token));
        Assert.Equal(0, inner.Calls);
    }

    [Theory]
    [InlineData(Version, StageRuntimePlanStatus.Verified)]
    [InlineData("0.0.1", StageRuntimePlanStatus.Ready)]
    public async Task Only_a_verdict_for_this_audio_cpp_version_verifies_the_plan(string recorded, StageRuntimePlanStatus expected)
    {
        VerdictStore verdicts = new();
        verdicts.RecordVerified(GgmlVulkanSmokeVerdicts.TryCreateKey(Sha, Nvidia, recorded)!);
        FakePlanner inner = new(RunnablePlan() with { Status = StageRuntimePlanStatus.Verified });

        StageRuntimePlan plan = (await Contributor(inner, verdicts).TryPlanAsync(Request(Family), Token))!;

        Assert.Equal(expected, plan.Status);
    }

    private static CancellationToken Token => TestContext.Current.CancellationToken;

    private static StageRuntimePlanningRequest Request(string? alias) =>
        new(RuntimeStage.Separation, PreferredModelAlias: alias);

    private static StageRuntimePlan RunnablePlan() => new()
    {
        Stage = RuntimeStage.Separation,
        Status = StageRuntimePlanStatus.Ready,
        EngineFamily = Family,
        ExecutionProvider = ExecutionProviderKind.Vulkan,
        ModelRevisionHash = Sha,
    };

    private static GgmlRuntimePlanContributor Contributor(FakePlanner inner, ISmokeVerdictStore? verdicts = null) =>
        new(
            inner,
            LoadRegistry(),
            new FakeWhisperProbe(),
            new FakeAudioCppProbe(),
            verdicts,
            new HardwareProvider());

    private static BundledModelManifestRegistry LoadRegistry()
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error), error);
        return registry!;
    }

    private sealed class FakePlanner(StageRuntimePlan plan) : IRuntimePlanner
    {
        public int Calls { get; private set; }
        public StageRuntimePlanningRequest? LastRequest { get; private set; }

        public Task<StageRuntimePlan> PlanAsync(StageRuntimePlanningRequest request, CancellationToken cancellationToken = default)
        {
            Calls++;
            LastRequest = request;
            return Task.FromResult(plan);
        }
    }

    private sealed class FakeAudioCppProbe : IAudioCppVulkanReadinessProbe
    {
        public ExecutionProviderAvailability Probe() => new(ExecutionProviderKind.Vulkan, true, "ready", [Family]);
        public string? TryReadInstalledVersion() => Version;
    }

    private sealed class FakeWhisperProbe : IWhisperCppVulkanReadinessProbe
    {
        public ExecutionProviderAvailability Probe() => new(ExecutionProviderKind.Vulkan, false, "unused");
        public string? TryReadInstalledVersion() => null;
    }

    private sealed class HardwareProvider : IHardwareProfileProvider
    {
        public Task<HardwareProfile> GetCurrentAsync(CancellationToken cancellationToken = default) => Task.FromResult(Nvidia);
    }

    private sealed class VerdictStore : ISmokeVerdictStore
    {
        private readonly HashSet<SmokeVerdictKey> verified = [];
        public bool IsVerified(SmokeVerdictKey key) => verified.Contains(key);
        public void RecordVerified(SmokeVerdictKey key) => verified.Add(key);
        public void Clear() => verified.Clear();
    }
}
