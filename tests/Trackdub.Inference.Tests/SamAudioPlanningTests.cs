using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Tests;

/// <summary>
/// SAM-Audio is the preferred separator where the hardware meets its declared minimum VRAM and a GPU provider can run it;
/// Spleeter is the fallback (owner decision). An explicit alias is honoured regardless of hardware.
/// </summary>
public sealed class SamAudioPlanningTests
{
    private static readonly string ManifestPath = Path.Join(
        FindRepoRoot(), "src", "Trackdub.Inference", "Runtime", "ModelManifest", "bundled-models.manifest.json");

    private static readonly StageRuntimePlanningRequest Automatic = new(RuntimeStage.Separation);

    private static readonly ExecutionProviderAvailability Cpu = new(ExecutionProviderKind.Cpu, true);

    private static readonly IReadOnlyList<ExecutionProviderAvailability> UsableCuda = [new(ExecutionProviderKind.Cuda, true), Cpu];

    private static readonly StageRuntimeRequirements Requirements = StageRuntimeRequirementsCatalog.All[RuntimeStage.Separation];

    [Fact]
    public void Automatic_separation_ranking_puts_sam_audio_first_and_keeps_spleeter_as_the_fallback()
    {
        RankedManifestEntry[] ranked = Rank(Automatic);

        Assert.Equal("sam-audio", ranked[0].Entry.EngineFamily);
        Assert.Contains(ranked, candidate => candidate.Entry.EngineFamily == "spleeter");
    }

    [Theory]
    [InlineData(true, 12288, true, "sam-audio")]
    [InlineData(true, 6144, true, "sam-audio")]
    [InlineData(true, 4096, true, "spleeter")]
    [InlineData(false, 0, false, "spleeter")]
    [InlineData(true, 16384, false, "spleeter")]
    public void Hardware_that_cannot_run_sam_audio_falls_back_to_spleeter(bool hasGpu, long vramMb, bool nvidia, string expectedFamily)
    {
        RankedManifestEntry[] ranked = RuntimePlannerRankingStrategy.FilterEntriesTheHardwareCanRun(
            Automatic, Requirements, Hardware(hasGpu, vramMb, nvidia), UsableCuda, Rank(Automatic));

        Assert.Equal(expectedFamily, ranked[0].Entry.EngineFamily);
    }

    [Theory]
    [InlineData("sam-audio")]
    [InlineData("sam-audio-small-onnx")]
    public void An_explicit_sam_audio_alias_is_honoured_even_on_weak_hardware(string alias)
    {
        StageRuntimePlanningRequest request = new(RuntimeStage.Separation, PreferredModelAlias: alias);
        RankedManifestEntry[] ranked = Rank(request);

        RankedManifestEntry[] kept = RuntimePlannerRankingStrategy.FilterEntriesTheHardwareCanRun(request, Requirements, Hardware(false, 0, nvidia: false), [Cpu], ranked);

        Assert.Equal("sam-audio", kept[0].Entry.EngineFamily);
    }

    [Fact]
    public void Sam_audio_is_planned_only_on_the_providers_it_was_verified_on()
    {
        // CUDA and CPU only: TensorRT RTX and the other providers are untested for its attention-heavy flow graph.
        Assert.Equal(
            [ExecutionProviderKind.Cuda, ExecutionProviderKind.Cpu],
            Requirements.AllowedProvidersByEngineFamily!["sam-audio"]);
    }

    [Fact]
    public void The_ranking_is_kept_when_no_entry_would_meet_the_hardware()
    {
        RankedManifestEntry[] onlySam = [.. Rank(Automatic).Where(candidate => candidate.Entry.EngineFamily == "sam-audio")];

        RankedManifestEntry[] kept = RuntimePlannerRankingStrategy.FilterEntriesTheHardwareCanRun(Automatic, Requirements, Hardware(false, 0, nvidia: false), [Cpu], onlySam);

        Assert.Equal(onlySam, kept);
    }

    [Fact]
    public async Task Automatic_separation_uses_sam_audio_on_cuda_when_cuda_is_usable()
    {
        StageRuntimePlan plan = await PlanAsync(Automatic, UsableCuda);

        Assert.Equal("sam-audio", plan.EngineFamily);
        Assert.Equal(ExecutionProviderKind.Cuda, plan.ExecutionProvider);
    }

    [Fact]
    public async Task Automatic_separation_uses_sam_audio_when_the_inference_worker_offers_it_cuda()
    {
        StageRuntimePlan plan = await PlanAsync(Automatic, [WorkerCuda("kokoro", "sam-audio"), Cpu]);

        Assert.Equal("sam-audio", plan.EngineFamily);
        Assert.Equal(ExecutionProviderKind.Cuda, plan.ExecutionProvider);
    }

    public static TheoryData<ExecutionProviderAvailability[]> NoUsableCuda => new()
    {
        { [new(ExecutionProviderKind.Cuda, false, "cuDNN 9 was not found."), Cpu] },
        { [WorkerCuda("kokoro", "qwen-genai"), Cpu] },
        { [new(ExecutionProviderKind.DirectMl, true), new(ExecutionProviderKind.TensorRTRtx, true), Cpu] },
        { [Cpu] },
    };

    [Theory]
    [MemberData(nameof(NoUsableCuda))]
    public async Task Automatic_separation_stays_on_spleeter_when_sam_audio_would_run_on_the_cpu(ExecutionProviderAvailability[] providers)
    {
        Assert.Equal("spleeter", (await PlanAsync(Automatic, providers)).EngineFamily);
    }

    [Theory]
    [InlineData(ExecutionProviderKind.Cpu, false)]
    [InlineData(ExecutionProviderKind.Cpu, true)]
    [InlineData(ExecutionProviderKind.DirectMl, true)]
    public async Task Automatic_separation_uses_spleeter_when_the_requested_provider_rules_out_sam_audio_on_a_gpu(
        ExecutionProviderKind provider, bool required)
    {
        StageRuntimePlan plan = await PlanAsync(
            Automatic with { PreferredExecutionProvider = provider, RequirePreferredExecutionProvider = required },
            [new(ExecutionProviderKind.DirectMl, true), .. UsableCuda]);

        Assert.Equal("spleeter", plan.EngineFamily);
        Assert.Equal(provider, plan.ExecutionProvider);
    }

    [Fact]
    public async Task Naming_sam_audio_without_cuda_still_plans_it_on_the_cpu()
    {
        StageRuntimePlan plan = await PlanAsync(Automatic with { PreferredModelAlias = "sam-audio" }, [Cpu]);

        Assert.Equal("sam-audio", plan.EngineFamily);
        Assert.Equal(ExecutionProviderKind.Cpu, plan.ExecutionProvider);
    }

    private static ExecutionProviderAvailability WorkerCuda(params string[] engineFamilies) =>
        new(ExecutionProviderKind.Cuda, true, "CUDA through the inference worker.", engineFamilies);

    private static Task<StageRuntimePlan> PlanAsync(
        StageRuntimePlanningRequest request, IReadOnlyList<ExecutionProviderAvailability> providers) =>
        new RuntimePlanner(
            BundledModelManifestRegistry.Load(ManifestPath),
            new Rtx5070ProfileProvider(),
            new FixedProviderDiscovery(providers),
            new PassingSmokeTester(),
            new InMemoryModelCacheInventory([])).PlanAsync(request);

    private static HardwareProfile Hardware(bool hasGpu, long vramMb, bool nvidia) =>
        new("Windows", "x64", hasGpu, DedicatedVramMb: vramMb,
            NvidiaGpuArchitecture: nvidia ? NvidiaGpuArchitectureBucket.Ada : NvidiaGpuArchitectureBucket.Unknown);

    private static RankedManifestEntry[] Rank(StageRuntimePlanningRequest request) =>
        new RuntimePlannerRankingStrategy(BundledModelManifestRegistry.Load(ManifestPath))
            .RankEntries(request, Requirements);

    private static string FindRepoRoot()
    {
        DirectoryInfo? directory = new(AppContext.BaseDirectory);
        while (directory is not null && !File.Exists(Path.Join(directory.FullName, "Trackdub.slnx")))
        {
            directory = directory.Parent;
        }

        return directory?.FullName ?? throw new DirectoryNotFoundException("Repository root (Trackdub.slnx) not found.");
    }

    private sealed class Rtx5070ProfileProvider : IHardwareProfileProvider
    {
        public Task<HardwareProfile> GetCurrentAsync(CancellationToken cancellationToken = default) =>
            Task.FromResult(Hardware(hasGpu: true, vramMb: 12227, nvidia: true));
    }

    private sealed class FixedProviderDiscovery(IReadOnlyList<ExecutionProviderAvailability> providers) : IExecutionProviderDiscovery
    {
        public Task<IReadOnlyList<ExecutionProviderAvailability>> DiscoverAsync(
            HardwareProfile hardwareProfile, CancellationToken cancellationToken = default) => Task.FromResult(providers);
    }

    private sealed class PassingSmokeTester : IExecutionProviderSmokeTester
    {
        public Task<ExecutionProviderSmokeTestResult> SmokeTestAsync(
            ExecutionProviderSmokeTestRequest request, CancellationToken cancellationToken = default) =>
            Task.FromResult(new ExecutionProviderSmokeTestResult(true));
    }
}
