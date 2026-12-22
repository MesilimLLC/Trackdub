using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Tests;

/// <summary>
/// SAM-Audio on Vulkan runs only when a request names it. The planner rules that would make it Radeon's automatic choice
/// exist already, so these tests also cover the catalog edit that turns it on.
/// </summary>
public sealed class SamAudioVulkanPlanningTests : IDisposable
{
    private const string Family = "sam-audio-vulkan";
    private const string ModelId = "audio-cpp/SAM-Audio-GGUF";

    private static readonly StageRuntimeRequirements Shipped = StageRuntimeRequirementsCatalog.All[RuntimeStage.Separation];

    private static readonly StageRuntimeRequirements AutomaticOnRadeon = Shipped with
    {
        PreferredModelAliases = ["sam-audio", Family, "spleeter"],
        AllowedEngineFamilies = ["sam-audio", Family, "spleeter"],
    };

    private static readonly HardwareProfile Radeon = Gpu("AMD Radeon RX 7800 XT", 16384);

    private static readonly ExecutionProviderAvailability VulkanReady =
        new(ExecutionProviderKind.Vulkan, true, "ready", [Family]);

    private static readonly ExecutionProviderAvailability CpuReady = new(ExecutionProviderKind.Cpu, true);

    private readonly string cacheRoot = Directory.CreateDirectory(Path.Join(Path.GetTempPath(), Guid.NewGuid().ToString("N"))).FullName;

    public void Dispose() => Directory.Delete(cacheRoot, recursive: true);

    [Fact]
    public void It_is_not_an_automatic_choice_even_on_a_radeon_that_could_run_it()
    {
        RankedManifestEntry[] ranked = Filter(Shipped, Radeon, VulkanReady);

        Assert.Equal("spleeter", ranked[0].Entry.EngineFamily);
        Assert.DoesNotContain(ranked, candidate => candidate.Entry.EngineFamily == Family);
    }

    [Fact]
    public void Turning_it_on_makes_it_the_choice_on_a_radeon_with_enough_memory_and_the_runtime() =>
        Assert.Equal(Family, Filter(AutomaticOnRadeon, Radeon, VulkanReady)[0].Entry.EngineFamily);

    [Theory]
    [InlineData("AMD Radeon RX 6600", 6144, true, "spleeter")]
    [InlineData("AMD Radeon RX 7800 XT", 16384, false, "spleeter")]
    [InlineData("Intel Arc A770", 16384, true, "spleeter")]
    [InlineData("NVIDIA GeForce RTX 4070", 12288, true, "sam-audio")]
    public void Turning_it_on_leaves_other_machines_as_they_are(string gpu, long vramMb, bool vulkanReady, string expected)
    {
        ExecutionProviderAvailability vulkan = VulkanReady with { IsAvailable = vulkanReady };

        Assert.Equal(expected, Filter(AutomaticOnRadeon, Gpu(gpu, vramMb), vulkan)[0].Entry.EngineFamily);
    }

    [Fact]
    public void Turning_it_on_leaves_a_machine_whose_graphics_card_is_not_amd_as_it_is()
    {
        HardwareProfile amdProcessorWithIntelCard = Gpu("Intel Arc A770", 16384) with
        {
            Devices =
            [
                Device(DeviceKind.IntegratedGpu, 0, "AMD Radeon Graphics", "AMD", 512),
                Device(DeviceKind.DiscreteGpu, 1, "Intel Arc A770", "Intel", 16384),
            ],
        };

        Assert.Equal("spleeter", Filter(AutomaticOnRadeon, amdProcessorWithIntelCard, VulkanReady)[0].Entry.EngineFamily);
    }

    [Theory]
    [InlineData("sam-audio-vulkan")]
    [InlineData("sam-audio-small-gguf")]
    public async Task Naming_it_plans_vulkan(string alias)
    {
        StageRuntimePlan plan = await PlanAsync(new(RuntimeStage.Separation, PreferredModelAlias: alias), VulkanReady, CpuReady);

        Assert.True(plan.IsRunnable(), plan.Fallback?.Detail);
        Assert.Equal(Family, plan.EngineFamily);
        Assert.Equal(ExecutionProviderKind.Vulkan, plan.ExecutionProvider);
        Assert.EndsWith(".gguf", plan.ModelEntryPath, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Naming_it_without_the_runtime_is_blocked_with_the_reason()
    {
        StageRuntimePlan plan = await PlanAsync(
            new(RuntimeStage.Separation, PreferredModelAlias: Family, RequirePreferredModelAlias: true),
            VulkanReady with { IsAvailable = false, Detail = "audio.cpp is not installed." },
            CpuReady);

        Assert.False(plan.IsRunnable());
        Assert.Equal(RuntimePlanFallbackCode.ProviderUnavailable, plan.Fallback?.Code);
        Assert.Equal("audio.cpp is not installed.", plan.Fallback?.Detail);
    }

    [Fact]
    public void No_other_engine_family_or_stage_can_be_planned_on_vulkan()
    {
        foreach (StageRuntimeRequirements requirements in StageRuntimeRequirementsCatalog.All.Values)
        {
            Assert.DoesNotContain(ExecutionProviderKind.Vulkan, requirements.AllowedProvidersThisMilestone);
            Assert.DoesNotContain(
                requirements.AllowedProvidersByEngineFamily ?? new Dictionary<string, IReadOnlyList<ExecutionProviderKind>>(),
                allowed => allowed.Key != Family && allowed.Value.Contains(ExecutionProviderKind.Vulkan));
        }
    }

    private async Task<StageRuntimePlan> PlanAsync(StageRuntimePlanningRequest request, params ExecutionProviderAvailability[] availabilities)
    {
        BundledModelManifestRegistry registry = LoadRegistry();
        BundledModelManifestEntry entry = registry.Entries.Single(candidate => candidate.ModelId == ModelId);
        foreach (string file in entry.DownloadFiles)
        {
            await File.WriteAllTextAsync(Path.Join(cacheRoot, file), "stub", TestContext.Current.CancellationToken);
        }

        RadeonMachine machine = new(availabilities);
        RuntimePlanner planner = new(
            registry,
            machine,
            machine,
            machine,
            new InMemoryModelCacheInventory([new(ModelId, cacheRoot, entry.Revision, entry.Sha256, DateTimeOffset.UtcNow)]));
        return await planner.PlanAsync(request, TestContext.Current.CancellationToken);
    }

    private static RankedManifestEntry[] Filter(
        StageRuntimeRequirements requirements, HardwareProfile hardware, params ExecutionProviderAvailability[] availabilities)
    {
        StageRuntimePlanningRequest automatic = new(RuntimeStage.Separation);
        return RuntimePlannerRankingStrategy.FilterEntriesTheHardwareCanRun(
            automatic, requirements, hardware, availabilities,
            new RuntimePlannerRankingStrategy(LoadRegistry()).RankEntries(automatic, requirements));
    }

    private static DeviceEntry Device(DeviceKind kind, int index, string name, string vendor, int vramMb) =>
        new(kind, index, name, vendor, vramMb, SharedMemoryMb: 0, [ExecutionProviderKind.Vulkan]);

    private static HardwareProfile Gpu(string description, long vramMb) =>
        new("windows", "x64", HasGpu: true, GpuDescription: description, DedicatedVramMb: vramMb,
            NvidiaGpuArchitecture: description.StartsWith("NVIDIA", StringComparison.Ordinal)
                ? NvidiaGpuArchitectureBucket.Ada
                : NvidiaGpuArchitectureBucket.Unknown);

    private static BundledModelManifestRegistry LoadRegistry()
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error), error);
        return registry!;
    }

    private sealed class RadeonMachine(IReadOnlyList<ExecutionProviderAvailability> availabilities)
        : IHardwareProfileProvider, IExecutionProviderDiscovery, IExecutionProviderSmokeTester
    {
        public Task<HardwareProfile> GetCurrentAsync(CancellationToken cancellationToken = default) => Task.FromResult(Radeon);

        public Task<IReadOnlyList<ExecutionProviderAvailability>> DiscoverAsync(
            HardwareProfile hardwareProfile, CancellationToken cancellationToken = default) => Task.FromResult(availabilities);

        public Task<ExecutionProviderSmokeTestResult> SmokeTestAsync(
            ExecutionProviderSmokeTestRequest request, CancellationToken cancellationToken = default) =>
            Task.FromResult(new ExecutionProviderSmokeTestResult(true));
    }
}
