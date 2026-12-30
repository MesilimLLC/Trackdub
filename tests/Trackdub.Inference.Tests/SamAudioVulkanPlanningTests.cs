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
    private const string WhisperFamily = "whisper-cpp";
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
        ExecutionProviderAvailability cuda = new(ExecutionProviderKind.Cuda, gpu.StartsWith("NVIDIA", StringComparison.Ordinal));

        Assert.Equal(expected, Filter(AutomaticOnRadeon, Gpu(gpu, vramMb), vulkan, cuda)[0].Entry.EngineFamily);
    }

    [Theory]
    [InlineData("Intel Arc A770", "Intel")]
    [InlineData("NVIDIA RTX 6000 Ada Generation", "NVIDIA")]
    public void Turning_it_on_leaves_a_machine_whose_graphics_card_is_not_amd_as_it_is(string card, string vendor)
    {
        HardwareProfile amdProcessorWithOtherCard = Gpu(card, 16384) with
        {
            Devices =
            [
                Device(DeviceKind.IntegratedGpu, 0, "AMD Radeon Graphics", "AMD", 512),
                Device(DeviceKind.DiscreteGpu, 1, card, vendor, 16384),
            ],
        };

        Assert.Equal("spleeter", Filter(AutomaticOnRadeon, amdProcessorWithOtherCard, VulkanReady)[0].Entry.EngineFamily);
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
    public async Task Naming_a_variant_without_the_runtime_is_blocked_with_the_same_reason()
    {
        StageRuntimePlan plan = await PlanAsync(
            new(RuntimeStage.Separation, PreferredModelAlias: Family, PreferredModelVariantAlias: "optimized", RequirePreferredModelAlias: true),
            VulkanReady with { IsAvailable = false, Detail = "audio.cpp is not installed." },
            CpuReady);

        Assert.Equal(RuntimePlanFallbackCode.ProviderUnavailable, plan.Fallback?.Code);
        Assert.Equal("audio.cpp is not installed.", plan.Fallback?.Detail);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Installing_the_runtime_unblocks_the_next_request(bool requirePreferredProvider)
    {
        RadeonMachine machine = new([VulkanReady with { IsAvailable = false, Detail = "audio.cpp is not installed." }, CpuReady]);
        RuntimePlanner planner = await CreatePlannerAsync(machine);
        StageRuntimePlanningRequest request = new(
            RuntimeStage.Separation,
            PreferredModelAlias: Family,
            RequirePreferredModelAlias: true,
            PreferredExecutionProvider: requirePreferredProvider ? ExecutionProviderKind.Vulkan : null,
            RequirePreferredExecutionProvider: requirePreferredProvider);
        Assert.False((await planner.PlanAsync(request, TestContext.Current.CancellationToken)).IsRunnable());

        machine.Rechecked = VulkanReady;
        StageRuntimePlan plan = await planner.PlanAsync(request, TestContext.Current.CancellationToken);

        Assert.True(plan.IsRunnable(), plan.Fallback?.Detail);
        Assert.Equal(ExecutionProviderKind.Vulkan, plan.ExecutionProvider);
        Assert.Equal(1, machine.Discoveries);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Installing_the_runtime_for_a_family_missing_from_cached_vulkan_availability_unblocks_both_ggml_families(bool requirePreferredProvider)
    {
        BundledModelManifestRegistry registry = LoadRegistry();
        BundledModelManifestEntry samEntry = registry.Entries.Single(candidate => candidate.ModelId == ModelId);
        BundledModelManifestEntry whisperEntry = registry.Entries.Single(candidate => candidate.EngineFamily == WhisperFamily);
        string samRoot = Directory.CreateDirectory(Path.Join(cacheRoot, "sam")).FullName;
        string whisperRoot = Directory.CreateDirectory(Path.Join(cacheRoot, "whisper")).FullName;
        foreach (string file in samEntry.DownloadFiles)
        {
            await WriteModelFileAsync(samRoot, file);
        }

        foreach (string file in whisperEntry.DownloadFiles)
        {
            await WriteModelFileAsync(whisperRoot, file);
        }

        RadeonMachine machine = new([VulkanReady with { Detail = "audio.cpp ready", EngineFamilies = [Family] }, CpuReady]);
        var planner = new RuntimePlanner(
            registry,
            machine,
            machine,
            machine,
            new InMemoryModelCacheInventory([
                new(ModelId, samRoot, samEntry.Revision, samEntry.Sha256, DateTimeOffset.UtcNow),
                new(whisperEntry.ModelId, whisperRoot, whisperEntry.Revision, whisperEntry.Sha256, DateTimeOffset.UtcNow),
            ]),
            new Dictionary<RuntimeStage, StageRuntimeRequirements>
            {
                [RuntimeStage.Separation] = Shipped,
                [RuntimeStage.Asr] = StageRuntimeRequirementsCatalog.All[RuntimeStage.Asr],
            },
            deviceEnumerator: machine);
        StageRuntimePlanningRequest whisperRequest = new(
            RuntimeStage.Asr,
            PreferredModelAlias: WhisperFamily,
            RequirePreferredModelAlias: true,
            PreferredExecutionProvider: requirePreferredProvider ? ExecutionProviderKind.Vulkan : null,
            RequirePreferredExecutionProvider: requirePreferredProvider);

        // Cached discovery only knows sam-audio-vulkan is ready, so the explicit whisper-cpp request is blocked.
        Assert.False((await planner.PlanAsync(whisperRequest, TestContext.Current.CancellationToken)).IsRunnable());

        // Installing whisper.cpp makes recheck report the missing family.
        machine.Rechecked = new ExecutionProviderAvailability(
            ExecutionProviderKind.Vulkan,
            true,
            "whisper.cpp ready",
            [WhisperFamily]);
        StageRuntimePlan whisperPlan = await planner.PlanAsync(whisperRequest, TestContext.Current.CancellationToken);

        Assert.True(whisperPlan.IsRunnable(), whisperPlan.Fallback?.Detail);
        Assert.Equal(ExecutionProviderKind.Vulkan, whisperPlan.ExecutionProvider);
        int rechecksAfterWhisper = machine.Rechecks;

        // The recheck preserved sam-audio-vulkan readiness, so the separation request needs no further probe.
        StageRuntimePlan samPlan = await planner.PlanAsync(
            new(RuntimeStage.Separation, PreferredModelAlias: Family, RequirePreferredModelAlias: true),
            TestContext.Current.CancellationToken);

        Assert.True(samPlan.IsRunnable(), samPlan.Fallback?.Detail);
        Assert.Equal(ExecutionProviderKind.Vulkan, samPlan.ExecutionProvider);
        Assert.Equal(rechecksAfterWhisper, machine.Rechecks);
    }

    private static async Task WriteModelFileAsync(string root, string relativePath)
    {
        string path = Path.Join(root, relativePath);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        await File.WriteAllTextAsync(path, "stub", TestContext.Current.CancellationToken);
    }

    [Fact]
    public async Task A_request_waiting_behind_a_recheck_uses_its_answer()
    {
        RadeonMachine machine = new([VulkanReady with { IsAvailable = false, Detail = "audio.cpp is not installed." }, CpuReady]);
        RuntimePlanner planner = await CreatePlannerAsync(machine);
        StageRuntimePlanningRequest request = new(RuntimeStage.Separation, PreferredModelAlias: Family, RequirePreferredModelAlias: true);
        Assert.False((await planner.PlanAsync(request, TestContext.Current.CancellationToken)).IsRunnable());
        machine.Rechecked = VulkanReady;

        // Holds the second request between its snapshot of the cache and its own recheck.
        TaskCompletionSource<IReadOnlyList<DeviceEntry>> devices = new();
        machine.PendingDevices = devices.Task;
        Task<StageRuntimePlan> waiting = planner.PlanAsync(request, TestContext.Current.CancellationToken);
        machine.PendingDevices = null;
        Assert.True((await planner.PlanAsync(request, TestContext.Current.CancellationToken)).IsRunnable());
        devices.SetResult([]);
        StageRuntimePlan plan = await waiting;

        Assert.True(plan.IsRunnable(), plan.Fallback?.Detail);
    }

    [Fact]
    public async Task A_runtime_whose_gpu_is_excluded_stays_blocked()
    {
        RadeonMachine machine = new([VulkanReady, CpuReady])
        {
            Devices = [Device(DeviceKind.DiscreteGpu, 0, "AMD Radeon RX 7800 XT", "AMD", 16384)],
            Rechecked = VulkanReady,
        };
        DeviceExclusionSet exclusions = new();
        exclusions.MarkMemoryExhausted(0);

        StageRuntimePlan plan = await (await CreatePlannerAsync(machine)).PlanAsync(
            new(RuntimeStage.Separation, PreferredModelAlias: Family, RequirePreferredModelAlias: true, DeviceExclusions: exclusions),
            TestContext.Current.CancellationToken);

        Assert.False(plan.IsRunnable());
    }

    [Theory]
    [InlineData(null, 1)]
    [InlineData(1, 2)]
    [InlineData(2, 1)]
    public async Task The_plan_names_the_first_discrete_gpu_that_is_not_excluded(int? excluded, int expected)
    {
        RadeonMachine machine = new([VulkanReady, CpuReady])
        {
            Devices =
            [
                Device(DeviceKind.IntegratedGpu, 0, "AMD Radeon Graphics", "AMD", 512),
                Device(DeviceKind.DiscreteGpu, 1, "AMD Radeon RX 7800 XT", "AMD", 16384),
                Device(DeviceKind.DiscreteGpu, 2, "AMD Radeon RX 7900 XT", "AMD", 20480),
            ],
        };
        DeviceExclusionSet exclusions = new();
        if (excluded is { } index)
        {
            exclusions.MarkMemoryExhausted(index);
        }

        StageRuntimePlan plan = await (await CreatePlannerAsync(machine)).PlanAsync(
            new(RuntimeStage.Separation, PreferredModelAlias: Family, DeviceExclusions: exclusions), TestContext.Current.CancellationToken);

        Assert.Equal(ExecutionProviderKind.Vulkan, plan.ExecutionProvider);
        Assert.Equal(expected, plan.DeviceIndex);
    }

    [Theory]
    [InlineData("Intel Arc A770", "Intel", "spleeter")]
    [InlineData("AMD Radeon RX 7800 XT", "AMD", Family)]
    public async Task Turning_it_on_reads_the_graphics_card_from_the_enumerated_devices(string card, string vendor, string expected)
    {
        RadeonMachine machine = new([VulkanReady, CpuReady])
        {
            Devices =
            [
                Device(DeviceKind.IntegratedGpu, 0, "AMD Radeon Graphics", "AMD", 512),
                Device(DeviceKind.DiscreteGpu, 1, card, vendor, 16384),
            ],
        };

        StageRuntimePlan plan = await (await CreatePlannerAsync(machine, AutomaticOnRadeon)).PlanAsync(
            new(RuntimeStage.Separation), TestContext.Current.CancellationToken);

        Assert.Equal(expected, plan.EngineFamily);
    }

    [Fact]
    public void Only_the_governed_ggml_families_can_be_planned_on_vulkan()
    {
        foreach ((RuntimeStage stage, StageRuntimeRequirements requirements) in StageRuntimeRequirementsCatalog.All)
        {
            Assert.DoesNotContain(ExecutionProviderKind.Vulkan, requirements.AllowedProvidersThisMilestone);
            string[] vulkanFamilies = [.. (requirements.AllowedProvidersByEngineFamily ?? new Dictionary<string, IReadOnlyList<ExecutionProviderKind>>())
                .Where(allowed => allowed.Value.Contains(ExecutionProviderKind.Vulkan))
                .Select(allowed => allowed.Key)];

            if (stage == RuntimeStage.Separation)
            {
                Assert.Equal([Family], vulkanFamilies);
            }
            else if (stage == RuntimeStage.Asr)
            {
                Assert.Equal([WhisperFamily], vulkanFamilies);
            }
            else
            {
                Assert.Empty(vulkanFamilies);
            }
        }
    }

    [Theory]
    [InlineData("sam-audio-base-bf16-gguf", 8192)]
    [InlineData("sam-audio-large-bf16-gguf", 24576)]
    [InlineData("sam-audio-base-f32-gguf", 16384)]
    [InlineData("sam-audio-large-f32-gguf", 32768)]
    public async Task HighMemoryVariantRejectsExplicitSelectionOnInsufficientDevice(string highModel, int vram)
    {
        RadeonMachine machine = new([VulkanReady, CpuReady])
        {
            Devices = [Device(DeviceKind.DiscreteGpu, 0, "small", "AMD", vram)],
        };
        RuntimePlanner planner = await CreatePlannerAsync(machine, modelId: highModel);
        StageRuntimePlan plan = await planner.PlanAsync(new(RuntimeStage.Separation,
            PreferredModelAlias: highModel, RequirePreferredModelAlias: true), TestContext.Current.CancellationToken);
        Assert.Equal(StageRuntimePlanStatus.Blocked, plan.Status);
        Assert.Equal(RuntimePlanFallbackCode.NoDeviceAvailable, plan.Fallback?.Code);
    }

    [Theory]
    [InlineData("sam-audio-base-bf16-gguf", 16384)]
    [InlineData("sam-audio-large-bf16-gguf", 32768)]
    [InlineData("sam-audio-base-f32-gguf", 24576)]
    [InlineData("sam-audio-large-f32-gguf", 49152)]
    public async Task HighMemoryVariantBindsQualifyingDeviceInsteadOfFirstAdapter(string highModel, int vram)
    {
        RadeonMachine machine = new([VulkanReady, CpuReady])
        {
            Devices =
            [
                Device(DeviceKind.DiscreteGpu, 0, "small", "AMD", 8192),
                Device(DeviceKind.DiscreteGpu, 1, "large", "AMD", vram),
            ],
        };
        RuntimePlanner planner = await CreatePlannerAsync(machine, modelId: highModel);
        StageRuntimePlan plan = await planner.PlanAsync(new(RuntimeStage.Separation,
            PreferredModelAlias: highModel, RequirePreferredModelAlias: true), TestContext.Current.CancellationToken);
        Assert.True(plan.IsRunnable(), plan.Fallback?.Detail);
        Assert.Equal(highModel, plan.ModelId);
        Assert.Equal(1, plan.DeviceIndex);
        Assert.Equal(ExecutionProviderKind.Vulkan, plan.ExecutionProvider);
    }

    private async Task<StageRuntimePlan> PlanAsync(StageRuntimePlanningRequest request, params ExecutionProviderAvailability[] availabilities) =>
        await (await CreatePlannerAsync(new RadeonMachine(availabilities))).PlanAsync(request, TestContext.Current.CancellationToken);

    private async Task<RuntimePlanner> CreatePlannerAsync(RadeonMachine machine, StageRuntimeRequirements? separation = null, string modelId = ModelId)
    {
        BundledModelManifestRegistry registry = LoadRegistry();
        BundledModelManifestEntry entry = registry.Entries.Single(candidate => candidate.ModelId == modelId);
        foreach (string file in entry.DownloadFiles)
        {
            await File.WriteAllTextAsync(Path.Join(cacheRoot, file), "stub", TestContext.Current.CancellationToken);
        }

        return new RuntimePlanner(
            registry,
            machine,
            machine,
            machine,
            new InMemoryModelCacheInventory([new(modelId, cacheRoot, entry.Revision, entry.Sha256, DateTimeOffset.UtcNow)]),
            new Dictionary<RuntimeStage, StageRuntimeRequirements> { [RuntimeStage.Separation] = separation ?? Shipped },
            deviceEnumerator: machine);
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
        : IHardwareProfileProvider, IExecutionProviderDiscovery, IExecutionProviderSmokeTester, IDeviceEnumerator
    {
        public IReadOnlyList<DeviceEntry> Devices { get; init; } = [];

        public ExecutionProviderAvailability? Rechecked { get; set; }

        public Task<IReadOnlyList<DeviceEntry>>? PendingDevices { get; set; }

        public int Discoveries { get; private set; }

        public int Rechecks { get; private set; }

        public Task<IReadOnlyList<DeviceEntry>> GetDevicesAsync(CancellationToken cancellationToken = default) => PendingDevices ?? Task.FromResult(Devices);

        public Task<IReadOnlyList<DeviceEntry>> ReEnumerateAsync(CancellationToken cancellationToken = default) => Task.FromResult(Devices);

        public Task<ExecutionProviderAvailability?> RecheckAsync(
            ExecutionProviderKind provider, CancellationToken cancellationToken = default)
        {
            Rechecks++;
            return Task.FromResult(Rechecked);
        }

        public Task<HardwareProfile> GetCurrentAsync(CancellationToken cancellationToken = default) => Task.FromResult(Radeon);

        public Task<IReadOnlyList<ExecutionProviderAvailability>> DiscoverAsync(
            HardwareProfile hardwareProfile, CancellationToken cancellationToken = default)
        {
            Discoveries++;
            return Task.FromResult(availabilities);
        }

        public Task<ExecutionProviderSmokeTestResult> SmokeTestAsync(
            ExecutionProviderSmokeTestRequest request, CancellationToken cancellationToken = default) =>
            Task.FromResult(new ExecutionProviderSmokeTestResult(true));
    }
}
