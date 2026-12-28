using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Tests;

public sealed class PhiGenAiCudaPlanningTests
{
    // The "default" variant is the CPU export: about 4.9 GB against 3.4 GB, too large to admit on a 12 GB card.
    [Theory]
    [InlineData("phi-4-mini-genai")]
    [InlineData("phi-4")]
    public async Task Worker_cuda_plans_the_gpu_export(string alias)
    {
        string manifest = Path.Join(
            FindRepoRoot(), "src", "Trackdub.Inference", "Runtime", "ModelManifest", "bundled-models.manifest.json");
        var planner = new RuntimePlanner(
            BundledModelManifestRegistry.Load(manifest),
            new Rtx5070ProfileProvider(),
            new WorkerCudaDiscovery(),
            new PassingSmokeTester(),
            new InMemoryModelCacheInventory([]));

        StageRuntimePlan plan = await planner.PlanAsync(
            new StageRuntimePlanningRequest(RuntimeStage.Translation, PreferredModelAlias: alias));

        Assert.Equal(ExecutionProviderKind.Cuda, plan.ExecutionProvider);
        Assert.Equal("gpu-int4", plan.Variant);
    }

    [Theory]
    [InlineData("Qwen/Qwen3-8B", "qwen3-8b-translation")]
    [InlineData("Qwen/Qwen3-14B", "qwen3-14b-translation")]
    public void HighMemoryQwenPlansOnlyWhenExplicitlyNamed(string modelId, string alias)
    {
        BundledModelManifestRegistry registry = LoadManifest();
        var ranking = new RuntimePlannerRankingStrategy(registry);
        StageRuntimeRequirements requirements = StageRuntimeRequirementsCatalog.All[RuntimeStage.Translation];
        RankedManifestEntry[] automatic = ranking.RankEntries(new(RuntimeStage.Translation, SourceLanguage: "en", TargetLanguage: "es"), requirements);
        Assert.DoesNotContain(automatic, candidate => candidate.Entry.ModelId == modelId);
        RankedManifestEntry[] named = ranking.RankEntries(new(RuntimeStage.Translation,
            PreferredModelAlias: alias, RequirePreferredModelAlias: true, SourceLanguage: "en", TargetLanguage: "es"), requirements);
        Assert.Contains(named, candidate => candidate.Entry.ModelId == modelId);
    }

    [Theory]
    [InlineData("Qwen/Qwen3-8B", "qwen3-8b-translation", 12227, StageRuntimePlanStatus.Blocked)]
    [InlineData("Qwen/Qwen3-8B", "qwen3-8b-translation", 24576, StageRuntimePlanStatus.DownloadRequired)]
    [InlineData("Qwen/Qwen3-14B", "qwen3-14b-translation", 23500, StageRuntimePlanStatus.Blocked)]
    [InlineData("Qwen/Qwen3-14B", "qwen3-14b-translation", 32768, StageRuntimePlanStatus.DownloadRequired)]
    public async Task HighMemoryQwenRequiresQualifiedDiscreteCudaDevice(string modelId, string alias, int vramMb, StageRuntimePlanStatus expected)
    {
        var planner = new RuntimePlanner(LoadManifest(), new HighMemoryProfileProvider(vramMb),
            new WorkerCudaDiscovery(), new PassingSmokeTester(), new InMemoryModelCacheInventory([]));
        StageRuntimePlan plan = await planner.PlanAsync(new(RuntimeStage.Translation,
            PreferredModelAlias: alias, RequirePreferredModelAlias: true,
            SourceLanguage: "en", TargetLanguage: "es", PreferredExecutionProvider: ExecutionProviderKind.Cuda,
            RequirePreferredExecutionProvider: true), TestContext.Current.CancellationToken);
        Assert.Equal(expected, plan.Status);
        if (expected == StageRuntimePlanStatus.DownloadRequired)
        {
            Assert.Equal(modelId, plan.ModelId);
            Assert.Equal(ExecutionProviderKind.Cuda, plan.ExecutionProvider);
            Assert.Equal("default", plan.Variant);
            Assert.Contains(Path.Join("onnxruntime", "cuda", "cuda-int4-kld-block-128", "model.onnx.data"), plan.RequiredModelRelativePaths);
            Assert.Equal(0, plan.DeviceIndex);
        }
        else
        {
            Assert.Equal(RuntimePlanFallbackCode.NoDeviceAvailable, plan.Fallback?.Code);
        }
    }

    [Theory]
    [InlineData("qwen3-8b-translation")]
    [InlineData("qwen3-14b-translation")]
    public async Task HighMemoryQwenCudaExportCannotBePlannedOnCpu(string alias)
    {
        var planner = new RuntimePlanner(LoadManifest(), new HighMemoryProfileProvider(24576),
            new WorkerCudaDiscovery(), new PassingSmokeTester(), new InMemoryModelCacheInventory([]));
        StageRuntimePlan plan = await planner.PlanAsync(new(RuntimeStage.Translation,
            PreferredModelAlias: alias, RequirePreferredModelAlias: true,
            SourceLanguage: "en", TargetLanguage: "es", PreferredExecutionProvider: ExecutionProviderKind.Cpu,
            RequirePreferredExecutionProvider: true), TestContext.Current.CancellationToken);
        Assert.Equal(StageRuntimePlanStatus.Blocked, plan.Status);
    }

    private static BundledModelManifestRegistry LoadManifest() => BundledModelManifestRegistry.Load(Path.Join(
        FindRepoRoot(), "src", "Trackdub.Inference", "Runtime", "ModelManifest", "bundled-models.manifest.json"));

    private sealed class HighMemoryProfileProvider(int vramMb) : IHardwareProfileProvider
    {
        public Task<HardwareProfile> GetCurrentAsync(CancellationToken cancellationToken = default) =>
            Task.FromResult(new HardwareProfile("Windows", "x64", true,
                Devices: [new DeviceEntry(DeviceKind.DiscreteGpu, 0, "NVIDIA GPU", "NVIDIA", vramMb, 0, [ExecutionProviderKind.Cuda])],
                DedicatedVramMb: vramMb, NvidiaGpuArchitecture: NvidiaGpuArchitectureBucket.Blackwell));
    }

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
            Task.FromResult(new HardwareProfile("Windows", "x64", true, DedicatedVramMb: 12227,
                NvidiaGpuArchitecture: NvidiaGpuArchitectureBucket.Blackwell));
    }

    private sealed class WorkerCudaDiscovery : IExecutionProviderDiscovery
    {
        public Task<IReadOnlyList<ExecutionProviderAvailability>> DiscoverAsync(
            HardwareProfile hardwareProfile, CancellationToken cancellationToken = default) =>
            Task.FromResult<IReadOnlyList<ExecutionProviderAvailability>>(
            [
                new(ExecutionProviderKind.Cuda, true, "Worker CUDA.", ["phi-genai", "qwen-genai"]),
                new(ExecutionProviderKind.Cpu, true),
            ]);
    }

    private sealed class PassingSmokeTester : IExecutionProviderSmokeTester
    {
        public Task<ExecutionProviderSmokeTestResult> SmokeTestAsync(
            ExecutionProviderSmokeTestRequest request, CancellationToken cancellationToken = default) =>
            Task.FromResult(new ExecutionProviderSmokeTestResult(true));
    }
}
