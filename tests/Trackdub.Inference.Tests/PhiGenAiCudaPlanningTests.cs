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
                new(ExecutionProviderKind.Cuda, true, "Worker CUDA.", ["phi-genai"]),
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
