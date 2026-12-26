using Trackdub.Domain;
using Trackdub.Inference.Onnx.Runtime.Planning;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Tests;

public sealed partial class RuntimePlannerTests
{
    private const string Phi4MiniModelId = "microsoft/Phi-4-mini-instruct-onnx";

    [Theory]
    [InlineData(12227, true, null, ExecutionProviderKind.Cuda, "gpu-int4")]
    [InlineData(12227, true, "gpu-int4", ExecutionProviderKind.Cuda, "gpu-int4")]
    [InlineData(12227, false, null, ExecutionProviderKind.Cpu, "default")]
    [InlineData(8192, true, null, ExecutionProviderKind.Cpu, "default")]
    [InlineData(12227, true, "cpu-int4", ExecutionProviderKind.Cpu, "cpu-int4")]
    public async Task PlanAsync_Phi4MiniOnWindowsCuda_TakesOnlyTheGpuExportOnACardThatFitsIt(
        long vramMb, bool hasGpuExport, string? pinnedVariant,
        ExecutionProviderKind expectedProvider, string expectedVariant)
    {
        using var workspace = new RuntimePlannerTestWorkspace();

        StageRuntimePlan plan = await PlanPhiWithWorkerCudaAsync(
            workspace, Phi4MiniModelId, vramMb, hasGpuExport, pinnedVariant);

        Assert.Equal(StageRuntimePlanStatus.Ready, plan.Status);
        Assert.Equal(expectedProvider, plan.ExecutionProvider);
        Assert.Equal(expectedVariant, plan.Variant);
    }

    [Fact]
    public async Task PlanAsync_OtherPhiModelsOnWindowsStayOffWorkerCuda()
    {
        using var workspace = new RuntimePlannerTestWorkspace();

        StageRuntimePlan plan = await PlanPhiWithWorkerCudaAsync(
            workspace, "microsoft/phi-4-onnx", vramMb: 24564, hasGpuExport: true, pinnedVariant: null);

        Assert.Equal(ExecutionProviderKind.Cpu, plan.ExecutionProvider);
    }

    private static Task<StageRuntimePlan> PlanPhiWithWorkerCudaAsync(
        RuntimePlannerTestWorkspace workspace,
        string modelId,
        long vramMb,
        bool hasGpuExport,
        string? pinnedVariant)
    {
        BundledModelManifestRegistry registry = workspace.WriteManifest(
            new ManifestSpec(
                ModelId: modelId,
                Task: "translation",
                License: "MIT",
                CommercialAllowed: true,
                RequiresAttribution: false,
                RequiresUserConsent: false,
                VoiceCloning: false,
                EngineFamily: "phi-genai",
                Aliases: ["phi-under-test"],
                RootFolder: "phi-cuda",
                BenchmarkEntry: "cpu/model.onnx",
                Variants:
                [
                    new ManifestVariantSpec("cpu-int4", "cpu/model.onnx"),
                    new ManifestVariantSpec("gpu-int4", "gpu/model.onnx")
                ],
                SourceLanguages: ["en"]));
        string root = workspace.CreateCacheRoot(modelId);
        workspace.WriteCacheFile(root, "cpu/model.onnx");
        if (hasGpuExport)
        {
            workspace.WriteCacheFile(root, "gpu/model.onnx");
        }

        RuntimePlanner planner = CreatePlanner(
            registry,
            [new(modelId, root, "main", ValidSha256, DateTimeOffset.UtcNow)],
            [
                new(ExecutionProviderKind.Cuda, true, "Inference worker CUDA.",
                    OnnxExecutionProviderDiscovery.WorkerCudaEngineFamilies),
                new(ExecutionProviderKind.Cpu, true)
            ],
            _ => new ExecutionProviderSmokeTestResult(true),
            hardwareProvider: new FixedHardwareProfileProvider(
                new HardwareProfile("windows", "x64", HasGpu: true, GpuDescription: "NVIDIA RTX 5070",
                    DedicatedVramMb: vramMb)));
        return planner.PlanAsync(new StageRuntimePlanningRequest(
            RuntimeStage.Translation, PreferredModelVariantAlias: pinnedVariant));
    }
}
