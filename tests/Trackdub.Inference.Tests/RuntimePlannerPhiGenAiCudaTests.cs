using Trackdub.Domain;
using Trackdub.Inference.Onnx.Runtime.Planning;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Tests;

public sealed partial class RuntimePlannerTests
{
    [Theory]
    [InlineData("windows", true, null, ExecutionProviderKind.Cuda, "gpu-int4")]
    [InlineData("windows", true, "gpu-int4", ExecutionProviderKind.Cuda, "gpu-int4")]
    [InlineData("windows", false, null, ExecutionProviderKind.Cpu, "default")]
    [InlineData("windows", true, "cpu-int4", ExecutionProviderKind.Cpu, "cpu-int4")]
    [InlineData("linux", false, null, ExecutionProviderKind.Cuda, "default")]
    public async Task PlanAsync_PhiGenAiOnWindowsCuda_TakesOnlyTheGpuExport(
        string operatingSystem, bool hasGpuExport, string? pinnedVariant,
        ExecutionProviderKind expectedProvider, string expectedVariant)
    {
        const string modelId = "microsoft/Phi-4-mini-instruct-onnx";
        using var workspace = new RuntimePlannerTestWorkspace();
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
                new(ExecutionProviderKind.Cuda, true, "CUDA.", OnnxExecutionProviderDiscovery.WorkerCudaEngineFamilies),
                new(ExecutionProviderKind.Cpu, true)
            ],
            _ => new ExecutionProviderSmokeTestResult(true),
            hardwareProvider: new FixedHardwareProfileProvider(
                new HardwareProfile(operatingSystem, "x64", HasGpu: true, GpuDescription: "NVIDIA RTX 5070",
                    DedicatedVramMb: 12227)));

        StageRuntimePlan plan = await planner.PlanAsync(new StageRuntimePlanningRequest(
            RuntimeStage.Translation, PreferredModelVariantAlias: pinnedVariant));

        Assert.Equal(StageRuntimePlanStatus.Ready, plan.Status);
        Assert.Equal(expectedProvider, plan.ExecutionProvider);
        Assert.Equal(expectedVariant, plan.Variant);
    }
}
