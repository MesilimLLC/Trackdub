using Trackdub.Contracts;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Tests;

public sealed partial class RuntimePlannerTests
{
    [Fact]
    public async Task Cached_variant_with_failed_artifact_does_not_block_the_installed_default()
    {
        using var workspace = new RuntimePlannerTestWorkspace();
        var spec = CreateKokoroSpec() with
        {
            Variants = [new ManifestVariantSpec("default", "model.onnx"), new ManifestVariantSpec("fp16", "onnx/model_fp16.onnx")]
        };
        var registry = workspace.WriteManifest(spec);
        string root = workspace.CreateCacheRoot(spec.ModelId);
        workspace.WriteCacheFile(root, "model.onnx");
        workspace.WriteCacheFile(root, "onnx/model_fp16.onnx");
        var installed = CreateCacheRecord(registry, spec.ModelId, root);
        var request = new StageRuntimePlanningRequest(RuntimeStage.Tts, PreferredModelAlias: "kokoro",
            PreferredModelVariantAlias: "fp16", PreferredExecutionProvider: ExecutionProviderKind.Cpu);

        var intactPlanner = CreatePlanner(registry, [installed], [new(ExecutionProviderKind.Cpu, true)],
            _ => new ExecutionProviderSmokeTestResult(true));
        Assert.Equal("fp16", (await intactPlanner.PlanAsync(request)).Variant);

        var integrityPlanner = CreatePlanner(registry,
            [installed with { FailedOptionalArtifactPaths = ["onnx/model_fp16.onnx"] }],
            [new(ExecutionProviderKind.Cpu, true)], _ => new ExecutionProviderSmokeTestResult(true));
        var blocked = await integrityPlanner.PlanAsync(request);
        var healthy = await integrityPlanner.PlanAsync(request with { PreferredModelVariantAlias = "default" });

        Assert.Equal(StageRuntimePlanStatus.DownloadRequired, blocked.Status);
        Assert.Equal(StageRuntimePlanStatus.Ready, healthy.Status);
        Assert.Equal("default", healthy.Variant);
    }
}
