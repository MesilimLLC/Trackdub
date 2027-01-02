using Trackdub.Domain;
using Trackdub.Inference.Onnx.Runtime.Planning;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Tests;

public sealed partial class RuntimePlannerTests
{
    private const string WhisperDinModelId = "tonythethompson/whisper-large-v3-turbo-fp16-din-onnx";
    private const string WhisperDinPinnedRevision = "bdf35e3aabf4f2362b4eb9391b6b9ca8d9832a28";

    [Fact]
    public void BundledManifest_WhisperDinIsPinnedAndCommerciallyVerified()
    {
        BundledModelManifestRegistry registry = LoadBundledRegistry();
        BundledModelManifestEntry entry = Assert.Single(
            registry.Entries,
            candidate => candidate.ModelId == WhisperDinModelId);

        Assert.Equal("asr", entry.Task);
        Assert.Equal("whisper-din-onnx", entry.EngineFamily);
        Assert.True(entry.ExplicitSelectionOnly);
        Assert.Equal("MIT", entry.License);
        Assert.True(entry.CommercialAllowed);
        Assert.True(entry.CommercialUseVerified);
        Assert.True(entry.CommercialSafeMode);
        Assert.True(entry.RedistributionAllowed);
        Assert.True(entry.RequiresAttribution);
        Assert.False(entry.RequiresUserConsent);
        Assert.False(entry.VoiceCloning);
        Assert.Equal(WhisperDinPinnedRevision, entry.Revision);
        Assert.Equal("encoder.onnx", Path.GetRelativePath(entry.RootDirectory, entry.DefaultBenchmarkEntryPath));
        Assert.Equal(
            "a8a09cfad3d9991ce21338fb276bdb93910d8bf9722d01a2e9be5580bf7d246c",
            entry.Sha256);

        string[] expectedFiles =
        [
            "README.md",
            "NOTICE.md",
            "LICENSE.MIT",
            "LICENSE.Apache-2.0",
            "mel.onnx",
            "mel.onnx.data",
            "encoder.onnx",
            "encoder.onnx.data",
            "decoder.onnx",
            "decoder.onnx.data",
            "vocab.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "generation_config.json",
        ];

        Assert.Equal(expectedFiles.Length, entry.DownloadFileHashes.Count);
        Assert.Equal(expectedFiles.Length, entry.DownloadFileSources.Count);
        foreach (string file in expectedFiles)
        {
            Assert.True(entry.DownloadFileHashes.TryGetValue(file, out string? hash), $"Missing hash for {file}");
            Assert.Matches("^[0-9a-f]{64}$", hash);
            Assert.True(entry.DownloadFileSources.TryGetValue(file, out string? source), $"Missing source for {file}");
            Assert.Equal(
                $"https://huggingface.co/{WhisperDinModelId}/resolve/{WhisperDinPinnedRevision}/{file}",
                source);
        }

        BundledModelManifestVariant variant = Assert.Single(entry.Variants, v => v.Alias == "windows-rtx");
        Assert.True(variant.IsDefault);
        Assert.Equal("encoder.onnx", Path.GetRelativePath(entry.RootDirectory, variant.EntryPath));
        Assert.Equal(["trt-rtx"], variant.SupportedProviders);
    }

    [Fact]
    public async Task PlanAsync_ExplicitWhisperDinSelectsWindowsRtxTrtRtx()
    {
        using var workspace = new RuntimePlannerTestWorkspace();
        BundledModelManifestRegistry registry = LoadBundledRegistry();
        string root = workspace.CreateCacheRoot(WhisperDinModelId);
        foreach (string file in new[]
        {
            "README.md", "NOTICE.md", "LICENSE.MIT", "LICENSE.Apache-2.0",
            "mel.onnx", "mel.onnx.data", "encoder.onnx", "encoder.onnx.data",
            "decoder.onnx", "decoder.onnx.data", "vocab.json",
            "tokenizer.json", "tokenizer_config.json", "generation_config.json",
        })
        {
            workspace.WriteCacheFile(root, file);
        }

        RuntimePlanner planner = CreatePlanner(
            registry,
            [CreateCacheRecord(registry, WhisperDinModelId, root)],
            [new(ExecutionProviderKind.TensorRTRtx, true), new(ExecutionProviderKind.Cpu, true)],
            _ => new ExecutionProviderSmokeTestResult(true),
            hardwareProvider: new FixedHardwareProfileProvider(new HardwareProfile("windows", "x64", HasGpu: true, GpuDescription: "NVIDIA RTX")));

        StageRuntimePlan plan = await planner.PlanAsync(new StageRuntimePlanningRequest(
            RuntimeStage.Asr,
            PreferredModelAlias: "whisper-large-v3-turbo-fp16-din-onnx",
            PreferredExecutionProvider: ExecutionProviderKind.TensorRTRtx,
            RequirePreferredExecutionProvider: true));

        Assert.True(plan.IsRunnable(), $"Expected runnable plan, got {plan.Status}: {plan.Fallback}");
        Assert.Equal(WhisperDinModelId, plan.ModelId);
        Assert.Equal("whisper-din-onnx", plan.EngineFamily);
        Assert.Equal(ExecutionProviderKind.TensorRTRtx, plan.ExecutionProvider);
        Assert.Equal("windows-rtx", plan.Variant);
    }

    [Fact]
    public void OnnxPolicy_AllowsWhisperDinWhileKeepingDefaultOrder()
    {
        StageRuntimeRequirements requirements = OnnxRuntimeEngineFamilyPolicyContributor.Instance
            .GetStageRequirements([ExecutionProviderKind.TensorRTRtx, ExecutionProviderKind.DirectMl, ExecutionProviderKind.Cpu])[RuntimeStage.Asr];

        Assert.NotNull(requirements.AllowedEngineFamilies);
        Assert.Contains("whisper-din-onnx", requirements.AllowedEngineFamilies);
        Assert.Equal("parakeet-tdt-0.6b-v3", requirements.PreferredModelAliases[0]);
        Assert.Equal([ExecutionProviderKind.TensorRTRtx], requirements.AllowedProvidersByEngineFamily!["whisper-din-onnx"]);
    }
}
