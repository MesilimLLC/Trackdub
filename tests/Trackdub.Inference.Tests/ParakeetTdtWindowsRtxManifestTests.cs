using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Tests;

public sealed partial class RuntimePlannerTests
{
    private const string ParakeetV3ModelId = "tonythethompson/parakeet-tdt-0.6b-v3-onnx";
    private const string ParakeetV3PinnedRevision = "85b9184ea09daf0c2b250b697dbe63a13976af2e";

    [Fact]
    public void BundledManifest_ParakeetV3IncludesPinnedWindowsRtxDinVariant()
    {
        BundledModelManifestRegistry registry = LoadBundledRegistry();
        BundledModelManifestEntry entry = Assert.Single(
            registry.Entries,
            candidate => candidate.ModelId == ParakeetV3ModelId);

        Assert.Equal("asr", entry.Task);
        Assert.Equal("parakeet-tdt", entry.EngineFamily);
        Assert.Equal(ParakeetV3PinnedRevision, entry.Revision);
        Assert.Equal("98a74b21b4cc0017c1e7030319a4a96f4a9506e50f0708f3a516d02a77c96bb1", entry.Sha256);

        string[] expectedFiles =
        [
            "README.md",
            "NOTICE.md",
            "LICENSE.CC-BY-4.0",
            "config.json",
            "vocab.txt",
            "nemo128.onnx",
            "encoder-model.onnx",
            "encoder-model.onnx.data",
            "decoder_joint-model.onnx",
            "windows-rtx/encoder.onnx",
            "windows-rtx/predict_step.onnx",
            "windows-rtx/metadata.json",
            "windows-rtx/tokenizer.json",
        ];

        Assert.Equal(expectedFiles.Length, entry.DownloadFileHashes.Count);
        Assert.Equal(expectedFiles.Length, entry.DownloadFileSources.Count);
        foreach (string file in expectedFiles)
        {
            Assert.True(entry.DownloadFileHashes.TryGetValue(file, out string? hash), $"Missing hash for {file}");
            Assert.Matches("^[0-9a-f]{64}$", hash);
            Assert.True(entry.DownloadFileSources.TryGetValue(file, out string? source), $"Missing source for {file}");
            Assert.Equal(
                $"https://huggingface.co/{ParakeetV3ModelId}/resolve/{ParakeetV3PinnedRevision}/{file}",
                source);
        }

        BundledModelManifestVariant defaultVariant = Assert.Single(entry.Variants, v => v.Alias == "default");
        Assert.True(defaultVariant.IsDefault);
        Assert.Equal("encoder-model.onnx", Path.GetRelativePath(entry.RootDirectory, defaultVariant.EntryPath));
        // Keep default.SupportedProviders empty so non-listed EPs (e.g. CoreML) remain eligible.
        Assert.NotNull(defaultVariant.SupportedProviders);
        Assert.Empty(defaultVariant.SupportedProviders);

        BundledModelManifestVariant rtxVariant = Assert.Single(entry.Variants, v => v.Alias == "windows-rtx-din");
        Assert.Equal(
            "windows-rtx/encoder.onnx",
            Path.GetRelativePath(entry.RootDirectory, rtxVariant.EntryPath).Replace('\\', '/'));
        Assert.Equal(["trt-rtx"], rtxVariant.SupportedProviders);
    }

    [Fact]
    public async Task PlanAsync_ParakeetV3WindowsRtxVariantSelectsDinEncoderOnTrtRtx()
    {
        using var workspace = new RuntimePlannerTestWorkspace();
        BundledModelManifestRegistry registry = LoadBundledRegistry();
        string root = workspace.CreateCacheRoot(ParakeetV3ModelId);
        foreach (string file in new[]
        {
            "README.md", "NOTICE.md", "LICENSE.CC-BY-4.0", "nemo128.onnx",
            "windows-rtx/encoder.onnx", "windows-rtx/predict_step.onnx",
            "windows-rtx/metadata.json", "windows-rtx/tokenizer.json",
        })
        {
            workspace.WriteCacheFile(root, file);
        }

        RuntimePlanner planner = CreatePlanner(
            registry,
            [CreateCacheRecord(registry, ParakeetV3ModelId, root)],
            [new(ExecutionProviderKind.TensorRTRtx, true), new(ExecutionProviderKind.DirectMl, true), new(ExecutionProviderKind.Cpu, true)],
            _ => new ExecutionProviderSmokeTestResult(true),
            hardwareProvider: new FixedHardwareProfileProvider(new HardwareProfile("windows", "x64", HasGpu: true, GpuDescription: "NVIDIA RTX")));

        StageRuntimePlan plan = await planner.PlanAsync(new StageRuntimePlanningRequest(
            RuntimeStage.Asr,
            PreferredModelAlias: "parakeet-tdt-0.6b-v3",
            PreferredModelVariantAlias: "windows-rtx-din",
            PreferredExecutionProvider: ExecutionProviderKind.TensorRTRtx,
            RequirePreferredExecutionProvider: true));

        Assert.Equal(StageRuntimePlanStatus.Ready, plan.Status);
        Assert.Equal(ExecutionProviderKind.TensorRTRtx, plan.ExecutionProvider);
        Assert.Equal("windows-rtx-din", plan.Variant);
        Assert.Equal(
            Path.GetFullPath(Path.Join(root, "windows-rtx/encoder.onnx")),
            Path.GetFullPath(plan.ModelEntryPath!));
    }
}
