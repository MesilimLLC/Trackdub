using Trackdub.Domain;
using Trackdub.Inference.Onnx.Runtime.Planning;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Tests;

public sealed partial class RuntimePlannerTests
{
    private const string NemotronDiarizationModelId = "tonythethompson/nemotron-3-diarization-onnx";
    private const string NemotronDiarizationPinnedRevision = "5307809a3cb8762bc6c2379c21fce4a732dba144";

    [Fact]
    public void BundledManifest_NemotronDiarizationIsPinnedAndCommerciallyVerified()
    {
        BundledModelManifestRegistry registry = LoadBundledRegistry();
        BundledModelManifestEntry entry = Assert.Single(
            registry.Entries,
            candidate => candidate.ModelId == NemotronDiarizationModelId);

        Assert.Equal("diarization", entry.Task);
        Assert.Equal("nemotron-diarization", entry.EngineFamily);
        Assert.True(entry.ExplicitSelectionOnly);
        Assert.True(entry.CommercialAllowed);
        Assert.True(entry.CommercialUseVerified);
        Assert.True(entry.CommercialSafeMode);
        Assert.True(entry.RedistributionAllowed);
        Assert.True(entry.RequiresAttribution);
        Assert.False(entry.RequiresUserConsent);
        Assert.False(entry.VoiceCloning);
        Assert.Equal(NemotronDiarizationPinnedRevision, entry.Revision);
        Assert.Equal("diarization.onnx", Path.GetRelativePath(entry.RootDirectory, entry.DefaultBenchmarkEntryPath));
        Assert.Equal(
            "c44f0584bc5bb8114292b3573c512eb21dc61b45ccc86ee5526bc830d705bb64",
            entry.Sha256);

        string[] expectedFiles =
        [
            "README.md",
            "NOTICE.md",
            "LICENSE.OpenMDW-1.1",
            "diarization.onnx",
            "diarization.onnx.data",
            "metadata.json",
            "windows-rtx/diarization.onnx",
            "windows-rtx/diarization.onnx.data",
            "windows-rtx/metadata.json",
        ];

        Assert.Equal(expectedFiles.Length, entry.DownloadFileHashes.Count);
        Assert.Equal(expectedFiles.Length, entry.DownloadFileSources.Count);
        foreach (string file in expectedFiles)
        {
            Assert.True(entry.DownloadFileHashes.TryGetValue(file, out string? hash), $"Missing hash for {file}");
            Assert.Matches("^[0-9a-f]{64}$", hash);
            Assert.True(entry.DownloadFileSources.TryGetValue(file, out string? source), $"Missing source for {file}");
            Assert.Equal(
                $"https://huggingface.co/{NemotronDiarizationModelId}/resolve/{NemotronDiarizationPinnedRevision}/{file}",
                source);
        }

        BundledModelManifestVariant defaultVariant = Assert.Single(entry.Variants, v => v.Alias == "default");
        Assert.True(defaultVariant.IsDefault);
        Assert.Equal("diarization.onnx", Path.GetRelativePath(entry.RootDirectory, defaultVariant.EntryPath));

        BundledModelManifestVariant windowsRtxVariant = Assert.Single(entry.Variants, v => v.Alias == "windows-rtx");
        Assert.Equal(
            "windows-rtx/diarization.onnx",
            Path.GetRelativePath(entry.RootDirectory, windowsRtxVariant.EntryPath).Replace('\\', '/'));
        Assert.Equal(["trt-rtx"], windowsRtxVariant.SupportedProviders);
    }

    [Fact]
    public void OnnxPolicy_AllowsNemotronDiarizationWhileKeepingSortformerFirst()
    {
        StageRuntimeRequirements requirements = OnnxRuntimeEngineFamilyPolicyContributor.Instance
            .GetStageRequirements([ExecutionProviderKind.DirectMl, ExecutionProviderKind.Cpu])[RuntimeStage.Diarization];

        Assert.NotNull(requirements.AllowedEngineFamilies);
        Assert.Contains("sortformer", requirements.AllowedEngineFamilies);
        Assert.Contains("nemotron-diarization", requirements.AllowedEngineFamilies);
        Assert.Equal("diar-streaming-sortformer-4spk-v2.1", requirements.PreferredModelAliases[0]);
        Assert.Contains("nemotron-3-diarization", requirements.PreferredModelAliases);
    }

    [Fact]
    public async Task PlanAsync_AutomaticDiarizationKeepsSortformerEvenWhenNemotronIsCached()
    {
        const string sortformerModelId = "cgus/diar_streaming_sortformer_4spk-v2.1-onnx";
        using var workspace = new RuntimePlannerTestWorkspace();
        BundledModelManifestRegistry registry = LoadBundledRegistry();

        string sortformerRoot = workspace.CreateCacheRoot(sortformerModelId);
        workspace.WriteCacheFile(sortformerRoot, "onnx/model.onnx");
        string nemotronRoot = workspace.CreateCacheRoot(NemotronDiarizationModelId);
        workspace.WriteCacheFile(nemotronRoot, "diarization.onnx");
        workspace.WriteCacheFile(nemotronRoot, "diarization.onnx.data");
        workspace.WriteCacheFile(nemotronRoot, "metadata.json");

        RuntimePlanner planner = CreatePlanner(
            registry,
            [
                CreateCacheRecord(registry, sortformerModelId, sortformerRoot),
                CreateCacheRecord(registry, NemotronDiarizationModelId, nemotronRoot),
            ],
            [new(ExecutionProviderKind.DirectMl, true), new(ExecutionProviderKind.Cpu, true)],
            _ => new ExecutionProviderSmokeTestResult(true),
            hardwareProvider: new FixedHardwareProfileProvider(new HardwareProfile("windows", "x64", HasGpu: true, GpuDescription: "NVIDIA RTX")));

        StageRuntimePlan plan = await planner.PlanAsync(new StageRuntimePlanningRequest(RuntimeStage.Diarization));

        Assert.True(plan.IsRunnable());
        Assert.Equal(sortformerModelId, plan.ModelId);
        Assert.Equal("sortformer", plan.EngineFamily);
    }

    [Theory]
    [InlineData(ExecutionProviderKind.DirectMl, "default", "diarization.onnx")]
    [InlineData(ExecutionProviderKind.Cpu, "default", "diarization.onnx")]
    [InlineData(ExecutionProviderKind.TensorRTRtx, "windows-rtx", "windows-rtx/diarization.onnx")]
    public async Task PlanAsync_ExplicitNemotronDiarizationSelectsExpectedVariant(
        ExecutionProviderKind provider,
        string expectedVariant,
        string expectedEntryRelativePath)
    {
        using var workspace = new RuntimePlannerTestWorkspace();
        BundledModelManifestRegistry registry = LoadBundledRegistry();
        string nemotronRoot = workspace.CreateCacheRoot(NemotronDiarizationModelId);
        workspace.WriteCacheFile(nemotronRoot, "README.md");
        workspace.WriteCacheFile(nemotronRoot, "NOTICE.md");
        workspace.WriteCacheFile(nemotronRoot, "LICENSE.OpenMDW-1.1");
        workspace.WriteCacheFile(nemotronRoot, "diarization.onnx");
        workspace.WriteCacheFile(nemotronRoot, "diarization.onnx.data");
        workspace.WriteCacheFile(nemotronRoot, "metadata.json");
        workspace.WriteCacheFile(nemotronRoot, "windows-rtx/diarization.onnx");
        workspace.WriteCacheFile(nemotronRoot, "windows-rtx/diarization.onnx.data");
        workspace.WriteCacheFile(nemotronRoot, "windows-rtx/metadata.json");

        RuntimePlanner planner = CreatePlanner(
            registry,
            [CreateCacheRecord(registry, NemotronDiarizationModelId, nemotronRoot)],
            [new(provider, true), new(ExecutionProviderKind.Cpu, true)],
            _ => new ExecutionProviderSmokeTestResult(true),
            hardwareProvider: new FixedHardwareProfileProvider(new HardwareProfile("windows", "x64", HasGpu: true, GpuDescription: "NVIDIA RTX")));

        StageRuntimePlan plan = await planner.PlanAsync(new StageRuntimePlanningRequest(
            RuntimeStage.Diarization,
            PreferredModelAlias: "nemotron-3-diarization",
            PreferredExecutionProvider: provider,
            RequirePreferredExecutionProvider: true));

        Assert.True(plan.IsRunnable(), $"Expected runnable plan for {provider}, got {plan.Status}: {plan.Fallback}");
        Assert.Equal(NemotronDiarizationModelId, plan.ModelId);
        Assert.Equal("nemotron-diarization", plan.EngineFamily);
        Assert.Equal(provider, plan.ExecutionProvider);
        Assert.Equal(expectedVariant, plan.Variant);
        Assert.Equal(
            Path.GetFullPath(Path.Join(nemotronRoot, expectedEntryRelativePath)),
            Path.GetFullPath(plan.ModelEntryPath!));
    }
}
