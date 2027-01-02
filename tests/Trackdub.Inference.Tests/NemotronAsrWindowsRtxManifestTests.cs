using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Tests;

public sealed partial class RuntimePlannerTests
{
    private const string NemotronAsrModelId = "tonythethompson/nemotron-3.5-asr-streaming-0.6b-onnx";
    private const string NemotronAsrPinnedRevision = "eab33589dd7f7dbc8483c46f23520081f3817110";

    [Fact]
    public void BundledManifest_NemotronAsrIncludesPinnedWindowsRtxDinVariant()
    {
        BundledModelManifestRegistry registry = LoadBundledRegistry();
        BundledModelManifestEntry entry = Assert.Single(
            registry.Entries,
            candidate => candidate.ModelId == NemotronAsrModelId);

        Assert.Equal("asr", entry.Task);
        Assert.Equal("nemotron-asr", entry.EngineFamily);
        Assert.Equal(NemotronAsrPinnedRevision, entry.Revision);
        Assert.Contains("trt-rtx", entry.ExpectedRuntime ?? string.Empty);
        Assert.Equal("d569fbe78b48fbb04e169d324f5d25463838ceed7b5fc3bfe209872441979bd9", entry.Sha256);

        string[] expectedFiles =
        [
            "README.md",
            "NOTICE.md",
            "LICENSE.OpenMDW-1.1",
            "config.json",
            "encoder.onnx",
            "encoder.onnx.data",
            "decoder_joint.onnx",
            "tokenizer.model",
            "windows-rtx/preprocessor.onnx",
            "windows-rtx/encoder_step.onnx",
            "windows-rtx/predict_step.onnx",
            "windows-rtx/metadata.json",
            "windows-rtx/decoder_init_hidden.f32",
            "windows-rtx/decoder_init_cell.f32",
            "windows-rtx/tokenizer.model",
            "windows-rtx/vocab.txt",
        ];

        Assert.Equal(expectedFiles.Length, entry.DownloadFileHashes.Count);
        Assert.Equal(expectedFiles.Length, entry.DownloadFileSources.Count);
        foreach (string file in expectedFiles)
        {
            Assert.True(entry.DownloadFileHashes.TryGetValue(file, out string? hash), $"Missing hash for {file}");
            Assert.Matches("^[0-9a-f]{64}$", hash);
            Assert.True(entry.DownloadFileSources.TryGetValue(file, out string? source), $"Missing source for {file}");
            Assert.Equal(
                $"https://huggingface.co/{NemotronAsrModelId}/resolve/{NemotronAsrPinnedRevision}/{file}",
                source);
        }

        BundledModelManifestVariant defaultVariant = Assert.Single(entry.Variants, v => v.Alias == "default");
        Assert.True(defaultVariant.IsDefault);
        Assert.Equal("encoder.onnx", Path.GetRelativePath(entry.RootDirectory, defaultVariant.EntryPath));
        // Leave default.SupportedProviders unrestricted so non-listed EPs (e.g. CoreML on macOS)
        // stay eligible; automatic Windows TRT-RTX exclusion for FP32 nemotron-asr is enforced by
        // OnnxRuntimeEngineFamilyPolicyContributor (see NemotronAsrTrtRtxPolicyTests).
        Assert.NotNull(defaultVariant.SupportedProviders);
        Assert.Empty(defaultVariant.SupportedProviders);

        BundledModelManifestVariant rtxVariant = Assert.Single(entry.Variants, v => v.Alias == "windows-rtx-din");
        Assert.Equal(
            "windows-rtx/encoder_step.onnx",
            Path.GetRelativePath(entry.RootDirectory, rtxVariant.EntryPath).Replace('\\', '/'));
        Assert.Equal(["trt-rtx"], rtxVariant.SupportedProviders);
    }

    [Fact]
    public async Task PlanAsync_NemotronAsrWindowsRtxVariantSelectsEncoderStepOnTrtRtx()
    {
        using var workspace = new RuntimePlannerTestWorkspace();
        BundledModelManifestRegistry registry = LoadBundledRegistry();
        string root = workspace.CreateCacheRoot(NemotronAsrModelId);
        foreach (string file in new[]
        {
            "README.md", "NOTICE.md", "LICENSE.OpenMDW-1.1",
            "windows-rtx/preprocessor.onnx", "windows-rtx/encoder_step.onnx", "windows-rtx/predict_step.onnx",
            "windows-rtx/metadata.json", "windows-rtx/decoder_init_hidden.f32", "windows-rtx/decoder_init_cell.f32",
            "windows-rtx/tokenizer.model", "windows-rtx/vocab.txt",
        })
        {
            workspace.WriteCacheFile(root, file);
        }

        RuntimePlanner planner = CreatePlanner(
            registry,
            [CreateCacheRecord(registry, NemotronAsrModelId, root)],
            [new(ExecutionProviderKind.TensorRTRtx, true), new(ExecutionProviderKind.DirectMl, true), new(ExecutionProviderKind.Cpu, true)],
            _ => new ExecutionProviderSmokeTestResult(true),
            hardwareProvider: new FixedHardwareProfileProvider(new HardwareProfile("windows", "x64", HasGpu: true, GpuDescription: "NVIDIA RTX")));

        StageRuntimePlan plan = await planner.PlanAsync(new StageRuntimePlanningRequest(
            RuntimeStage.Asr,
            PreferredModelAlias: "nemotron-3.5-asr",
            PreferredModelVariantAlias: "windows-rtx-din",
            PreferredExecutionProvider: ExecutionProviderKind.TensorRTRtx,
            RequirePreferredExecutionProvider: true));

        Assert.True(plan.IsRunnable(), $"Expected runnable plan, got {plan.Status}: {plan.Fallback}");
        Assert.Equal(NemotronAsrModelId, plan.ModelId);
        Assert.Equal("nemotron-asr", plan.EngineFamily);
        Assert.Equal("windows-rtx-din", plan.Variant);
        Assert.Equal(ExecutionProviderKind.TensorRTRtx, plan.ExecutionProvider);
        Assert.Equal(
            Path.GetFullPath(Path.Join(root, "windows-rtx/encoder_step.onnx")),
            Path.GetFullPath(plan.ModelEntryPath!));
        Assert.DoesNotContain(plan.Warnings, warning => warning.Code == RuntimePlanWarningCode.ExpectedRuntimeMismatch);
    }

    [Fact]
    public async Task PlanAsync_NemotronAsrDefaultVariantRemainsSelectedWithoutDinOptIn()
    {
        using var workspace = new RuntimePlannerTestWorkspace();
        BundledModelManifestRegistry registry = LoadBundledRegistry();
        string root = workspace.CreateCacheRoot(NemotronAsrModelId);
        foreach (string file in new[]
        {
            "README.md", "NOTICE.md", "LICENSE.OpenMDW-1.1",
            "config.json", "encoder.onnx", "encoder.onnx.data", "decoder_joint.onnx", "tokenizer.model",
        })
        {
            workspace.WriteCacheFile(root, file);
        }

        RuntimePlanner planner = CreatePlanner(
            registry,
            [CreateCacheRecord(registry, NemotronAsrModelId, root)],
            [new(ExecutionProviderKind.TensorRTRtx, true), new(ExecutionProviderKind.DirectMl, true), new(ExecutionProviderKind.Cpu, true)],
            _ => new ExecutionProviderSmokeTestResult(true),
            hardwareProvider: new FixedHardwareProfileProvider(new HardwareProfile("windows", "x64", HasGpu: true, GpuDescription: "NVIDIA RTX")));

        StageRuntimePlan plan = await planner.PlanAsync(new StageRuntimePlanningRequest(
            RuntimeStage.Asr,
            PreferredModelAlias: "nemotron-3.5-asr",
            PreferredExecutionProvider: ExecutionProviderKind.TensorRTRtx,
            RequirePreferredExecutionProvider: true));

        Assert.True(plan.IsRunnable(), $"Expected runnable plan, got {plan.Status}: {plan.Fallback}");
        Assert.Equal("default", plan.Variant);
        Assert.Equal(ExecutionProviderKind.TensorRTRtx, plan.ExecutionProvider);
        Assert.Equal(
            Path.GetFullPath(Path.Join(root, "encoder.onnx")),
            Path.GetFullPath(plan.ModelEntryPath!));
    }

    [Fact]
    public async Task PlanAsync_NemotronAsrDinOnlyInstallDoesNotAutoSelectDinVariant()
    {
        using var workspace = new RuntimePlannerTestWorkspace();
        BundledModelManifestRegistry registry = LoadBundledRegistry();
        string root = workspace.CreateCacheRoot(NemotronAsrModelId);
        foreach (string file in new[]
        {
            "README.md", "NOTICE.md", "LICENSE.OpenMDW-1.1",
            "windows-rtx/preprocessor.onnx", "windows-rtx/encoder_step.onnx", "windows-rtx/predict_step.onnx",
            "windows-rtx/metadata.json", "windows-rtx/decoder_init_hidden.f32", "windows-rtx/decoder_init_cell.f32",
            "windows-rtx/tokenizer.model", "windows-rtx/vocab.txt",
        })
        {
            workspace.WriteCacheFile(root, file);
        }

        RuntimePlanner planner = CreatePlanner(
            registry,
            [CreateCacheRecord(registry, NemotronAsrModelId, root)],
            [new(ExecutionProviderKind.TensorRTRtx, true), new(ExecutionProviderKind.DirectMl, true), new(ExecutionProviderKind.Cpu, true)],
            _ => new ExecutionProviderSmokeTestResult(true),
            hardwareProvider: new FixedHardwareProfileProvider(new HardwareProfile("windows", "x64", HasGpu: true, GpuDescription: "NVIDIA RTX")));

        StageRuntimePlan plan = await planner.PlanAsync(new StageRuntimePlanningRequest(
            RuntimeStage.Asr,
            PreferredModelAlias: "nemotron-3.5-asr",
            PreferredExecutionProvider: ExecutionProviderKind.TensorRTRtx,
            RequirePreferredExecutionProvider: true));

        Assert.Equal(StageRuntimePlanStatus.DownloadRequired, plan.Status);
        Assert.Equal("default", plan.Variant);
        string[] requiredPaths = plan.RequiredModelRelativePaths.Select(static path => path.Replace('\\', '/')).ToArray();
        Assert.Contains("encoder.onnx", requiredPaths);
        Assert.DoesNotContain("windows-rtx/encoder_step.onnx", requiredPaths);
    }
}
