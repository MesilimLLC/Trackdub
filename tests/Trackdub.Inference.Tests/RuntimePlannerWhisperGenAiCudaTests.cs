using Trackdub.Contracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Runtime.Planning;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Tests;

public sealed partial class RuntimePlannerTests
{
    private const string WhisperCudaModelId = "test/whisper-cuda";

    [Theory]
    [InlineData("windows", "whisper-genai", ExecutionProviderKind.Cpu)]
    [InlineData("linux", "whisper-genai", ExecutionProviderKind.Cuda)]
    [InlineData("windows", "whisper-onnx", ExecutionProviderKind.Cuda)]
    public async Task PlanAsync_AutomaticWhisperProvider_AvoidsCudaOnlyForGenAiOnWindows(
        string operatingSystem, string engineFamily, ExecutionProviderKind expected)
    {
        using var workspace = new RuntimePlannerTestWorkspace();

        StageRuntimePlan plan = await PlanWhisperWithCudaAsync(
            workspace, operatingSystem, engineFamily, new StageRuntimePlanningRequest(RuntimeStage.Asr));

        Assert.Equal(StageRuntimePlanStatus.Ready, plan.Status);
        Assert.Equal(expected, plan.ExecutionProvider);
    }

    [Fact]
    public async Task PlanAsync_PreferredCudaForGenAiWhisperOnWindows_FallsBackWithWarning()
    {
        using var workspace = new RuntimePlannerTestWorkspace();

        StageRuntimePlan plan = await PlanWhisperWithCudaAsync(
            workspace, "windows", "whisper-genai",
            new StageRuntimePlanningRequest(RuntimeStage.Asr, PreferredExecutionProvider: ExecutionProviderKind.Cuda));

        Assert.Equal(ExecutionProviderKind.Cpu, plan.ExecutionProvider);
        Assert.Contains(plan.Warnings, warning =>
            warning.Code == RuntimePlanWarningCode.PreferredExecutionProviderNotAllowedForEngine);
    }

    [Fact]
    public async Task PlanAsync_RequiredCudaForGenAiWhisperOnWindows_IsBlocked()
    {
        using var workspace = new RuntimePlannerTestWorkspace();

        StageRuntimePlan plan = await PlanWhisperWithCudaAsync(
            workspace, "windows", "whisper-genai",
            new StageRuntimePlanningRequest(
                RuntimeStage.Asr,
                PreferredExecutionProvider: ExecutionProviderKind.Cuda,
                RequirePreferredExecutionProvider: true));

        Assert.Equal(StageRuntimePlanStatus.Blocked, plan.Status);
        Assert.Null(plan.ExecutionProvider);
    }

    [Theory]
    [InlineData("whisper-genai", ExecutionProviderKind.Cuda, true, true)]
    [InlineData("whisper-genai", ExecutionProviderKind.Cuda, false, false)]
    [InlineData("whisper-genai", ExecutionProviderKind.Cpu, true, false)]
    [InlineData("phi-genai", ExecutionProviderKind.Cuda, true, false)]
    public void WhisperGenAiSmokeGuard_RefusesOnlyWindowsCuda(
        string engineFamily, ExecutionProviderKind provider, bool isWindows, bool rejected)
    {
        var request = new ExecutionProviderSmokeTestRequest(
            RuntimeStage.Asr, "model-id", "alias", engineFamily, "default", provider,
            ModelRootPath: "does-not-exist", EntryPath: "does-not-exist/model.onnx");

        Exception? failure = Record.Exception(
            () => OnnxExecutionProviderSmokeTester.ThrowIfHostFatalGenAiPairing(request, isWindows));

        Assert.Equal(rejected, failure is NotSupportedException);
    }

    [Fact]
    public async Task SmokeTest_WhisperGenAiOnWindowsCuda_FailsBeforeLoadingTheModel()
    {
        Assert.SkipUnless(OperatingSystem.IsWindows(), "The pairing is refused on Windows only.");
        var request = new ExecutionProviderSmokeTestRequest(
            RuntimeStage.Asr, "model-id", "alias", "whisper-genai", "default", ExecutionProviderKind.Cuda,
            ModelRootPath: "does-not-exist", EntryPath: "does-not-exist/model.onnx");

        ExecutionProviderSmokeTestResult result = await new OnnxExecutionProviderSmokeTester()
            .SmokeTestAsync(request, TestContext.Current.CancellationToken);

        Assert.False(result.Passed);
        Assert.Contains("Windows native CUDA", result.Detail, StringComparison.Ordinal);
    }

    private static Task<StageRuntimePlan> PlanWhisperWithCudaAsync(
        RuntimePlannerTestWorkspace workspace,
        string operatingSystem,
        string engineFamily,
        StageRuntimePlanningRequest request)
    {
        BundledModelManifestRegistry registry = workspace.WriteManifest(
            new ManifestSpec(
                ModelId: WhisperCudaModelId,
                Task: "asr",
                License: "MIT",
                CommercialAllowed: true,
                RequiresAttribution: false,
                RequiresUserConsent: false,
                VoiceCloning: false,
                EngineFamily: engineFamily,
                Aliases: ["whisper-tiny-genai"],
                RootFolder: "whisper-cuda",
                BenchmarkEntry: "model.onnx",
                Variants: [new ManifestVariantSpec("default", "model.onnx")],
                SourceLanguages: ["auto"]));
        string root = workspace.CreateCacheRoot(WhisperCudaModelId);
        workspace.WriteCacheFile(root, "model.onnx");
        RuntimePlanner planner = CreatePlanner(
            registry,
            [new(WhisperCudaModelId, root, "main", ValidSha256, DateTimeOffset.UtcNow)],
            [new(ExecutionProviderKind.Cuda, true), new(ExecutionProviderKind.Cpu, true)],
            _ => new ExecutionProviderSmokeTestResult(true),
            hardwareProvider: new FixedHardwareProfileProvider(
                new HardwareProfile(operatingSystem, "x64", HasGpu: true, GpuDescription: "NVIDIA RTX 5070")));
        return planner.PlanAsync(request);
    }
}
