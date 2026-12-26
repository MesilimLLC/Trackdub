using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Runtime.Planning;
using Trackdub.Inference.Onnx.Worker;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.Tests.Worker;

public sealed class WorkerSmokeRoutingTests
{
    [Fact]
    public void WorkerPlan_RoundTripsPlannedHardwareBinding()
    {
        var plan = new StageRuntimePlan
        {
            Stage = RuntimeStage.Translation,
            Status = StageRuntimePlanStatus.Ready,
            ExecutionProvider = ExecutionProviderKind.Cuda,
            DeviceIndex = 2,
            PlannedDeviceKind = DeviceKind.DiscreteGpu,
            HardwareVendorId = 0x10DE,
            HardwareDeviceId = 0x2704,
            HardwareBindingKey = "hmac-sha256-v1:test-device",
            AdapterLuid = 0x12345678,
        };

        StageRuntimePlan roundTripped = WorkerPlan.From(plan).ToStageRuntimePlan();

        Assert.Equal(plan.DeviceIndex, roundTripped.DeviceIndex);
        Assert.Equal(plan.PlannedDeviceKind, roundTripped.PlannedDeviceKind);
        Assert.Equal(plan.HardwareVendorId, roundTripped.HardwareVendorId);
        Assert.Equal(plan.HardwareDeviceId, roundTripped.HardwareDeviceId);
        Assert.Equal(plan.HardwareBindingKey, roundTripped.HardwareBindingKey);
        Assert.Equal(plan.AdapterLuid, roundTripped.AdapterLuid);
    }

    // The worker is a Windows executable; the Linux server image registers a client with nothing to launch.
    // Production Phi and Qwen CUDA translation on Windows throws without it, so only those smoke tests still ask for it.
    [Theory]
    [InlineData(RuntimeStage.Tts, "kokoro", true, 0)]
    [InlineData(RuntimeStage.Tts, "kokoro", false, 0)]
    [InlineData(RuntimeStage.Separation, "sam-audio", true, 0)]
    [InlineData(RuntimeStage.Translation, "qwen-genai", false, 0)]
    [InlineData(RuntimeStage.Translation, "qwen-genai", true, 1)]
    [InlineData(RuntimeStage.Translation, "phi-genai", false, 0)]
    [InlineData(RuntimeStage.Translation, "phi-genai", true, 1)]
    public async Task Smoke_without_an_installed_worker_asks_for_it_only_for_Windows_genai_translation(
        RuntimeStage stage, string engineFamily, bool isWindowsHost, int expectedWorkerRequests)
    {
        var worker = new StubWorkerClient();
        var tester = new OnnxExecutionProviderSmokeTester(worker, isWindowsHost);

        ExecutionProviderSmokeTestResult result = await tester.SmokeTestAsync(
            new ExecutionProviderSmokeTestRequest(
                stage, "model-id", "model-alias", engineFamily, "default",
                ExecutionProviderKind.Cuda, "/models/missing", "/models/missing/model.onnx"),
            TestContext.Current.CancellationToken);

        Assert.False(result.Passed);
        Assert.Equal(expectedWorkerRequests, worker.Requests);
        Assert.Equal(
            expectedWorkerRequests > 0,
            (result.Detail ?? string.Empty).Contains("inference worker is not installed", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData(RuntimeStage.Vad, "silero-vad")]
    [InlineData(RuntimeStage.Diarization, "sortformer")]
    [InlineData(RuntimeStage.Translation, "opus-mt")]
    [InlineData(RuntimeStage.Tts, "qwen3-tts")]
    [InlineData(RuntimeStage.Tts, "cosyvoice")]
    public async Task Cuda_speech_smoke_uses_the_workers_matching_stage(RuntimeStage stage, string family)
    {
        var worker = new StubWorkerClient(isInstalled: true);
        var tester = new OnnxExecutionProviderSmokeTester(worker, isWindowsHost: true);
        var request = new ExecutionProviderSmokeTestRequest(
            stage, "model-id", "model-alias", family, "default",
            ExecutionProviderKind.Cuda, "/models", "/models/model.onnx");

        ExecutionProviderSmokeTestResult result = await tester.SmokeTestAsync(request, TestContext.Current.CancellationToken);

        Assert.True(result.Passed);
        Assert.Same(request, worker.SpeechSmokeRequest);
    }

    private sealed class StubWorkerClient(bool isInstalled = false) : IInferenceWorkerClient
    {
        public int Requests { get; private set; }

        public bool IsInstalled => isInstalled;

        public ExecutionProviderSmokeTestRequest? SpeechSmokeRequest { get; private set; }

        public Task<WorkerHelloResult?> TryGetHelloAsync(CancellationToken cancellationToken) =>
            Task.FromResult<WorkerHelloResult?>(null);

        public Task<WorkerTranslationResult> TranslateAsync(
            TranslationRequest request,
            StageRuntimePlan plan,
            CancellationToken cancellationToken,
            bool nonEvictingWarmup = false) =>
            throw NotInstalled();

        public Task<TtsSynthesisResult> SynthesizeTtsAsync(
            TtsSynthesisRequest request, StageRuntimePlan plan, CancellationToken cancellationToken) =>
            throw NotInstalled();

        public Task<WorkerWarmResult> WarmTtsAsync(StageRuntimePlan plan, CancellationToken cancellationToken) =>
            throw NotInstalled();

        public Task<WorkerSeparationResult> SeparateAsync(
            StemSeparationRequest request,
            StageRuntimePlan plan,
            IProgress<StemSeparationProgress>? progress,
            CancellationToken cancellationToken) =>
            throw NotInstalled();

        public Task<WorkerSeparationSmokeResult> SmokeTestSeparationAsync(StageRuntimePlan plan, CancellationToken cancellationToken) =>
            throw NotInstalled();

        private InvalidOperationException NotInstalled()
        {
            Requests++;
            return new InvalidOperationException("The inference worker is not installed.");
        }

        public Task<ExecutionProviderSmokeTestResult> SmokeTestSpeechAnalysisAsync(
            ExecutionProviderSmokeTestRequest request, CancellationToken cancellationToken)
        {
            SpeechSmokeRequest = request;
            return Task.FromResult(new ExecutionProviderSmokeTestResult(true));
        }
    }
}
