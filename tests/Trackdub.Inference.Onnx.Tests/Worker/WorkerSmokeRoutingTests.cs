using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Runtime.Planning;
using Trackdub.Inference.Onnx.Worker;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.Tests.Worker;

public sealed class WorkerSmokeRoutingTests
{
    // The worker is a Windows executable; the Linux server image registers a client with nothing to launch.
    [Fact]
    public async Task Smoke_test_runs_in_process_when_no_worker_is_installed()
    {
        var worker = new UninstalledWorkerClient();
        var tester = new OnnxExecutionProviderSmokeTester(worker);

        ExecutionProviderSmokeTestResult result = await tester.SmokeTestAsync(
            new ExecutionProviderSmokeTestRequest(
                RuntimeStage.Tts, "onnx-community/Kokoro-82M-v1.0-ONNX", "kokoro-onnx", "kokoro", "default",
                ExecutionProviderKind.Cuda, "/models/kokoro", "/models/kokoro/onnx/model.onnx"),
            TestContext.Current.CancellationToken);

        Assert.Equal(0, worker.Requests);
        Assert.DoesNotContain("Inference worker", result.Detail ?? string.Empty);
    }

    private sealed class UninstalledWorkerClient : IInferenceWorkerClient
    {
        public int Requests { get; private set; }

        public bool IsInstalled => false;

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

        private InvalidOperationException NotInstalled()
        {
            Requests++;
            return new InvalidOperationException("The inference worker is not installed.");
        }
    }
}
