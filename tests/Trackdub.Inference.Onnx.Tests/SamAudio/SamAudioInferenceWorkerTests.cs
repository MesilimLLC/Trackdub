using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Audio;
using Trackdub.Inference.Onnx.Audio;
using Trackdub.Inference.Onnx.Pool;
using Trackdub.Inference.Onnx.Runtime.Planning;
using Trackdub.Inference.Onnx.SamAudio;
using Trackdub.Inference.Onnx.Worker;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Inference.SamAudio;

namespace Trackdub.Inference.Onnx.Tests.SamAudio;

/// <summary>Which process runs a SAM-Audio plan, and what the worker accepts and releases.</summary>
public sealed class SamAudioInferenceWorkerTests : IDisposable
{
    private readonly string directory = Directory.CreateDirectory(Path.Join(Path.GetTempPath(), Guid.NewGuid().ToString("N"))).FullName;

    public void Dispose() => Directory.Delete(directory, recursive: true);

    [Fact]
    public async Task A_cuda_plan_runs_in_the_worker_when_this_process_has_no_cuda()
    {
        FakeWorker worker = new();
        FakeSeparator inProcess = new();
        SamAudioStemSeparationEngine engine = new(inProcess, worker, static () => false);

        StemSeparationResult result = await engine.SeparateAsync(Request(), Plan(), null, TestContext.Current.CancellationToken);

        Assert.Same(worker.Response.Result, result);
        Assert.Equal("cuda", engine.LastExecutionSummary?.SelectedProvider);
        Assert.Equal((1, 0), (worker.Separations, inProcess.Runs));
    }

    [Fact]
    public async Task The_workers_memory_is_reserved_on_device_0_where_its_sessions_run()
    {
        InferenceSessionPool pool = InferenceSessionPool.Shared;
        long overflow = pool.MemoryBudgetMb - Math.Min(SamAudioStemSeparationEngine.WorkerGpuMemoryMb, pool.MemoryBudgetMb) + 1;
        bool fitsBesideTheReservation = true;
        FakeWorker worker = new()
        {
            OnSeparate = () =>
            {
                using ExternalMemoryReservation? probe = pool.TryReserveExternalWithoutEvictionAsync(
                    new ExternalReservationRequest(ExecutionProviderKind.Cuda, 0, overflow), CancellationToken.None).GetAwaiter().GetResult();
                fitsBesideTheReservation = probe is not null;
            },
        };

        await new SamAudioStemSeparationEngine(new FakeSeparator(), worker, static () => false)
            .SeparateAsync(Request(), Plan() with { DeviceIndex = 1 }, null, TestContext.Current.CancellationToken);

        Assert.False(fitsBesideTheReservation);
    }

    [Theory]
    [InlineData(ExecutionProviderKind.Cuda, true)]
    [InlineData(ExecutionProviderKind.Cpu, false)]
    public async Task Other_plans_run_in_this_process(ExecutionProviderKind provider, bool hostListsCuda)
    {
        FakeWorker worker = new();
        FakeSeparator inProcess = new();

        await new SamAudioStemSeparationEngine(inProcess, worker, () => hostListsCuda)
            .SeparateAsync(Request(), Plan() with { ExecutionProvider = provider }, null, TestContext.Current.CancellationToken);

        Assert.Equal((0, 1), (worker.Separations, inProcess.Runs));
    }

    [Fact]
    public async Task A_worker_failure_is_reported_as_is_and_leaves_no_stems()
    {
        StemSeparationRequest request = Request();
        FakeSeparator inProcess = new();
        FakeWorker worker = new()
        {
            OnSeparate = () =>
            {
                File.WriteAllText(request.VocalsOutputPath, "partial");
                throw new InferenceWorkerException("The inference worker exited unexpectedly.");
            },
        };

        InferenceWorkerException error = await Assert.ThrowsAsync<InferenceWorkerException>(() =>
            new SamAudioStemSeparationEngine(inProcess, worker, static () => false)
                .SeparateAsync(request, Plan(), null, TestContext.Current.CancellationToken));

        Assert.Equal("The inference worker exited unexpectedly.", error.Message);
        Assert.False(File.Exists(request.VocalsOutputPath));
        Assert.Equal(0, inProcess.Runs);
    }

    [Fact]
    public async Task The_worker_writes_the_stems_reports_progress_and_releases_the_model()
    {
        int releases = 0;
        List<StemSeparationProgress> reports = [];
        SamAudioWorkerHost host = Host(new FakeSeparator(), () => releases++);
        StemSeparationRequest request = Request();

        WorkerSeparationResult response = await host.SeparateAsync(
            new WorkerSeparationRequest(request, WorkerPlan.From(Plan())), new InlineProgress(reports.Add), TestContext.Current.CancellationToken);

        Assert.True(File.Exists(request.VocalsOutputPath));
        Assert.True(File.Exists(request.AmbianceOutputPath));
        Assert.Equal("sam-audio", response.Result.Metadata!["engine_family"]);
        Assert.Equal("cuda", response.ExecutionSummary?.SelectedProvider);
        Assert.Single(reports);
        Assert.Equal(1, releases);
    }

    [Fact]
    public async Task The_worker_releases_the_model_after_a_failure()
    {
        int releases = 0;
        FakeSeparator failing = new() { Failure = new InvalidOperationException("no memory") };

        await Assert.ThrowsAsync<InvalidOperationException>(() => Host(failing, () => releases++).SeparateAsync(
            new WorkerSeparationRequest(Request(), WorkerPlan.From(Plan())), new InlineProgress(static _ => { }), TestContext.Current.CancellationToken));

        Assert.Equal(1, releases);
    }

    [Theory]
    [InlineData("spleeter", RuntimeStage.Separation, ExecutionProviderKind.Cuda)]
    [InlineData("sam-audio", RuntimeStage.Tts, ExecutionProviderKind.Cuda)]
    [InlineData("sam-audio", RuntimeStage.Separation, ExecutionProviderKind.Cpu)]
    public async Task The_worker_rejects_other_plans(string family, RuntimeStage stage, ExecutionProviderKind provider)
    {
        WorkerPlan plan = WorkerPlan.From(Plan() with { EngineFamily = family, Stage = stage, ExecutionProvider = provider });
        SamAudioWorkerHost host = Host(new FakeSeparator(), static () => { });

        await Assert.ThrowsAsync<NotSupportedException>(() => host.SeparateAsync(
            new WorkerSeparationRequest(Request(), plan), new InlineProgress(static _ => { }), TestContext.Current.CancellationToken));
        await Assert.ThrowsAsync<NotSupportedException>(() => host.SmokeTestAsync(plan, TestContext.Current.CancellationToken));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task The_cuda_smoke_test_reports_the_workers_verdict(bool passed)
    {
        FakeWorker worker = new() { Smoke = new WorkerSeparationSmokeResult(passed, "detail") };

        ExecutionProviderSmokeTestResult result = await new OnnxExecutionProviderSmokeTester(worker, isWindowsHost: true).SmokeTestAsync(
            new ExecutionProviderSmokeTestRequest(
                RuntimeStage.Separation, "model", "sam-audio", "sam-audio", "default", ExecutionProviderKind.Cuda, directory, ModelPath),
            TestContext.Current.CancellationToken);

        Assert.Equal(passed, result.Passed);
        Assert.Contains("detail", result.Detail, StringComparison.Ordinal);
        Assert.Equal(ModelPath, worker.SmokePlan?.ModelEntryPath);
    }

    [Fact]
    public async Task The_worker_smoke_tests_the_planned_device()
    {
        RecordingSmokeTester smokeTester = new();
        SamAudioWorkerHost host = new(
            () => new SamAudioStemSeparationEngine(new FakeSeparator()), smokeTester, static () => Task.CompletedTask);
        StageRuntimePlan plan = Plan() with
        {
            DeviceIndex = 1,
            PlannedDeviceKind = DeviceKind.DiscreteGpu,
            HardwareVendorId = 0x10DE,
            HardwareDeviceId = 0x2684,
            HardwareBindingKey = "gpu-one",
            AdapterLuid = 42,
            RequirePreferredExecutionProvider = true,
            HasExplicitProviderPreference = true,
        };

        await host.SmokeTestAsync(WorkerPlan.From(plan), TestContext.Current.CancellationToken);

        ExecutionProviderSmokeTestRequest request = Assert.IsType<ExecutionProviderSmokeTestRequest>(smokeTester.Request);
        Assert.Equal(
            (plan.DeviceIndex, plan.PlannedDeviceKind, plan.HardwareVendorId, plan.HardwareDeviceId, plan.HardwareBindingKey),
            (request.DeviceIndex, request.PlannedDeviceKind, request.HardwareVendorId, request.HardwareDeviceId, request.HardwareBindingKey));
        Assert.Equal((plan.AdapterLuid, true, true), (request.AdapterLuid, request.RequirePreferredExecutionProvider, request.HasExplicitProviderPreference));
    }

    private sealed class RecordingSmokeTester : IExecutionProviderSmokeTester
    {
        public ExecutionProviderSmokeTestRequest? Request { get; private set; }

        public Task<ExecutionProviderSmokeTestResult> SmokeTestAsync(
            ExecutionProviderSmokeTestRequest request, CancellationToken cancellationToken = default)
        {
            Request = request;
            return Task.FromResult(new ExecutionProviderSmokeTestResult(true, "ok"));
        }
    }

    private string ModelPath => Path.Join(directory, "dit_step.onnx");

    private StageRuntimePlan Plan() => new()
    {
        Stage = RuntimeStage.Separation,
        Status = StageRuntimePlanStatus.Ready,
        EngineFamily = "sam-audio",
        ExecutionProvider = ExecutionProviderKind.Cuda,
        ModelEntryPath = ModelPath,
        ModelRootPath = directory,
    };

    private StemSeparationRequest Request()
    {
        string source = Path.Join(directory, "source.wav");
        File.WriteAllBytes(source, WaveAudioWriter.EncodePcm16([new float[4800]], SamAudioModelConstants.SampleRate));
        return new StemSeparationRequest(source, Path.Join(directory, "vocals.wav"), Path.Join(directory, "ambiance.wav"));
    }

    private static SamAudioWorkerHost Host(ISamAudioSeparator separator, Action release) =>
        new(
            () => new SamAudioStemSeparationEngine(separator),
            new OnnxExecutionProviderSmokeTester(),
            () =>
            {
                release();
                return Task.CompletedTask;
            });

    private sealed class FakeSeparator : ISamAudioSeparator
    {
        public int Runs { get; private set; }

        public Exception? Failure { get; init; }

        public Task<SamAudioSeparation> SeparateAsync(
            SamAudioSeparatorRequest request, IProgress<StemSeparationProgress>? progress, CancellationToken cancellationToken)
        {
            Runs++;
            progress?.Report(new StemSeparationProgress(1, 1, 0, 1));
            return Failure is not null
                ? Task.FromException<SamAudioSeparation>(Failure)
                : Task.FromResult(new SamAudioSeparation(request.Channels, request.Channels, 1));
        }
    }

    private sealed class FakeWorker : IInferenceWorkerClient
    {
        public int Separations { get; private set; }

        public Action? OnSeparate { get; init; }

        public WorkerSeparationResult Response { get; } = new(
            new StemSeparationResult(1, 48000, 1, new Dictionary<string, string> { ["engine_family"] = "sam-audio" }),
            new StageRuntimeExecutionSummary("cuda", "cuda", "model", "sam-audio", "default", "worker"));

        public WorkerSeparationSmokeResult Smoke { get; init; } = new(true, null);

        public StageRuntimePlan? SmokePlan { get; private set; }

        public bool IsInstalled => true;

        public Task<WorkerSeparationResult> SeparateAsync(
            StemSeparationRequest request, StageRuntimePlan plan, IProgress<StemSeparationProgress>? progress, CancellationToken cancellationToken)
        {
            Separations++;
            OnSeparate?.Invoke();
            return Task.FromResult(Response);
        }

        public Task<WorkerSeparationSmokeResult> SmokeTestSeparationAsync(StageRuntimePlan plan, CancellationToken cancellationToken)
        {
            SmokePlan = plan;
            return Task.FromResult(Smoke);
        }

        public Task<WorkerHelloResult?> TryGetHelloAsync(CancellationToken cancellationToken) => Task.FromResult<WorkerHelloResult?>(null);

        public Task<WorkerTranslationResult> TranslateAsync(
            TranslationRequest request, StageRuntimePlan plan, CancellationToken cancellationToken, bool nonEvictingWarmup = false) =>
            throw new NotSupportedException();

        public Task<TtsSynthesisResult> SynthesizeTtsAsync(
            TtsSynthesisRequest request, StageRuntimePlan plan, CancellationToken cancellationToken) => throw new NotSupportedException();

        public Task<WorkerWarmResult> WarmTtsAsync(StageRuntimePlan plan, CancellationToken cancellationToken) => throw new NotSupportedException();
    }

    private sealed class InlineProgress(Action<StemSeparationProgress> report) : IProgress<StemSeparationProgress>
    {
        public void Report(StemSeparationProgress value) => report(value);
    }
}
