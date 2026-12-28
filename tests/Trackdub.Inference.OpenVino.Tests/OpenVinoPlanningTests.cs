using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.OpenVino.Tests;

public sealed class OpenVinoPlanningTests : IDisposable
{
    private const string ModelRevision = "0606293f0511136ada21755a265492f623a934b8";
    private const string RuntimeVersion = "2026.5.1-23908-ab249a03430-releases/2026/5.1";
    private static readonly StageRuntimePlanningRequest NativeRequest = new(RuntimeStage.Asr, OpenVinoRuntimePlanContributor.WhisperAlias);
    private readonly DirectoryInfo scratch = Directory.CreateTempSubdirectory("trackdub-openvino-test-");
    private CancellationToken CancellationToken => TestContext.Current.CancellationToken;

    [Fact]
    public async Task MissingWorkerBlocksWithoutOnnxFallback()
    {
        var fallback = new OnnxPlanner();
        var worker = new OpenVinoWorker(Path.Join(scratch.FullName, "missing-worker"));
        var planner = new CompositeRuntimePlanner(fallback, [CreatePlanner(worker)]);

        StageRuntimePlan plan = await planner.PlanAsync(NativeRequest, CancellationToken);

        Assert.Equal(OpenVinoRuntimePlanContributor.Id, plan.BackendId);
        Assert.Equal(StageRuntimePlanStatus.Blocked, plan.Status);
        Assert.Equal(RuntimePlanFallbackCode.ProviderUnavailable, plan.Fallback?.Code);
        Assert.Equal(0, fallback.Calls);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("AUTO")]
    [InlineData("GPU.0")]
    [InlineData("NPU")]
    [InlineData("HETERO:GPU,CPU")]
    public async Task UnsupportedDeviceNeverProbesAnAlternateDevice(string? device)
    {
        var worker = new StubWorker();
        OpenVinoRuntimePlanContributor planner = CreatePlanner(worker, device);

        StageRuntimePlan? plan = await planner.TryPlanAsync(NativeRequest, CancellationToken);

        Assert.Equal(RuntimePlanFallbackCode.NoDeviceAvailable, plan?.Fallback?.Code);
        Assert.Equal(0, worker.ProbeCalls);
    }

    [Fact]
    public async Task WorkerMustEnumerateTheRequestedCpu()
    {
        var worker = new StubWorker { Devices = [new OpenVinoDevice("GPU.0", "Intel test GPU")] };

        StageRuntimePlan? plan = await CreatePlanner(worker).TryPlanAsync(NativeRequest, CancellationToken);

        Assert.Equal(RuntimePlanFallbackCode.ProviderUnavailable, plan?.Fallback?.Code);
        Assert.Equal(1, worker.ProbeCalls);
    }

    [Fact]
    public async Task TamperedArtifactBlocksThePinnedModel()
    {
        string directory = Path.Join(scratch.FullName, "openvino-native", "v1", "whisper-base-int8", ModelRevision);
        Directory.CreateDirectory(directory);
        // First pinned file, with the correct length but the wrong digest.
        var content = new byte[34604];
        await File.WriteAllBytesAsync(Path.Join(directory, "added_tokens.json"), content, CancellationToken);

        StageRuntimePlan? plan = await CreatePlanner(new StubWorker()).TryPlanAsync(NativeRequest, CancellationToken);

        Assert.Equal(RuntimePlanFallbackCode.ModelIntegrityMismatch, plan?.Fallback?.Code);
        Assert.Contains("added_tokens.json", plan?.Fallback?.Detail);
    }

    [Fact]
    public async Task MemoryHeadroomIsRequired()
    {
        var planner = new OpenVinoRuntimePlanContributor(new StubWorker(), scratch.FullName, "CPU", () => 1);

        StageRuntimePlan? plan = await planner.TryPlanAsync(NativeRequest, CancellationToken);

        Assert.Equal(StageRuntimePlanStatus.Blocked, plan?.Status);
        Assert.Contains("memory", plan?.Fallback?.Detail);
    }

    [Fact]
    public async Task UnsupportedCandidateIsClaimedAndBlocked()
    {
        var worker = new StubWorker();
        var planner = new CompositeRuntimePlanner(new OnnxPlanner(), [CreatePlanner(worker)]);

        StageRuntimePlan plan = await planner.PlanAsync(
            new StageRuntimePlanningRequest(RuntimeStage.Asr, "OpenVINO/Qwen3-ASR-0.6B-int8-ov"), CancellationToken);

        Assert.Equal(OpenVinoRuntimePlanContributor.Id, plan.BackendId);
        Assert.Equal(RuntimePlanFallbackCode.NoCompatibleVariant, plan.Fallback?.Code);
        Assert.Equal(0, worker.ProbeCalls);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("whisper-base")]
    public async Task NonNativeSelectionPreservesOnnxOpenVinoEp(string? alias)
    {
        var worker = new StubWorker();
        var fallback = new OnnxPlanner();
        var planner = new CompositeRuntimePlanner(fallback, [CreatePlanner(worker)]);

        StageRuntimePlan plan = await planner.PlanAsync(new StageRuntimePlanningRequest(
            RuntimeStage.Asr, alias, PreferredExecutionProvider: ExecutionProviderKind.OpenVino), CancellationToken);

        Assert.Equal(RuntimeBackendIds.Onnx, plan.BackendId);
        Assert.Equal(ExecutionProviderKind.OpenVino, plan.ExecutionProvider);
        Assert.Equal(1, fallback.Calls);
        Assert.Equal(0, worker.ProbeCalls);
    }

    [Fact]
    public async Task CancellationPropagatesWithoutRetryingTheWorker()
    {
        using var cancellation = CancellationTokenSource.CreateLinkedTokenSource(CancellationToken);
        var worker = new StubWorker { OnProbe = cancellation.Cancel };
        var fallback = new OnnxPlanner();
        var planner = new CompositeRuntimePlanner(fallback, [CreatePlanner(worker)]);

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => planner.PlanAsync(NativeRequest, cancellation.Token));

        Assert.Equal(1, worker.ProbeCalls);
        Assert.Equal(0, fallback.Calls);
    }

    [Fact]
    public async Task RunningWorkerIsTerminatedOnCancellation()
    {
        if (OperatingSystem.IsWindows())
        {
            // This test launches a POSIX fixture. The planner cancellation test runs on every OS.
            return;
        }

        string path = Path.Join(scratch.FullName, "worker");
        string marker = path + ".pid";
        await File.WriteAllTextAsync(path, "#!/bin/sh\nprintf '%s' \"$$\" > \"$0.pid\"\nexec sleep 60\n", CancellationToken);
        File.SetUnixFileMode(path, UnixFileMode.UserRead | UnixFileMode.UserExecute);

        using var cancellation = CancellationTokenSource.CreateLinkedTokenSource(CancellationToken);
        cancellation.CancelAfter(TimeSpan.FromSeconds(10));
        var worker = new OpenVinoWorker(path);
        Task<OpenVinoProbe> probe = worker.ProbeAsync(cancellation.Token);
        string pid;
        do
        {
            await Task.Delay(10, cancellation.Token);
            pid = File.Exists(marker) ? await File.ReadAllTextAsync(marker, cancellation.Token) : string.Empty;
        }
        while (string.IsNullOrEmpty(pid));

        using var process = System.Diagnostics.Process.GetProcessById(int.Parse(pid, System.Globalization.CultureInfo.InvariantCulture));
        cancellation.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => probe);
        Assert.True(process.HasExited);
    }

    public void Dispose() => scratch.Delete(recursive: true);

    private OpenVinoRuntimePlanContributor CreatePlanner(IOpenVinoWorker worker, string? device = "CPU") =>
        new(worker, scratch.FullName, device, () => 4L * 1024 * 1024 * 1024);

    private sealed class OnnxPlanner : IRuntimePlanner
    {
        public int Calls { get; private set; }

        public Task<StageRuntimePlan> PlanAsync(StageRuntimePlanningRequest request, CancellationToken cancellationToken = default)
        {
            Calls++;
            return Task.FromResult(new StageRuntimePlan
            {
                Stage = request.Stage,
                Status = StageRuntimePlanStatus.Ready,
                ExecutionProvider = request.PreferredExecutionProvider,
            });
        }

        public void InvalidatePlanCache() { }
    }

    private sealed class StubWorker : IOpenVinoWorker
    {
        public OpenVinoDevice[] Devices { get; init; } = [new("CPU", "Test CPU")];
        public Action? OnProbe { get; init; }
        public int ProbeCalls { get; private set; }

        public Task<OpenVinoProbe> ProbeAsync(CancellationToken cancellationToken)
        {
            ProbeCalls++;
            OnProbe?.Invoke();
            cancellationToken.ThrowIfCancellationRequested();
            return Task.FromResult(new OpenVinoProbe(RuntimeVersion, Devices));
        }

        public Task<OpenVinoTranscript> TranscribeWhisperAsync(
            string modelDirectory, string wavePath, string device, string language, CancellationToken cancellationToken) =>
            throw new NotSupportedException();
    }
}
