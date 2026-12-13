using Trackdub.Contracts;
using Trackdub.Contracts.Diagnostics;
using Trackdub.Inference.Onnx.Worker;

namespace Trackdub.Inference.Onnx.Tests.Worker;

/// <summary>
/// Drives <see cref="InferenceWorkerClient"/> tuning refreshes against a scripted stand-in worker
/// that speaks the framed hello protocol. The script needs a POSIX shebang and python3, so these
/// tests skip on Windows and on hosts without python3.
/// </summary>
[Collection(nameof(InferenceTuningStateCollection))]
public sealed class InferenceWorkerClientRefreshTests : IDisposable
{
    private const string FakeWorkerScript = """
        #!/usr/bin/env python3
        import json, os, struct, sys
        d = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(d, "starts"), "a") as f:
            f.write("x")
        with open(os.path.join(d, "starts")) as f:
            n = len(f.read())
        with open(os.path.join(d, "mode")) as f:
            mode = f.read().strip()
        if mode == "exit":
            sys.exit(1)
        if mode == "close-stdout":
            os.close(1)
            import time
            time.sleep(30)
            sys.exit(0)
        with open(os.path.join(d, "stamp")) as f:
            stamp = f.read() if mode == "ok" else "other-build"
        inp, out = sys.stdin.buffer, sys.stdout.buffer
        while True:
            header = inp.read(4)
            if len(header) < 4:
                break
            (length,) = struct.unpack("<i", header)
            message = json.loads(inp.read(length))
            if message["kind"] == "shutdown":
                break
            if message["kind"] != "hello":
                continue
            reply = {"id": message["id"], "kind": "result", "payload": {
                "protocolVersion": 3, "buildStamp": stamp, "onnxRuntimeVersion": "start-%d" % n,
                "cudaAvailable": False, "cudaDetail": ""}}
            body = json.dumps(reply).encode()
            out.write(struct.pack("<i", len(body)) + body)
            out.flush()
        """;

    private readonly string directory;

    public InferenceWorkerClientRefreshTests()
    {
        InferenceTuning.Reset();
        directory = Path.Join(Path.GetTempPath(), "Trackdub.WorkerRefresh.Tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
    }

    public void Dispose()
    {
        InferenceTuning.Reset();
        try
        {
            Directory.Delete(directory, recursive: true);
        }
        catch (IOException)
        {
            // A worker that is still exiting may hold the directory briefly; temp cleanup is best effort.
        }
    }

    [Fact]
    public async Task Failed_refresh_keeps_serving_from_the_healthy_worker_and_retains_no_handle()
    {
        await using InferenceWorkerClient client = CreateClient(TimeSpan.FromMinutes(10));
        WorkerHelloResult first = await StartHealthyAsync(client);

        SetMode("exit");
        InferenceTuning.Apply(StudioSettings.Default with { EnableCpuMemoryArena = false });

        WorkerHelloResult? afterFailure = await client.TryGetHelloAsync(TestContext.Current.CancellationToken);

        Assert.NotNull(afterFailure);
        Assert.Equal(first.OnnxRuntimeVersion, afterFailure.OnnxRuntimeVersion);
        Assert.Equal(2, client.ProcessesStarted);
        Assert.Equal(0, client.RetiredCount);
    }

    [Fact]
    public async Task Retry_delay_prevents_a_candidate_per_idle_request()
    {
        await using InferenceWorkerClient client = CreateClient(TimeSpan.FromMinutes(10));
        await StartHealthyAsync(client);

        SetMode("exit");
        InferenceTuning.Apply(StudioSettings.Default with { EnableCpuMemoryArena = false });
        for (int i = 0; i < 4; i++)
        {
            Assert.NotNull(await client.TryGetHelloAsync(TestContext.Current.CancellationToken));
        }

        Assert.Equal(2, client.ProcessesStarted);
        Assert.Equal(0, client.RetiredCount);

        // A different tuning snapshot is not covered by the failed one's delay.
        SetMode("ok");
        InferenceTuning.Apply(StudioSettings.Default with { EnableCpuMemoryArena = false, UseEcoQos = true });
        WorkerHelloResult? refreshed = await client.TryGetHelloAsync(TestContext.Current.CancellationToken);

        Assert.NotNull(refreshed);
        Assert.Equal("start-3", refreshed.OnnxRuntimeVersion);
        Assert.Equal(3, client.ProcessesStarted);

        // The replaced worker had no calls in flight, so its handle is released right away.
        Assert.Equal(0, client.RetiredCount);
    }

    [Fact]
    public async Task Build_mismatch_on_refresh_rejects_the_candidate_without_marking_the_client_unusable()
    {
        await using InferenceWorkerClient client = CreateClient(TimeSpan.Zero);
        WorkerHelloResult first = await StartHealthyAsync(client);

        SetMode("mismatch");
        InferenceTuning.Apply(StudioSettings.Default with { EnableCpuMemoryArena = false });
        WorkerHelloResult? afterMismatch = await client.TryGetHelloAsync(TestContext.Current.CancellationToken);

        Assert.NotNull(afterMismatch);
        Assert.Equal(first.OnnxRuntimeVersion, afterMismatch.OnnxRuntimeVersion);
        Assert.Null(client.UnusableReason);

        // With the right executable back, the next idle call refreshes the worker.
        SetMode("ok");
        WorkerHelloResult? refreshed = await client.TryGetHelloAsync(TestContext.Current.CancellationToken);

        Assert.NotNull(refreshed);
        Assert.Equal("start-3", refreshed.OnnxRuntimeVersion);
        Assert.Equal(0, client.RetiredCount);
    }

    [Fact]
    public async Task Worker_that_closes_stdout_immediately_fails_the_handshake_without_waiting_for_the_timeout()
    {
        await using InferenceWorkerClient client = CreateClient(TimeSpan.Zero);
        SetMode("close-stdout");
        var stopwatch = System.Diagnostics.Stopwatch.StartNew();

        Assert.Null(await client.TryGetHelloAsync(TestContext.Current.CancellationToken));

        // The handshake timeout is 60 seconds; EOF must fail the registered hello call at once.
        Assert.True(stopwatch.Elapsed < TimeSpan.FromSeconds(30), $"Handshake took {stopwatch.Elapsed}.");
    }

    [Fact]
    public async Task Build_mismatch_on_first_start_still_marks_the_client_unusable()
    {
        await using InferenceWorkerClient client = CreateClient(TimeSpan.Zero);
        SetMode("mismatch");

        Assert.Null(await client.TryGetHelloAsync(TestContext.Current.CancellationToken));
        Assert.NotNull(client.UnusableReason);
    }

    private InferenceWorkerClient CreateClient(TimeSpan retryDelay)
    {
        Assert.SkipWhen(OperatingSystem.IsWindows(), "The scripted worker needs a POSIX shebang.");
        Assert.SkipUnless(HasPython3(), "The scripted worker needs python3 on PATH.");
        string script = Path.Join(directory, "fake-worker.py");
        File.WriteAllText(script, FakeWorkerScript.Replace("\r\n", "\n", StringComparison.Ordinal));
        if (!OperatingSystem.IsWindows())
        {
            File.SetUnixFileMode(script, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
        }

        File.WriteAllText(Path.Join(directory, "stamp"), InferenceWorkerProtocol.BuildStamp);
        return new InferenceWorkerClient(script) { RefreshRetryDelay = retryDelay };
    }

    private async Task<WorkerHelloResult> StartHealthyAsync(InferenceWorkerClient client)
    {
        SetMode("ok");
        InferenceTuning.Apply(StudioSettings.Default with { EnableCpuMemoryArena = true });
        WorkerHelloResult? hello = await client.TryGetHelloAsync(TestContext.Current.CancellationToken);
        Assert.NotNull(hello);
        Assert.Equal("start-1", hello.OnnxRuntimeVersion);
        return hello;
    }

    private void SetMode(string mode) => File.WriteAllText(Path.Join(directory, "mode"), mode);

    private static bool HasPython3() =>
        (Environment.GetEnvironmentVariable("PATH") ?? string.Empty)
            .Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries)
            .Any(entry => File.Exists(Path.Join(entry, "python3")));
}
