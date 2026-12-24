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
    private static readonly string FakeWorkerScript = $$$"""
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
        if mode == "silent":
            while sys.stdin.buffer.read(4096):
                pass
            sys.exit(0)
        with open(os.path.join(d, "stamp")) as f:
            stamp = f.read() if mode in ("ok", "hello-then-close") else "other-build"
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
                "protocolVersion": {{{InferenceWorkerProtocol.Version}}}, "buildStamp": stamp, "onnxRuntimeVersion": "start-%d" % n,
                "cudaAvailable": False, "cudaDetail": ""}}
            body = json.dumps(reply).encode()
            out.write(struct.pack("<i", len(body)) + body)
            out.flush()
            if mode == "hello-then-close":
                import time
                time.sleep(1)
                os.close(1)
                time.sleep(30)
                sys.exit(0)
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
        await client.WaitForRefreshAsync();

        Assert.NotNull(afterFailure);
        Assert.Equal(first.OnnxRuntimeVersion, afterFailure.OnnxRuntimeVersion);
        Assert.Equal(2, client.ProcessesStarted);
        Assert.Equal(0, client.RetiredCount);

        // The rejected candidate's closure entry must not outlive its release.
        await Task.Delay(500, TestContext.Current.CancellationToken);
        Assert.Equal((1, 0, 0), client.TrackingCounts);
    }

    [Fact]
    public async Task Request_that_triggers_a_refresh_does_not_abort_it_and_the_replaced_worker_is_stopped_when_it_finishes()
    {
        await using InferenceWorkerClient client = CreateClient(TimeSpan.Zero);
        await StartHealthyAsync(client);
        InferenceTuning.Apply(StudioSettings.Default with { EnableCpuMemoryArena = false });

        // The scripted worker never answers this kind, so the request stays pending on the old worker.
        using var cts = new CancellationTokenSource();
        Task<WorkerMessage> request = client.SendRawAsync("never-answered", cts.Token);
        await client.WaitForRefreshAsync();
        for (int i = 0; i < 100 && client.ProcessesStarted < 2; i++)
        {
            await Task.Delay(50, TestContext.Current.CancellationToken);
        }

        Assert.Equal(2, client.ProcessesStarted);
        await client.WaitForRefreshAsync();
        Assert.Equal(1, client.RetiredCount);

        await cts.CancelAsync();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => request);

        Assert.Equal(0, client.RetiredCount);
        Assert.Equal((1, 0, 0), client.TrackingCounts);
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
            await client.WaitForRefreshAsync();
        }

        Assert.Equal(2, client.ProcessesStarted);
        Assert.Equal(0, client.RetiredCount);

        // A different tuning snapshot is not covered by the failed one's delay.
        SetMode("ok");
        InferenceTuning.Apply(StudioSettings.Default with { EnableCpuMemoryArena = false, UseEcoQos = true });
        await client.TryGetHelloAsync(TestContext.Current.CancellationToken);
        await client.WaitForRefreshAsync();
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
        await client.WaitForRefreshAsync();

        Assert.NotNull(afterMismatch);
        Assert.Equal(first.OnnxRuntimeVersion, afterMismatch.OnnxRuntimeVersion);
        Assert.Null(client.UnusableReason);

        // With the right executable back, the next idle call refreshes the worker.
        SetMode("ok");
        await client.TryGetHelloAsync(TestContext.Current.CancellationToken);
        await client.WaitForRefreshAsync();
        WorkerHelloResult? refreshed = await client.TryGetHelloAsync(TestContext.Current.CancellationToken);

        Assert.NotNull(refreshed);
        Assert.Equal("start-3", refreshed.OnnxRuntimeVersion);
        Assert.Equal(0, client.RetiredCount);
    }

    [Fact]
    public async Task Silent_refresh_candidate_does_not_delay_requests_to_the_healthy_worker()
    {
        await using InferenceWorkerClient client = CreateClient(TimeSpan.FromMinutes(10));
        WorkerHelloResult first = await StartHealthyAsync(client);

        SetMode("silent");
        InferenceTuning.Apply(StudioSettings.Default with { EnableCpuMemoryArena = false });
        var stopwatch = System.Diagnostics.Stopwatch.StartNew();
        for (int i = 0; i < 3; i++)
        {
            WorkerHelloResult? hello = await client.TryGetHelloAsync(TestContext.Current.CancellationToken);
            Assert.Equal(first.OnnxRuntimeVersion, hello?.OnnxRuntimeVersion);
        }

        // The candidate never answers hello (60 second handshake timeout); callers must not wait for it.
        Assert.True(stopwatch.Elapsed < TimeSpan.FromSeconds(20), $"Requests took {stopwatch.Elapsed}.");

        // The candidate is started off the request path; it appears shortly after the first call.
        for (int i = 0; i < 100 && client.ProcessesStarted < 2; i++)
        {
            await Task.Delay(50, TestContext.Current.CancellationToken);
        }

        Assert.Equal(2, client.ProcessesStarted);
    }

    [Fact]
    public async Task Worker_whose_response_stream_closes_after_publication_is_restarted_by_the_next_call()
    {
        await using InferenceWorkerClient client = CreateClient(TimeSpan.Zero);
        await StartHealthyAsync(client);

        SetMode("hello-then-close");
        InferenceTuning.Apply(StudioSettings.Default with { EnableCpuMemoryArena = false });
        await client.TryGetHelloAsync(TestContext.Current.CancellationToken);
        await client.WaitForRefreshAsync();

        // The scripted candidate closes stdout one second after its hello.
        await Task.Delay(TimeSpan.FromSeconds(3), TestContext.Current.CancellationToken);
        SetMode("ok");
        WorkerHelloResult? restarted = await client.TryGetHelloAsync(TestContext.Current.CancellationToken);

        Assert.NotNull(restarted);
        Assert.Equal("start-3", restarted.OnnxRuntimeVersion);

        // The closed worker was retired through the same path as a replaced one: stopped and untracked.
        Assert.Equal(0, client.RetiredCount);
        Assert.Equal((1, 0, 0), client.TrackingCounts);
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

    private static bool HasPython3()
    {
        try
        {
            using var probe = System.Diagnostics.Process.Start(new System.Diagnostics.ProcessStartInfo("python3", "--version")
            {
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true,
            });
            if (probe is null)
            {
                return false;
            }

            if (!probe.WaitForExit(TimeSpan.FromSeconds(10)))
            {
                probe.Kill(entireProcessTree: true);
                return false;
            }

            return probe.ExitCode == 0;
        }
        catch (System.ComponentModel.Win32Exception)
        {
            return false;
        }
    }
}
