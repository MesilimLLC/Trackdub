using System.Diagnostics;
using System.Globalization;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Worker;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.Tests.Worker;

/// <summary>Drives separation calls of <see cref="InferenceWorkerClient"/> against a scripted worker process.</summary>
[Collection(nameof(InferenceTuningStateCollection))]
public sealed class InferenceWorkerClientSeparationTests : IDisposable
{
    // Speaks the framed protocol; "mode" selects how it answers separation.run.
    private static readonly string FakeWorkerScript = $$$"""
        #!/usr/bin/env python3
        import json, os, struct, sys, time
        d = os.path.dirname(os.path.abspath(__file__))
        def text(name):
            with open(os.path.join(d, name)) as f:
                return f.read().strip()
        inp, out = sys.stdin.buffer, sys.stdout.buffer
        def send(id, kind, **rest):
            body = json.dumps({"id": id, "kind": kind, **rest}).encode()
            out.write(struct.pack("<i", len(body)) + body)
            out.flush()
        def step(n):
            return {"completedChunks": n, "totalChunks": 2, "chunkStartSeconds": 0, "chunkEndSeconds": 1}
        running = None
        def garble():
            with open(os.path.join(d, "pid"), "w") as f:
                f.write(str(os.getpid()))
            out.write(b"\xff\xff\xff\xff")
            out.flush()
            time.sleep(60)
        while True:
            header = inp.read(4)
            if len(header) < 4:
                break
            (length,) = struct.unpack("<i", header)
            message = json.loads(inp.read(length))
            id, kind, mode = message["id"], message["kind"], text("mode")
            if kind == "shutdown":
                break
            if kind == "hello":
                send(id, "result", payload={"protocolVersion": {{{InferenceWorkerProtocol.Version}}}, "buildStamp": text("stamp"),
                    "onnxRuntimeVersion": "fake", "cudaAvailable": True, "cudaDetail": ""})
            elif kind == "separation.run":
                running = id
                send(id, "progress", payload=step(0))
                if mode == "garbles":
                    garble()
                if mode == "crash":
                    sys.stderr.write("out of GPU memory\n")
                    sys.stderr.flush()
                    os._exit(3)
                if mode == "ok":
                    send(id, "progress", payload=step(1))
                    send(id, "progress", payload=step(2))
                    send(id, "result", payload={
                        "result": {"durationSeconds": 2.5, "sampleRate": 48000, "channelCount": 1,
                            "metadata": {"engine_family": "sam-audio",
                                "source": message["payload"]["request"]["sourceAudioPath"]},
                            "stemChannelCounts": {"ambiance": 2}},
                        "executionSummary": None})
            elif kind == "cancel" and mode == "stops-late":
                time.sleep(1)
                with open(os.path.join(d, "stopped"), "w") as f:
                    f.write("x")
                send(running, "error", error="canceled", errorType="OperationCanceledException")
            elif kind == "cancel" and mode == "garbles-on-cancel":
                garble()
        """;

    private readonly string directory = Directory.CreateDirectory(
        Path.Join(Path.GetTempPath(), "Trackdub.WorkerSeparation.Tests", Guid.NewGuid().ToString("N"))).FullName;

    public void Dispose()
    {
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
    public void WithFullPaths_resolves_video_paths_from_the_caller_working_directory()
    {
        string relative = Path.Join("masks", "frame-1.f32");
        string absolute = Path.Join(directory, "frame-2.f32");
        var prompt = new StemSeparationPrompt("footsteps", new([new(0.25, relative), new(0.5, absolute)]));
        StemSeparationRequest request = Request() with { Prompt = prompt };

        StemSeparationPrompt? normalized = InferenceWorkerClient.WithFullPaths(request).Prompt;

        Assert.NotNull(normalized);
        Assert.Equal(prompt.Text, normalized.Text);
        Assert.Equal([new StemSeparationVideoFrame(0.25, Path.GetFullPath(relative)), new(0.5, absolute)],
            normalized.Video!.Frames);
        Assert.Equal(relative, prompt.Video!.Frames[0].PixelsPath);
    }

    [Fact]
    public void TemporalPromptSurvivesWorkerProtocolAndPathNormalization()
    {
        var temporal = new StemSeparationTemporalPrompt(new string('a', 64), 48000,
            [new(1920, 9600, StemSeparationAnchorKind.Include)], Guid.NewGuid());
        var request = InferenceWorkerClient.WithFullPaths(Request() with { Prompt = new("speech", Temporal: temporal) });
        var payload = InferenceWorkerProtocol.ToPayload(request);
        var restored = InferenceWorkerProtocol.FromPayload<StemSeparationRequest>(payload);
        Assert.Equal(temporal.SourceAudioSha256, restored.Prompt!.Temporal!.SourceAudioSha256);
        Assert.Equal(temporal.SampleCount48Khz, restored.Prompt.Temporal.SampleCount48Khz);
        Assert.Equal(temporal.VisualMapRevisionId, restored.Prompt.Temporal.VisualMapRevisionId);
        Assert.Equal(temporal.Spans.ToArray(), restored.Prompt.Temporal.Spans.ToArray());
    }

    [Fact]
    public void WithFullPaths_leaves_requests_without_video_unchanged()
    {
        var prompt = new StemSeparationPrompt("footsteps");

        Assert.Null(InferenceWorkerClient.WithFullPaths(Request()).Prompt);
        Assert.Same(prompt, InferenceWorkerClient.WithFullPaths(Request() with { Prompt = prompt }).Prompt);
    }

    [Fact]
    public async Task Progress_arrives_in_order_before_the_result()
    {
        await using InferenceWorkerClient client = CreateClient("ok");
        List<int> completed = [];

        WorkerSeparationResult response = await client.SeparateAsync(
            Request() with { SourceAudioPath = "relative.wav" }, Plan(), new InlineProgress(p => completed.Add(p.CompletedChunks)),
            TestContext.Current.CancellationToken);

        Assert.Equal([0, 1, 2], completed);
        Assert.Equal(2.5, response.Result.DurationSeconds);
        Assert.Equal("sam-audio", response.Result.Metadata!["engine_family"]);
        Assert.Equal(Path.GetFullPath("relative.wav"), response.Result.Metadata["source"]);
        Assert.Equal((1, 2), (response.Result.ChannelCountOf("vocals"), response.Result.ChannelCountOf("ambiance")));
    }

    [Fact]
    public async Task A_failing_progress_handler_does_not_end_the_call()
    {
        await using InferenceWorkerClient client = CreateClient("ok");

        WorkerSeparationResult response = await client.SeparateAsync(
            Request(), Plan(), new InlineProgress(static _ => throw new InvalidOperationException("handler")),
            TestContext.Current.CancellationToken);

        Assert.Equal(48000, response.Result.SampleRate);
    }

    [Fact]
    public async Task Cancelling_returns_only_after_the_worker_stopped()
    {
        await using InferenceWorkerClient client = CreateClient("stops-late");
        using CancellationTokenSource cancellation = new();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            client.SeparateAsync(Request(), Plan(), new InlineProgress(_ => cancellation.Cancel()), cancellation.Token));

        Assert.True(File.Exists(Path.Join(directory, "stopped")));
        Assert.NotNull(await client.TryGetHelloAsync(TestContext.Current.CancellationToken));
        Assert.Equal(1, client.ProcessesStarted);
    }

    [Fact]
    public async Task A_worker_that_ignores_the_cancellation_is_killed_and_replaced()
    {
        await using InferenceWorkerClient client = CreateClient("ignores-cancel", TimeSpan.FromMilliseconds(300));
        using CancellationTokenSource cancellation = new();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            client.SeparateAsync(Request(), Plan(), new InlineProgress(_ => cancellation.Cancel()), cancellation.Token));

        SetMode("ok");
        await client.SeparateAsync(Request(), Plan(), null, TestContext.Current.CancellationToken);
        Assert.Equal(2, client.ProcessesStarted);
    }

    [Fact]
    public async Task A_crash_fails_the_call_with_the_workers_last_output()
    {
        await using InferenceWorkerClient client = CreateClient("crash");

        await Assert.ThrowsAsync<InferenceWorkerException>(() =>
            client.SeparateAsync(Request(), Plan(), null, TestContext.Current.CancellationToken));
    }

    [Theory]
    [InlineData("garbles")]
    [InlineData("garbles-on-cancel")]
    public async Task A_worker_whose_replies_break_is_stopped_before_the_call_ends(string mode)
    {
        await using InferenceWorkerClient client = CreateClient(mode);
        using CancellationTokenSource cancellation = new();
        InlineProgress progress = new(_ =>
        {
            if (mode == "garbles-on-cancel")
            {
                cancellation.Cancel();
            }
        });

        Exception? error = await Record.ExceptionAsync(() => client.SeparateAsync(Request(), Plan(), progress, cancellation.Token));

        Assert.True(mode == "garbles" ? error is InferenceWorkerException : error is OperationCanceledException, error?.ToString());
        Assert.False(IsRunning(int.Parse(File.ReadAllText(Path.Join(directory, "pid")), CultureInfo.InvariantCulture)));
    }

    private static bool IsRunning(int processId)
    {
        try
        {
            using Process found = Process.GetProcessById(processId);
            return !found.HasExited;
        }
        catch (ArgumentException)
        {
            return false;
        }
    }

    private InferenceWorkerClient CreateClient(string mode, TimeSpan? cancelGrace = null)
    {
        string python = OperatingSystem.IsWindows() ? "python" : "python3";
        Assert.SkipUnless(CanRun(python), $"The scripted worker needs {python} on PATH.");
        string script = Path.Join(directory, "fake-worker.py");
        File.WriteAllText(script, FakeWorkerScript.Replace("\r\n", "\n", StringComparison.Ordinal));
        if (OperatingSystem.IsWindows())
        {
            script = Path.Join(directory, "fake-worker.cmd");
            File.WriteAllText(script, "@python \"%~dp0fake-worker.py\"\r\n");
        }
        else
        {
            File.SetUnixFileMode(script, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
        }

        File.WriteAllText(Path.Join(directory, "stamp"), InferenceWorkerProtocol.BuildStamp);
        SetMode(mode);
        return new InferenceWorkerClient(script) { SeparationCancelGrace = cancelGrace ?? TimeSpan.FromSeconds(30) };
    }

    private void SetMode(string mode) => File.WriteAllText(Path.Join(directory, "mode"), mode);

    private StemSeparationRequest Request() =>
        new(Path.Join(directory, "source.wav"), Path.Join(directory, "vocals.wav"), Path.Join(directory, "ambiance.wav"));

    private static StageRuntimePlan Plan() => new()
    {
        Stage = RuntimeStage.Separation,
        Status = StageRuntimePlanStatus.Ready,
        EngineFamily = "sam-audio",
        ExecutionProvider = ExecutionProviderKind.Cuda,
    };

    private static bool CanRun(string python)
    {
        try
        {
            using Process? probe = Process.Start(new ProcessStartInfo(python, "--version")
            {
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true,
            });
            return probe is not null && probe.WaitForExit(TimeSpan.FromSeconds(10)) && probe.ExitCode == 0;
        }
        catch (System.ComponentModel.Win32Exception)
        {
            return false;
        }
    }

    private sealed class InlineProgress(Action<StemSeparationProgress> report) : IProgress<StemSeparationProgress>
    {
        public void Report(StemSeparationProgress value) => report(value);
    }
}
