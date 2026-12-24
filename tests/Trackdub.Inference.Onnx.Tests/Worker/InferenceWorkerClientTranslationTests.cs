using System.Diagnostics;
using System.Text.Json;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Worker;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.Tests.Worker;

[Collection(nameof(InferenceTuningStateCollection))]
public sealed class InferenceWorkerClientTranslationTests
{
    private const string FakeWorkerScript = """
        #!/usr/bin/env python3
        import json, os, struct, sys
        d = os.path.dirname(os.path.abspath(__file__))
        def text(name):
            with open(os.path.join(d, name)) as f:
                return f.read().strip()
        inp, out = sys.stdin.buffer, sys.stdout.buffer
        def send(id, kind, **rest):
            body = json.dumps({"id": id, "kind": kind, **rest}).encode()
            out.write(struct.pack("<i", len(body)) + body)
            out.flush()
        while True:
            header = inp.read(4)
            if len(header) < 4:
                break
            (length,) = struct.unpack("<i", header)
            message = json.loads(inp.read(length))
            id, kind = message["id"], message["kind"]
            if kind == "shutdown":
                break
            if kind == "hello":
                send(id, "result", payload={
                    "protocolVersion": int(text("protocol-version")),
                    "buildStamp": text("stamp"),
                    "onnxRuntimeVersion": "fake",
                    "cudaAvailable": True,
                    "cudaDetail": ""})
            elif kind == "translation.run":
                request = message["payload"]["request"]
                translated = [
                    {"index": segment["index"], "startSeconds": segment["startSeconds"],
                     "endSeconds": segment["endSeconds"], "text": "translated"}
                    for segment in request["segments"]]
                with open(os.path.join(d, "translation-metadata.json")) as f:
                    metadata = json.load(f)
                send(id, "result", payload={
                    "segments": translated,
                    "executionSummary": None,
                    "translationMetadata": metadata})
        """;

    [Fact]
    public async Task TranslateAsync_preserves_worker_metadata_across_chunks()
    {
        string python = OperatingSystem.IsWindows() ? "python" : "python3";
        Assert.SkipUnless(CanRun(python), $"The scripted worker needs {python} on PATH.");

        string directory = Directory.CreateDirectory(
            Path.Join(Path.GetTempPath(), "Trackdub.WorkerTranslation.Tests", Guid.NewGuid().ToString("N"))).FullName;
        try
        {
            string script = Path.Join(directory, "fake-worker.py");
            File.WriteAllText(script, FakeWorkerScript);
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
            File.WriteAllText(Path.Join(directory, "protocol-version"), InferenceWorkerProtocol.Version.ToString());
            var expected = new TranslationExecutionMetadata(
                "opus-mt", "fixture-model", "fixture-alias", "cuda", TranslationRoutingKind.Direct);
            File.WriteAllText(
                Path.Join(directory, "translation-metadata.json"),
                JsonSerializer.Serialize(expected, InferenceWorkerProtocol.JsonOptions));

            await using var client = new InferenceWorkerClient(script);
            var request = new TranslationRequest("en", "es",
            [
                new TranslationInputSegment(0, 0, 1, new string('a', 9000)),
                new TranslationInputSegment(1, 1, 2, new string('b', 9000)),
            ]);
            StageRuntimePlan plan = new()
            {
                Stage = RuntimeStage.Translation,
                Status = StageRuntimePlanStatus.Ready,
                EngineFamily = "opus-mt",
                ExecutionProvider = ExecutionProviderKind.Cuda,
            };

            WorkerTranslationResult result = await client.TranslateAsync(
                request, plan, TestContext.Current.CancellationToken);

            Assert.Equal(2, result.Segments.Count);
            Assert.Equal(expected, result.TranslationMetadata);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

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
}
