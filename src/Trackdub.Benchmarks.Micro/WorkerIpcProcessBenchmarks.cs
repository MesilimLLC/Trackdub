using BenchmarkDotNet.Attributes;
using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Onnx.Worker;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Benchmarks.Micro;

/// <summary>
/// Exercises the production inference-worker client against a deterministic echo worker. The
/// worker performs no inference; it answers the real framed JSON protocol with a representative
/// TTS-sized binary attachment so process IPC, client correlation, metadata serialization, and
/// binary transfer costs remain.
/// </summary>
[BenchmarkCategory("WorkerIpc")]
[MemoryDiagnoser]
public class WorkerIpcProcessBenchmarks
{
    private InferenceWorkerClient client = null!;
    private TtsSynthesisRequest request = null!;
    private StageRuntimePlan plan = null!;
    private string? previousEchoValue;

    [GlobalSetup]
    public void Setup()
    {
        previousEchoValue = Environment.GetEnvironmentVariable(WorkerIpcEchoHost.EnvironmentVariable);
        client = new InferenceWorkerClient(WorkerIpcFixtures.GetWorkerExecutablePath());
        Environment.SetEnvironmentVariable(WorkerIpcEchoHost.EnvironmentVariable, "1");
        try
        {
            WorkerHelloResult hello = client.TryGetHelloAsync(CancellationToken.None)
                .GetAwaiter()
                .GetResult()
                ?? throw new InvalidOperationException("The benchmark echo worker did not complete the production handshake.");
            if (!string.Equals(hello.BuildStamp, InferenceWorkerProtocol.BuildStamp, StringComparison.Ordinal))
            {
                throw new InvalidOperationException("The benchmark echo worker returned a mismatched build stamp.");
            }

            request = WorkerIpcFixtures.CreateTtsRequest();
            plan = WorkerIpcFixtures.CreatePlan();
        }
        catch
        {
            try
            {
                client.DisposeAsync().AsTask().GetAwaiter().GetResult();
            }
            finally
            {
                RestoreEchoEnvironment();
            }

            throw;
        }
    }

    [Benchmark]
    public async Task<int> TtsRoundTrip()
    {
        TtsSynthesisResult result = await client.SynthesizeTtsAsync(request, plan, CancellationToken.None)
            .ConfigureAwait(false);
        return result.WavBytes.Length;
    }

    [GlobalCleanup]
    public void Cleanup()
    {
        try
        {
            client?.DisposeAsync().AsTask().GetAwaiter().GetResult();
        }
        finally
        {
            RestoreEchoEnvironment();
        }
    }

    private void RestoreEchoEnvironment() =>
        Environment.SetEnvironmentVariable(WorkerIpcEchoHost.EnvironmentVariable, previousEchoValue);
}
