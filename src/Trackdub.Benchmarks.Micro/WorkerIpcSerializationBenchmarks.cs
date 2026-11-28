using BenchmarkDotNet.Attributes;
using Trackdub.Inference.Onnx.Worker;

namespace Trackdub.Benchmarks.Micro;

/// <summary>
/// Isolates the serialization, framing, and base64 costs in the production inference-worker
/// protocol without hiding them inside process startup or inference latency.
/// </summary>
[BenchmarkCategory("WorkerIpc")]
[MemoryDiagnoser]
public class WorkerIpcSerializationBenchmarks
{
    private byte[] wavBytes = null!;
    private string wavBase64 = null!;
    private WorkerMessage responseMessage = null!;
    private byte[] responseFrame = null!;
    private MemoryStream responseFrameStream = null!;

    [GlobalSetup]
    public void Setup()
    {
        wavBytes = WorkerIpcFixtures.CreateWavBytes();
        wavBase64 = Convert.ToBase64String(wavBytes);
        WorkerTtsResult result = WorkerIpcFixtures.CreateWorkerTtsResult(wavBytes);
        responseMessage = new WorkerMessage(
            1,
            InferenceWorkerProtocol.Result,
            InferenceWorkerProtocol.ToPayload(result));

        using var frameStream = new MemoryStream();
        InferenceWorkerProtocol.WriteAsync(frameStream, responseMessage, CancellationToken.None)
            .GetAwaiter()
            .GetResult();
        responseFrame = frameStream.ToArray();
        responseFrameStream = new MemoryStream(responseFrame, writable: false);
    }

    [Benchmark]
    public string EncodeTtsWavBase64() => Convert.ToBase64String(wavBytes);

    [Benchmark]
    public byte[] DecodeTtsWavBase64() => Convert.FromBase64String(wavBase64);

    [Benchmark]
    public async Task<int> WriteTtsResultFrame()
    {
        await InferenceWorkerProtocol.WriteAsync(Stream.Null, responseMessage, CancellationToken.None)
            .ConfigureAwait(false);
        return responseFrame.Length;
    }

    [Benchmark]
    public async Task<int> ReadTtsResultFrame()
    {
        responseFrameStream.Position = 0;
        WorkerMessage message = await InferenceWorkerProtocol.ReadAsync(responseFrameStream, CancellationToken.None)
            .ConfigureAwait(false)
            ?? throw new EndOfStreamException("The prepared worker response frame is incomplete.");
        WorkerTtsResult result = InferenceWorkerProtocol.FromPayload<WorkerTtsResult>(message.Payload);
        return result.WavBase64.Length;
    }
}
