using System.Buffers.Binary;
using BenchmarkDotNet.Attributes;
using Trackdub.Inference.Onnx.Worker;

namespace Trackdub.Benchmarks.Micro;

/// <summary>
/// Isolates serialization and framing costs in the production inference-worker protocol without
/// hiding them inside process startup or inference latency. Base64 cases are legacy reference
/// measurements for the removed protocol v2 representation.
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
    private byte[] binaryHeader = null!;
    private byte[] binaryFrame = null!;
    private MemoryStream binaryFrameStream = null!;

    [GlobalSetup]
    public void Setup()
    {
        wavBytes = WorkerIpcFixtures.CreateWavBytes();
        wavBase64 = Convert.ToBase64String(wavBytes);
        WorkerTtsResult result = WorkerIpcFixtures.CreateWorkerTtsResult(wavBytes);
        responseMessage = new WorkerMessage(
            1,
            InferenceWorkerProtocol.Result,
            InferenceWorkerProtocol.ToPayload(result))
        {
            BinaryPayload = wavBytes,
        };

        using var frameStream = new MemoryStream();
        InferenceWorkerProtocol.WriteAsync(frameStream, responseMessage, CancellationToken.None)
            .GetAwaiter()
            .GetResult();
        responseFrame = frameStream.ToArray();
        responseFrameStream = new MemoryStream(responseFrame, writable: false);
        binaryHeader = new byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(binaryHeader, wavBytes.Length);
        binaryFrame = new byte[4 + wavBytes.Length];
        binaryHeader.CopyTo(binaryFrame, 0);
        wavBytes.CopyTo(binaryFrame, 4);
        binaryFrameStream = new MemoryStream(binaryFrame, writable: false);
    }

    [Benchmark]
    public string EncodeTtsWavBase64() => Convert.ToBase64String(wavBytes);

    [Benchmark]
    public byte[] DecodeTtsWavBase64() => Convert.FromBase64String(wavBase64);

    [Benchmark]
    public async Task<int> WriteTtsBinaryFrame()
    {
        await Stream.Null.WriteAsync(binaryHeader, CancellationToken.None).ConfigureAwait(false);
        await Stream.Null.WriteAsync(wavBytes, CancellationToken.None).ConfigureAwait(false);
        return wavBytes.Length;
    }

    [Benchmark]
    public async Task<int> ReadTtsBinaryFrame()
    {
        binaryFrameStream.Position = 0;
        byte[] header = new byte[4];
        await binaryFrameStream.ReadExactlyAsync(header, CancellationToken.None).ConfigureAwait(false);
        int length = BinaryPrimitives.ReadInt32LittleEndian(header);
        byte[] wav = new byte[length];
        await binaryFrameStream.ReadExactlyAsync(wav, CancellationToken.None).ConfigureAwait(false);
        return wav.Length;
    }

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
        _ = InferenceWorkerProtocol.FromPayload<WorkerTtsResult>(message.Payload);
        return message.BinaryPayload?.Length ?? 0;
    }
}
