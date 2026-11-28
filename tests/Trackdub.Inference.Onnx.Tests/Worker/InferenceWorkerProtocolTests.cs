using System.Buffers.Binary;
using System.Text.Json;
using Trackdub.Inference.Onnx.Worker;
using Xunit;

namespace Trackdub.Inference.Onnx.Tests.Worker;

public sealed class InferenceWorkerProtocolTests
{
    [Fact]
    public async Task BinaryAttachment_RoundTripsThroughFraming()
    {
        byte[] audio = Enumerable.Range(0, 1024).Select(static value => (byte)(value % 251)).ToArray();
        var result = new WorkerTtsResult(
            DurationSamples: 24_000,
            SampleRate: 24_000,
            ModelId: "kokoro-model",
            VoiceId: "af_heart",
            Provider: "cuda",
            ExecutionSummary: null);
        var message = new WorkerMessage(
            42,
            InferenceWorkerProtocol.Result,
            InferenceWorkerProtocol.ToPayload(result))
        {
            BinaryPayload = audio,
        };
        using var stream = new MemoryStream();

        await InferenceWorkerProtocol.WriteAsync(stream, message, CancellationToken.None);
        stream.Position = 0;
        WorkerMessage? read = await InferenceWorkerProtocol.ReadAsync(stream, CancellationToken.None);

        Assert.NotNull(read);
        Assert.Equal(message.Id, read!.Id);
        Assert.Equal(audio, read.BinaryPayload);
        Assert.Equal(result, InferenceWorkerProtocol.FromPayload<WorkerTtsResult>(read.Payload));
        Assert.True(stream.Length < audio.Length * 2, "Binary audio must not expand as base64 JSON.");
    }

    [Fact]
    public async Task MessageWithoutBinaryAttachment_RoundTripsWithNullPayload()
    {
        var message = new WorkerMessage(7, InferenceWorkerProtocol.Hello);
        using var stream = new MemoryStream();

        await InferenceWorkerProtocol.WriteAsync(stream, message, CancellationToken.None);
        stream.Position = 0;
        WorkerMessage? read = await InferenceWorkerProtocol.ReadAsync(stream, CancellationToken.None);

        Assert.NotNull(read);
        Assert.Null(read!.BinaryPayload);
        Assert.Equal(InferenceWorkerProtocol.Hello, read.Kind);

        byte[] frame = stream.ToArray();
        Assert.Equal(frame.Length - 4, BinaryPrimitives.ReadInt32LittleEndian(frame));
    }

    [Fact]
    public async Task EmptyBinaryAttachment_RoundTripsAsEmptyRatherThanMissing()
    {
        var message = new WorkerMessage(8, InferenceWorkerProtocol.Result)
        {
            BinaryPayload = [],
        };
        using var stream = new MemoryStream();

        await InferenceWorkerProtocol.WriteAsync(stream, message, CancellationToken.None);
        stream.Position = 0;
        WorkerMessage? read = await InferenceWorkerProtocol.ReadAsync(stream, CancellationToken.None);

        Assert.NotNull(read);
        Assert.NotNull(read!.BinaryPayload);
        Assert.Empty(read.BinaryPayload);
        Assert.Equal(0, read.BinaryPayloadLength);
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(InferenceWorkerProtocol.MaxMessageBytes)]
    public async Task InvalidBinaryAttachmentLength_IsRejectedBeforeReadingPayload(int binaryPayloadLength)
    {
        using var stream = await CreateRawJsonFrameAsync(new WorkerMessage(9, InferenceWorkerProtocol.Result)
        {
            BinaryPayloadLength = binaryPayloadLength,
        });

        InvalidDataException error = await Assert.ThrowsAsync<InvalidDataException>(
            async () => await InferenceWorkerProtocol.ReadAsync(stream, CancellationToken.None));
        Assert.Contains("out of range", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void MissingTtsBinaryAttachment_IsRejectedByClientGuard()
    {
        var response = new WorkerMessage(11, InferenceWorkerProtocol.Result);

        InvalidDataException error = Assert.Throws<InvalidDataException>(
            () => InferenceWorkerClient.RequireTtsBinaryPayload(response));
        Assert.Contains("did not include binary audio", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task TruncatedBinaryAttachment_ThrowsEndOfStream()
    {
        using var stream = await CreateRawJsonFrameAsync(new WorkerMessage(11, InferenceWorkerProtocol.Result)
        {
            BinaryPayloadLength = 4,
        });

        await Assert.ThrowsAsync<EndOfStreamException>(
            async () => await InferenceWorkerProtocol.ReadAsync(stream, CancellationToken.None));
    }

    private static async Task<MemoryStream> CreateRawJsonFrameAsync(WorkerMessage message)
    {
        byte[] json = JsonSerializer.SerializeToUtf8Bytes(message, InferenceWorkerProtocol.JsonOptions);
        byte[] header = new byte[4];
        BinaryPrimitives.WriteInt32LittleEndian(header, json.Length);
        var stream = new MemoryStream();
        await stream.WriteAsync(header);
        await stream.WriteAsync(json);
        stream.Position = 0;
        return stream;
    }
}
