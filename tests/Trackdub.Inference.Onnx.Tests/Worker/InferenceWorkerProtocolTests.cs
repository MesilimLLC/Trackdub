using System.Buffers.Binary;
using System.Text.Json;
using Trackdub.Inference.Onnx.Worker;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;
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

    [Fact]
    public async Task LatentSync_request_preserves_plan_integrity_and_dedicated_worker_requirement()
    {
        var plan = new StageRuntimePlan
        {
            Stage = RuntimeStage.LipSynthesis,
            Status = StageRuntimePlanStatus.Ready,
            ExecutionProvider = ExecutionProviderKind.Cuda,
            ModelIntegrityStatus = RuntimeModelIntegrityStatus.Verified,
            ModelRevisionHash = new string('a', 64),
            RequirePreferredExecutionProvider = true,
        };
        var frames = new FrameExtractionResult("source", 1280, 720, 65, 25);
        var anchor = new LipSynthesisFaceAnchor(0.25, 0.1, 0.2, 0.3, new string('a', 64));
        var request = new WorkerLatentSyncRequest(frames, "audio.wav", "staged", WorkerPlan.From(plan), anchor, new LipSynthesisOptions(.9, 10, 15));
        using var stream = new MemoryStream();
        var ct = TestContext.Current.CancellationToken;
        await InferenceWorkerProtocol.WriteAsync(stream, new WorkerMessage(13,
            InferenceWorkerProtocol.LatentSyncRepair, InferenceWorkerProtocol.ToPayload(request)), ct);
        stream.Position = 0;
        var read = await InferenceWorkerProtocol.ReadAsync(stream, ct);
        var actual = InferenceWorkerProtocol.FromPayload<WorkerLatentSyncRequest>(read!.Payload);
        Assert.Equal(frames, actual.Frames);
        Assert.Equal(anchor, actual.ApprovedFaceAnchor);
        Assert.Equal(request.Options, actual.Options);
        Assert.Equal(RuntimeModelIntegrityStatus.Verified, actual.Plan.ToStageRuntimePlan().ModelIntegrityStatus);
        Assert.Equal(plan.ModelRevisionHash, actual.Plan.ModelRevisionHash);
        using var shared = new InferenceWorkerClient("unused-worker.exe");
        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            shared.RepairLatentSyncAsync(frames, "audio.wav", "staged", plan, ct));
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
