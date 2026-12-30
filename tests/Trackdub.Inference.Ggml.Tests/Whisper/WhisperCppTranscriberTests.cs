using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Ggml.Whisper;

namespace Trackdub.Inference.Ggml.Tests.Whisper;

public sealed class WhisperCppTranscriberTests
{
    private sealed class ScriptedSession(IReadOnlyList<WhisperCppTranscript> responses) : IWhisperCppSession
    {
        private readonly Queue<WhisperCppTranscript> responses = new(responses);

        public List<int> CallLengths { get; } = [];

        public WhisperCppTranscript Transcribe(
            float[] mono16K,
            WhisperCppOptions options,
            CancellationToken cancellationToken)
        {
            CallLengths.Add(mono16K.Length);
            return responses.Dequeue();
        }

        public void Dispose()
        {
        }
    }

    private sealed class FakeRuntime(IWhisperCppSession session) : IWhisperCppRuntime
    {
        public string? ModelPath { get; private set; }
        public int? DeviceIndex { get; private set; }
        public int Threads { get; private set; }

        public IWhisperCppSession Open(string modelPath, int? deviceIndex, int threads)
        {
            ModelPath = modelPath;
            DeviceIndex = deviceIndex;
            Threads = threads;
            return session;
        }
    }

    private static WhisperCppTranscript Transcript(params WhisperCppSegment[] segments) =>
        new("en", segments);

    [Fact]
    public void Segments_AreOffset_AndIndexed_InRegionOrder()
    {
        ScriptedSession session = new([
            Transcript(new WhisperCppSegment(0, 200, "hello")),
            Transcript(new WhisperCppSegment(0, 200, "world")),
        ]);
        FakeRuntime runtime = new(session);
        WhisperCppTranscriber transcriber = new(runtime);

        List<WhisperCppAudioRegion> regions =
        [
            new(10.0, new float[160]),
            new(20.0, new float[160]),
        ];

        var result = transcriber.Transcribe(
            "model.bin", 3, 4, null, false, regions, CancellationToken.None);

        Assert.Equal(2, result.Count);

        Assert.Equal(0, result[0].Index);
        Assert.Equal(10.0, result[0].StartSeconds, 3);
        Assert.Equal(12.0, result[0].EndSeconds, 3);
        Assert.Equal("hello", result[0].Text);
        Assert.Equal("en", result[0].DetectedLanguage);

        Assert.Equal(1, result[1].Index);
        Assert.Equal(20.0, result[1].StartSeconds, 3);
        Assert.Equal(22.0, result[1].EndSeconds, 3);
        Assert.Equal("world", result[1].Text);

        Assert.Equal("model.bin", runtime.ModelPath);
        Assert.Equal(3, runtime.DeviceIndex);
        Assert.Equal(4, runtime.Threads);
        Assert.Equal(2, session.CallLengths.Count);
    }

    [Fact]
    public void BlankSegments_AreSkipped_AndIndicesStayContiguous()
    {
        ScriptedSession session = new([
            Transcript(
                new WhisperCppSegment(0, 100, "   "),
                new WhisperCppSegment(0, 100, "real")),
        ]);
        WhisperCppTranscriber transcriber = new(new FakeRuntime(session));

        var result = transcriber.Transcribe(
            "model.bin", null, 1, null, false,
            [new WhisperCppAudioRegion(0, new float[80])],
            CancellationToken.None);

        RecognizedTranscriptSegment segment = Assert.Single(result);
        Assert.Equal(0, segment.Index);
        Assert.Equal("real", segment.Text);
    }

    [Fact]
    public void EmptyRegions_DoNotOpenTheModel()
    {
        FakeRuntime runtime = new(new ScriptedSession([]));
        WhisperCppTranscriber transcriber = new(runtime);

        var result = transcriber.Transcribe(
            "model.bin", null, 1, null, false,
            [],
            CancellationToken.None);

        Assert.Empty(result);
        Assert.Null(runtime.ModelPath);
    }

    [Fact]
    public void CancelledToken_StopsBeforeTranscription()
    {
        using CancellationTokenSource cts = new();
        cts.Cancel();

        ScriptedSession session = new([Transcript(new WhisperCppSegment(0, 100, "x"))]);
        WhisperCppTranscriber transcriber = new(new FakeRuntime(session));

        Assert.ThrowsAny<OperationCanceledException>(() => transcriber.Transcribe(
            "model.bin", null, 1, null, false,
            [new WhisperCppAudioRegion(0, new float[80])],
            cts.Token));
    }
}
