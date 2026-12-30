using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Ggml.Whisper;

namespace Trackdub.Inference.Ggml.Tests.Whisper;

public sealed class WhisperCppTranscriberTests
{
    private sealed class ScriptedSession(IReadOnlyList<WhisperCppTranscript> responses) : IWhisperCppSession
    {
        private readonly Queue<WhisperCppTranscript> responses = new(responses);

        public List<int> CallLengths { get; } = [];

        public string LibraryVersion => "test";

        public string DeviceDescription => "test device";

        public int DeviceIndex => 0;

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
        public bool? StrictAdmission { get; private set; }

        public Task<IWhisperCppSession> OpenAsync(
            string modelPath,
            int? deviceIndex,
            bool strictAdmission,
            CancellationToken cancellationToken = default)
        {
            ModelPath = modelPath;
            DeviceIndex = deviceIndex;
            StrictAdmission = strictAdmission;
            return Task.FromResult(session);
        }
    }

    private static WhisperCppSegment Segment(long start, long end, string text, params double[] confidences) =>
        new(
            start,
            end,
            text,
            [.. confidences.Select(confidence => new WhisperCppToken(text, confidence))]);

    private static WhisperCppTranscript Transcript(params WhisperCppSegment[] segments) =>
        new("en", segments);

    [Fact]
    public async Task Segments_AreOffset_AndKeepTheirRegionIndices()
    {
        ScriptedSession session = new([
            Transcript(Segment(0, 200, "hello", 0.9)),
            Transcript(Segment(0, 200, "world", 0.8)),
        ]);
        FakeRuntime runtime = new(session);
        WhisperCppTranscriber transcriber = new(runtime);

        List<WhisperCppAudioRegion> regions =
        [
            new(4, 10.0, 12.0, new float[160]),
            new(7, 20.0, 22.0, new float[160]),
        ];

        var result = await transcriber.TranscribeAsync(
            "model.bin", 3, true, 4, null, false, regions, CancellationToken.None);

        Assert.Equal(2, result.Segments.Count);
        Assert.True(runtime.StrictAdmission);

        Assert.Equal(4, result.Segments[0].Index);
        Assert.Equal(10.0, result.Segments[0].StartSeconds, 3);
        Assert.Equal(12.0, result.Segments[0].EndSeconds, 3);
        Assert.Equal("hello", result.Segments[0].Text);
        Assert.Equal("en", result.Segments[0].DetectedLanguage);
        Assert.Equal(0.9, Assert.Single(result.Segments[0].Words).Confidence);

        Assert.Equal(7, result.Segments[1].Index);
        Assert.Equal(20.0, result.Segments[1].StartSeconds, 3);
        Assert.Equal(22.0, result.Segments[1].EndSeconds, 3);
        Assert.Equal("world", result.Segments[1].Text);

        Assert.Equal("model.bin", runtime.ModelPath);
        Assert.Equal(3, runtime.DeviceIndex);
        Assert.Equal(2, session.CallLengths.Count);
    }

    [Fact]
    public async Task MultipleNativeSegments_InOneRegion_AreMergedWithoutChangingTheIndex()
    {
        ScriptedSession session = new([
            Transcript(
                Segment(0, 100, "hello", 0.9),
                Segment(100, 200, "there", 0.7)),
        ]);
        WhisperCppTranscriber transcriber = new(new FakeRuntime(session));

        var result = await transcriber.TranscribeAsync(
            "model.bin", null, false, 1, null, false,
            [new WhisperCppAudioRegion(12, 5, 7, new float[320])],
            CancellationToken.None);

        RecognizedTranscriptSegment segment = Assert.Single(result.Segments);
        Assert.Equal(12, segment.Index);
        Assert.Equal(5.0, segment.StartSeconds, 3);
        Assert.Equal(7.0, segment.EndSeconds, 3);
        Assert.Equal("hello there", segment.Text);
        Assert.Equal(2, segment.Words.Count);
        Assert.Equal(0, segment.Words[0].WordIndex);
        Assert.Equal(1, segment.Words[1].WordIndex);
    }

    [Fact]
    public async Task NarrowNativeSpans_DoNotChangeTheCallerRegionBoundary()
    {
        ScriptedSession session = new([
            Transcript(Segment(50, 150, "hello", 0.9)),
        ]);
        WhisperCppTranscriber transcriber = new(new FakeRuntime(session));

        var result = await transcriber.TranscribeAsync(
            "model.bin", null, false, 1, null, false,
            [new WhisperCppAudioRegion(3, 10, 12, new float[320])],
            CancellationToken.None);

        RecognizedTranscriptSegment segment = Assert.Single(result.Segments);
        Assert.Equal(10.0, segment.StartSeconds, 3);
        Assert.Equal(12.0, segment.EndSeconds, 3);
        RecognizedTranscriptWord word = Assert.Single(segment.Words);
        Assert.Equal(10.5, word.StartSeconds, 3);
        Assert.Equal(11.5, word.EndSeconds, 3);
    }

    [Fact]
    public async Task BlankAndEmptyRegions_ProduceEmptySegmentsAtTheirOriginalIndices()
    {
        ScriptedSession session = new([
            Transcript(Segment(0, 100, "   ")),
            Transcript(),
        ]);
        WhisperCppTranscriber transcriber = new(new FakeRuntime(session));

        var result = await transcriber.TranscribeAsync(
            "model.bin", null, false, 1, null, false,
            [
                new WhisperCppAudioRegion(2, 4, 5, new float[80]),
                new WhisperCppAudioRegion(5, 8, 9, []),
            ],
            CancellationToken.None);

        Assert.Equal(2, result.Segments.Count);
        Assert.Equal(2, result.Segments[0].Index);
        Assert.Equal(string.Empty, result.Segments[0].Text);
        Assert.Equal(4.0, result.Segments[0].StartSeconds, 3);
        Assert.Equal(5.0, result.Segments[0].EndSeconds, 3);
        Assert.Equal(5, result.Segments[1].Index);
        Assert.Equal(string.Empty, result.Segments[1].Text);
        Assert.Equal(8.0, result.Segments[1].StartSeconds, 3);
        Assert.Equal(9.0, result.Segments[1].EndSeconds, 3);
        Assert.Equal([80, 0], session.CallLengths);
    }

    [Fact]
    public async Task PunctuationOnlyNativeText_ProducesABlankRegion()
    {
        ScriptedSession session = new([
            Transcript(Segment(0, 100, " . . . ")),
        ]);
        WhisperCppTranscriber transcriber = new(new FakeRuntime(session));

        var result = await transcriber.TranscribeAsync(
            "model.bin", null, false, 1, null, false,
            [new WhisperCppAudioRegion(9, 4, 5, new float[80])],
            CancellationToken.None);

        RecognizedTranscriptSegment segment = Assert.Single(result.Segments);
        Assert.Equal(9, segment.Index);
        Assert.Equal(string.Empty, segment.Text);
        Assert.Equal(4.0, segment.StartSeconds, 3);
        Assert.Equal(5.0, segment.EndSeconds, 3);
    }

    [Fact]
    public async Task EmptyRegions_DoNotOpenTheModel()
    {
        FakeRuntime runtime = new(new ScriptedSession([]));
        WhisperCppTranscriber transcriber = new(runtime);

        var result = await transcriber.TranscribeAsync(
            "model.bin", null, false, 1, null, false,
            [],
            CancellationToken.None);

        Assert.Empty(result.Segments);
        Assert.Null(result.LibraryVersion);
        Assert.Null(runtime.ModelPath);
    }

    [Fact]
    public async Task CancelledToken_StopsBeforeTranscription()
    {
        using CancellationTokenSource cts = new();
        cts.Cancel();

        ScriptedSession session = new([Transcript(Segment(0, 100, "x"))]);
        WhisperCppTranscriber transcriber = new(new FakeRuntime(session));

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => transcriber.TranscribeAsync(
            "model.bin", null, false, 1, null, false,
            [new WhisperCppAudioRegion(0, 0, 1, new float[80])],
            cts.Token));
    }

    [Fact]
    public void BuildRecognizedWords_DistributesWordsAcrossTheSegmentAndAveragesConfidence()
    {
        var words = WhisperCppTranscriber.BuildRecognizedWords("one two", 2, 4, [0.8, 1.0]);

        Assert.Equal(2, words.Count);
        Assert.Equal(2, words[0].StartSeconds, 3);
        Assert.Equal(3, words[0].EndSeconds, 3);
        Assert.Equal(4, words[1].EndSeconds, 3);
        Assert.All(words, word => Assert.Equal(0.9, word.Confidence));
    }
}
