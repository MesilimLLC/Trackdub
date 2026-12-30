using Trackdub.Contracts.Pipeline;

namespace Trackdub.Inference.Ggml.Whisper;

/// <summary>
/// Runs whisper.cpp over the pipeline's speech regions and maps its centisecond segment output
/// onto <see cref="RecognizedTranscriptSegment"/>. Each input region produces exactly one output
/// segment, including an empty segment for silence, so downstream segment indices remain aligned
/// with the VAD regions they came from. Multiple native segments inside a region are merged.
/// </summary>
internal sealed record WhisperCppTranscriptionResult(
    IReadOnlyList<RecognizedTranscriptSegment> Segments,
    string? LibraryVersion,
    string? DeviceDescription,
    int? DeviceIndex);

internal sealed class WhisperCppTranscriber(IWhisperCppRuntime runtime)
{
    private readonly IWhisperCppRuntime runtime = runtime ?? throw new ArgumentNullException(nameof(runtime));

    public async Task<WhisperCppTranscriptionResult> TranscribeAsync(
        string modelPath,
        int? deviceIndex,
        bool strictAdmission,
        int threads,
        string? language,
        bool translateToEnglish,
        IEnumerable<WhisperCppAudioRegion> regions,
        CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);
        ArgumentNullException.ThrowIfNull(regions);

        int capacity = regions.TryGetNonEnumeratedCount(out int count) ? count : 0;
        using IEnumerator<WhisperCppAudioRegion> enumerator = regions.GetEnumerator();
        if (!enumerator.MoveNext())
        {
            return new WhisperCppTranscriptionResult([], null, null, null);
        }

        WhisperCppOptions options = new(
            language,
            translateToEnglish,
            threads <= 0 ? 1 : threads);

        using IWhisperCppSession session = await runtime
            .OpenAsync(modelPath, deviceIndex, strictAdmission, cancellationToken)
            .ConfigureAwait(false);

        List<RecognizedTranscriptSegment> segments = new(capacity);
        do
        {
            WhisperCppAudioRegion region = enumerator.Current;
            cancellationToken.ThrowIfCancellationRequested();
            WhisperCppTranscript transcript = await Task.Run(
                    () => session.Transcribe(region.Samples ?? [], options, cancellationToken),
                    cancellationToken)
                .ConfigureAwait(false);
            segments.Add(CreateRegionSegment(region, transcript, options.Language));
        }
        while (enumerator.MoveNext());

        return new WhisperCppTranscriptionResult(
            segments,
            session.LibraryVersion,
            session.DeviceDescription,
            session.DeviceIndex);
    }

    private static RecognizedTranscriptSegment CreateRegionSegment(
        WhisperCppAudioRegion region,
        WhisperCppTranscript transcript,
        string? requestedLanguage)
    {
        string? language = transcript.Language ?? NormalizeLanguage(requestedLanguage);
        var parts = new List<(string Text, double StartSeconds, double EndSeconds, IReadOnlyList<double> Confidences)>();
        foreach (WhisperCppSegment segment in transcript.Segments)
        {
            string text = segment.Text?.Trim() ?? string.Empty;
            if (text.Length == 0 || IsDegenerateTranscriptText(text))
            {
                continue;
            }

            double regionEnd = Math.Max(region.StartSeconds, region.EndSeconds);
            double start = Math.Clamp(
                region.StartSeconds + (segment.StartCentiseconds / 100.0),
                region.StartSeconds,
                regionEnd);
            double end = Math.Clamp(
                region.StartSeconds + (segment.EndCentiseconds / 100.0),
                start,
                regionEnd);
            parts.Add((text, start, end, [.. segment.Tokens.Select(static token => token.Confidence)]));
        }

        if (parts.Count == 0)
        {
            return CreateEmptySegment(region, language);
        }

        var words = new List<RecognizedTranscriptWord>();
        foreach ((string text, double start, double end, IReadOnlyList<double> confidences) in parts)
        {
            foreach (RecognizedTranscriptWord word in BuildRecognizedWords(text, start, end, confidences))
            {
                words.Add(new RecognizedTranscriptWord(
                    words.Count,
                    word.StartSeconds,
                    word.EndSeconds,
                    word.Text,
                    word.Confidence));
            }
        }

        return new RecognizedTranscriptSegment(
            region.Index,
            region.StartSeconds,
            Math.Max(region.StartSeconds, region.EndSeconds),
            string.Join(' ', parts.Select(static part => part.Text)),
            language,
            words);
    }

    private static bool IsDegenerateTranscriptText(string text)
    {
        foreach (char character in text)
        {
            if (char.IsLetterOrDigit(character))
            {
                return false;
            }
        }

        return true;
    }

    private static RecognizedTranscriptSegment CreateEmptySegment(WhisperCppAudioRegion region, string? language) =>
        new(
            region.Index,
            region.StartSeconds,
            Math.Max(region.StartSeconds, region.EndSeconds),
            string.Empty,
            NormalizeLanguage(language),
            Words: null);

    // whisper.cpp's non-DTW token timestamps are experimental and can collapse to zero-length tokens at
    // segment boundaries. Keep the conservative documented interpolation until DTW quality and cost are validated.
    internal static IReadOnlyList<RecognizedTranscriptWord> BuildRecognizedWords(
        string text,
        double startSeconds,
        double endSeconds,
        IReadOnlyList<double> tokenConfidences)
    {
        string[] words = text
            .Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        if (words.Length == 0 || endSeconds <= startSeconds)
        {
            return [];
        }

        double? averageConfidence = tokenConfidences.Count == 0
            ? null
            : tokenConfidences.Average();
        double step = (endSeconds - startSeconds) / words.Length;
        return words
            .Select((word, index) => new RecognizedTranscriptWord(
                index,
                startSeconds + (step * index),
                index == words.Length - 1 ? endSeconds : startSeconds + (step * (index + 1)),
                word,
                averageConfidence))
            .ToArray();
    }

    private static string? NormalizeLanguage(string? language) =>
        WhisperCppNativeSession.NormalizeTranscriptionLanguage(language);
}
