using Trackdub.Contracts.Pipeline;

namespace Trackdub.Inference.Ggml.Whisper;

/// <summary>
/// Runs whisper.cpp over the pipeline's speech regions and maps its centisecond segment output
/// onto <see cref="RecognizedTranscriptSegment"/>. Each region is transcribed separately so the
/// native call only sees that region's audio; segment timestamps are offset back onto the source
/// timeline and segment indices are assigned in region order.
/// </summary>
internal sealed class WhisperCppTranscriber(IWhisperCppRuntime runtime)
{
    private readonly IWhisperCppRuntime runtime = runtime ?? throw new ArgumentNullException(nameof(runtime));

    public IReadOnlyList<RecognizedTranscriptSegment> Transcribe(
        string modelPath,
        int? deviceIndex,
        int threads,
        string? language,
        bool translateToEnglish,
        IReadOnlyList<WhisperCppAudioRegion> regions,
        CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);
        ArgumentNullException.ThrowIfNull(regions);

        if (regions.Count == 0)
        {
            return [];
        }

        WhisperCppOptions options = new(
            string.IsNullOrWhiteSpace(language) ? null : language,
            translateToEnglish,
            threads <= 0 ? 1 : threads);

        using IWhisperCppSession session = runtime.Open(modelPath, deviceIndex, options.Threads);

        List<RecognizedTranscriptSegment> segments = [];
        int index = 0;

        foreach (WhisperCppAudioRegion region in regions)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (region.Samples is null || region.Samples.Length == 0)
            {
                continue;
            }

            WhisperCppTranscript transcript = session.Transcribe(region.Samples, options, cancellationToken);
            string? segmentLanguage = transcript.Language ?? options.Language;

            foreach (WhisperCppSegment segment in transcript.Segments)
            {
                string text = segment.Text?.Trim() ?? string.Empty;
                if (text.Length == 0)
                {
                    continue;
                }

                double start = region.StartSeconds + (segment.StartCentiseconds / 100.0);
                double end = region.StartSeconds + (segment.EndCentiseconds / 100.0);
                if (end < start)
                {
                    end = start;
                }

                segments.Add(new RecognizedTranscriptSegment(
                    index++,
                    start,
                    end,
                    text,
                    segmentLanguage,
                    Words: null));
            }
        }

        return segments;
    }
}
