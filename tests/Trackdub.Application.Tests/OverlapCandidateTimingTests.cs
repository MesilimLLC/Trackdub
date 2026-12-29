using Trackdub.Application.Transcripts;
using Trackdub.Contracts.Pipeline;

namespace Trackdub.Application.Tests;

public sealed class OverlapCandidateTimingTests
{
    [Fact]
    public void Preserves_all_segments_and_word_evidence_in_source_time()
    {
        var first = new RecognizedTranscriptSegment(0, 0, 1, "one", "en", [new(0, 0.25, 0.75, "one", 0.9)]);
        var last = new RecognizedTranscriptSegment(1, 1, 2, "two");
        var result = OverlapRescueCandidateTranscriptionService.ToSourceTime([last, first], 10);
        Assert.Equal(["one", "two"], result.Select(s => s.Text));
        Assert.Equal(10, result[0].StartSeconds);
        Assert.Equal(12, result[1].EndSeconds);
        Assert.Equal("en", result[0].DetectedLanguage);
        Assert.Equal(new RecognizedTranscriptWord(0, 10.25, 10.75, "one", 0.9), Assert.Single(result[0].Words));
        Assert.Equal(0, first.StartSeconds);
        Assert.Empty(OverlapRescueCandidateTranscriptionService.ToSourceTime([], 10));
    }
}
