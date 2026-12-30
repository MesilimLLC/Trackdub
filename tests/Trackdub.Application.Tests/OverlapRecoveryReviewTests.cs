using Trackdub.Application.Transcripts;
using Trackdub.Domain.Transcript;

namespace Trackdub.Application.Tests;

public sealed class OverlapRecoveryReviewTests
{
    [Fact]
    public void Only_explicit_reviewed_text_for_the_current_matching_speaker_and_interval_is_applied()
    {
        Guid revision = Guid.NewGuid(), speaker = Guid.NewGuid();
        var segment = new TranscriptSegment(Guid.NewGuid(), revision, 0, 3, 5, "original", speaker);
        var correction = new AcceptedOverlapCorrection(Guid.NewGuid(), revision, segment.Id, speaker, "reviewed");
        var candidate = new OverlapRescueCandidateTranscriptPayload(0, 0, 2, 6, "automatic", true, "test",
            Guid.NewGuid(), Guid.NewGuid(), speaker, null, null, [new(0, 3, 4, "automatic")], "hash", revision);
        var request = OverlapRecoveryReview.BuildEdit(correction, candidate, revision, segment);
        Assert.Equal(new EditedTranscriptSegment(segment.Id, "reviewed", speaker), Assert.Single(request.Segments));
        foreach (var invalid in new[] { candidate with { TargetSpeakerId = null },
            candidate with { TargetSpeakerId = Guid.NewGuid() }, candidate with { TranscriptRevisionId = Guid.NewGuid() },
            candidate with { SourceSegments = [new(0, 2, 3, "other")] } })
        {
            Assert.Throws<InvalidOperationException>(() => OverlapRecoveryReview.BuildEdit(correction, invalid, revision, segment));
        }
    }
}
