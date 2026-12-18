using Trackdub.Application.Transcripts;
using Trackdub.Domain.Transcript;
using Trackdub.TestDoubles;

namespace Trackdub.Application.Tests;

public sealed class SegmentReviewServiceTests
{
    private static (Guid ProjectId, TranscriptRevision Revision, TranscriptSegment Segment) SeedProject(
        FakeTranscriptRepository transcripts,
        Guid? stageRunId = null)
    {
        Guid projectId = Guid.NewGuid();
        var revision = TranscriptRevision.Create(projectId, stageRunId, revisionNumber: 1, DateTimeOffset.UtcNow);
        var segment = TranscriptSegment.Create(revision.Id, 0, 0.0, 1.5, "Hello", detectedLanguage: "en");
        transcripts.Seed(revision, [segment]);
        return (projectId, revision, segment);
    }

    [Fact]
    public async Task RecordDecisionAsync_accepted_records_decision_with_provenance()
    {
        var reviewRepository = new FakeSegmentReviewRepository();
        var transcripts = new FakeTranscriptRepository();
        var service = new SegmentReviewService(reviewRepository, transcripts);
        Guid stageRunId = Guid.NewGuid();
        (Guid projectId, TranscriptRevision revision, TranscriptSegment segment) = SeedProject(transcripts, stageRunId);

        SegmentReviewRecord record = await service.RecordDecisionAsync(
            new RecordSegmentReviewRequest(projectId, revision.Id, segment.Id, SegmentReviewDecision.Accepted),
            TestContext.Current.CancellationToken);

        Assert.Equal(projectId, record.ProjectId);
        Assert.Equal(revision.Id, record.SourceRevisionId);
        Assert.Equal(segment.Id, record.SegmentId);
        Assert.Equal(SegmentReviewDecision.Accepted, record.Decision);
        Assert.Equal("Hello", record.OriginalText);
        Assert.Null(record.EditedText);
        Assert.Equal(stageRunId, record.StageRunId);
        Assert.Equal(SegmentReviewRecord.CurrentVersion, record.SchemaVersion);
    }

    [Fact]
    public async Task RecordDecisionAsync_edited_records_edited_text_and_speaker()
    {
        var reviewRepository = new FakeSegmentReviewRepository();
        var transcripts = new FakeTranscriptRepository();
        var service = new SegmentReviewService(reviewRepository, transcripts);
        (Guid projectId, TranscriptRevision revision, TranscriptSegment segment) = SeedProject(transcripts);
        Guid speakerId = Guid.NewGuid();

        SegmentReviewRecord record = await service.RecordDecisionAsync(
            new RecordSegmentReviewRequest(
                projectId,
                revision.Id,
                segment.Id,
                SegmentReviewDecision.Edited,
                EditedText: "Hello world",
                SpeakerId: speakerId),
            TestContext.Current.CancellationToken);

        Assert.Equal(SegmentReviewDecision.Edited, record.Decision);
        Assert.Equal("Hello", record.OriginalText);
        Assert.Equal("Hello world", record.EditedText);
        Assert.Equal(speakerId, record.SpeakerId);
    }

    [Fact]
    public async Task RecordDecisionAsync_repeat_decision_updates_existing_record()
    {
        var reviewRepository = new FakeSegmentReviewRepository();
        var transcripts = new FakeTranscriptRepository();
        var service = new SegmentReviewService(reviewRepository, transcripts);
        (Guid projectId, TranscriptRevision revision, TranscriptSegment segment) = SeedProject(transcripts);

        SegmentReviewRecord first = await service.RecordDecisionAsync(
            new RecordSegmentReviewRequest(projectId, revision.Id, segment.Id, SegmentReviewDecision.Accepted),
            TestContext.Current.CancellationToken);
        SegmentReviewRecord repeated = await service.RecordDecisionAsync(
            new RecordSegmentReviewRequest(projectId, revision.Id, segment.Id, SegmentReviewDecision.Rejected),
            TestContext.Current.CancellationToken);

        IReadOnlyList<SegmentReviewRecord> records = await reviewRepository.ListByRevisionAsync(
            projectId, revision.Id, TestContext.Current.CancellationToken);
        SegmentReviewRecord single = Assert.Single(records);
        Assert.Equal(first.Id, single.Id);
        Assert.Equal(SegmentReviewDecision.Rejected, single.Decision);
        Assert.Equal(first.Id, repeated.Id);
    }

    [Fact]
    public async Task RecordDecisionAsync_unknown_revision_throws()
    {
        var reviewRepository = new FakeSegmentReviewRepository();
        var transcripts = new FakeTranscriptRepository();
        var service = new SegmentReviewService(reviewRepository, transcripts);
        (Guid projectId, TranscriptRevision revision, TranscriptSegment segment) = SeedProject(transcripts);

        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            service.RecordDecisionAsync(
                new RecordSegmentReviewRequest(projectId, Guid.NewGuid(), segment.Id, SegmentReviewDecision.Accepted),
                TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task RecordDecisionAsync_revision_from_another_project_throws()
    {
        var reviewRepository = new FakeSegmentReviewRepository();
        var transcripts = new FakeTranscriptRepository();
        var service = new SegmentReviewService(reviewRepository, transcripts);
        (Guid projectId, TranscriptRevision revision, TranscriptSegment segment) = SeedProject(transcripts);

        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            service.RecordDecisionAsync(
                new RecordSegmentReviewRequest(Guid.NewGuid(), revision.Id, segment.Id, SegmentReviewDecision.Accepted),
                TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task RecordDecisionAsync_unknown_segment_throws()
    {
        var reviewRepository = new FakeSegmentReviewRepository();
        var transcripts = new FakeTranscriptRepository();
        var service = new SegmentReviewService(reviewRepository, transcripts);
        (Guid projectId, TranscriptRevision revision, TranscriptSegment segment) = SeedProject(transcripts);

        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            service.RecordDecisionAsync(
                new RecordSegmentReviewRequest(projectId, revision.Id, Guid.NewGuid(), SegmentReviewDecision.Accepted),
                TestContext.Current.CancellationToken));
    }
}
