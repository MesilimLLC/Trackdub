using Trackdub.Application.Projects;
using Trackdub.Application.Transcripts;
using Trackdub.Contracts;
using Trackdub.Contracts.Projects;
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
    public async Task RecordDecisionAsync_uses_segment_provenance_and_updates_it_on_rereview()
    {
        var reviewRepository = new FakeSegmentReviewRepository();
        var transcripts = new FakeTranscriptRepository();
        var artifactStore = new FakeArtifactStore();
        Guid revisionStageRunId = Guid.NewGuid();
        Guid firstSegmentStageRunId = Guid.NewGuid();
        Guid rereviewStageRunId = Guid.NewGuid();
        (Guid projectId, TranscriptRevision revision, TranscriptSegment segment) = SeedProject(transcripts, revisionStageRunId);
        DateTimeOffset now = DateTimeOffset.UtcNow;
        await artifactStore.WriteJsonAsync(
            ProjectArtifactPaths.ManifestRelativePath,
            new ProjectManifest(
                projectId,
                "Review provenance",
                1,
                now,
                now,
                UiSettings: new ProjectUiSettings(SegmentStageRuns: new SegmentStageRunMap(
                    Asr: new Dictionary<int, Guid> { [segment.SegmentIndex] = firstSegmentStageRunId },
                    AsrTranscriptRevisionId: revision.Id))),
            TestContext.Current.CancellationToken);
        var service = new SegmentReviewService(reviewRepository, transcripts, artifactStore);

        SegmentReviewRecord first = await service.RecordDecisionAsync(
            new RecordSegmentReviewRequest(projectId, revision.Id, segment.Id, SegmentReviewDecision.Accepted),
            TestContext.Current.CancellationToken);

        Assert.Equal(firstSegmentStageRunId, first.StageRunId);
        await artifactStore.WriteJsonAsync(
            ProjectArtifactPaths.ManifestRelativePath,
            new ProjectManifest(
                projectId,
                "Review provenance",
                1,
                now,
                now,
                UiSettings: new ProjectUiSettings(SegmentStageRuns: new SegmentStageRunMap(
                    Asr: new Dictionary<int, Guid> { [segment.SegmentIndex] = rereviewStageRunId },
                    AsrTranscriptRevisionId: revision.Id))),
            TestContext.Current.CancellationToken);

        SegmentReviewRecord repeated = await service.RecordDecisionAsync(
            new RecordSegmentReviewRequest(projectId, revision.Id, segment.Id, SegmentReviewDecision.Edited, "Updated"),
            TestContext.Current.CancellationToken);

        Assert.Equal(first.Id, repeated.Id);
        Assert.Equal(rereviewStageRunId, repeated.StageRunId);
        Assert.Equal(SegmentReviewDecision.Edited, repeated.Decision);
    }

    [Fact]
    public async Task RecordDecisionAsync_does_not_apply_current_segment_map_to_an_older_revision()
    {
        var reviewRepository = new FakeSegmentReviewRepository();
        var transcripts = new FakeTranscriptRepository();
        var artifactStore = new FakeArtifactStore();
        Guid projectId = Guid.NewGuid();
        Guid oldRevisionRunId = Guid.NewGuid();
        Guid currentRevisionRunId = Guid.NewGuid();
        Guid currentSegmentRunId = Guid.NewGuid();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        TranscriptRevision oldRevision = TranscriptRevision.Create(projectId, oldRevisionRunId, 1, now);
        TranscriptSegment oldSegment = TranscriptSegment.Create(oldRevision.Id, 0, 0, 1.5, "Old text", detectedLanguage: "en");
        TranscriptRevision currentRevision = TranscriptRevision.Create(projectId, currentRevisionRunId, 2, now);
        TranscriptSegment currentSegment = TranscriptSegment.Create(currentRevision.Id, 0, 0, 1.5, "Current text", detectedLanguage: "en");
        transcripts.Seed(oldRevision, [oldSegment]);
        transcripts.Seed(currentRevision, [currentSegment]);
        await artifactStore.WriteJsonAsync(
            ProjectArtifactPaths.ManifestRelativePath,
            new ProjectManifest(
                projectId,
                "Review provenance",
                1,
                now,
                now,
                UiSettings: new ProjectUiSettings(SegmentStageRuns: new SegmentStageRunMap(
                    Asr: new Dictionary<int, Guid> { [currentSegment.SegmentIndex] = currentSegmentRunId },
                    AsrTranscriptRevisionId: currentRevision.Id))),
            TestContext.Current.CancellationToken);
        var service = new SegmentReviewService(reviewRepository, transcripts, artifactStore);

        SegmentReviewRecord review = await service.RecordDecisionAsync(
            new RecordSegmentReviewRequest(projectId, oldRevision.Id, oldSegment.Id, SegmentReviewDecision.Accepted),
            TestContext.Current.CancellationToken);

        Assert.Equal(oldRevisionRunId, review.StageRunId);
    }

    [Fact]
    public async Task RecordDecisionAsync_uses_a_map_scoped_to_the_reviewed_revision_even_when_it_is_not_current()
    {
        var reviewRepository = new FakeSegmentReviewRepository();
        var transcripts = new FakeTranscriptRepository();
        var artifactStore = new FakeArtifactStore();
        Guid projectId = Guid.NewGuid();
        Guid oldRevisionRunId = Guid.NewGuid();
        Guid currentRevisionRunId = Guid.NewGuid();
        Guid oldSegmentRunId = Guid.NewGuid();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        TranscriptRevision oldRevision = TranscriptRevision.Create(projectId, oldRevisionRunId, 1, now);
        TranscriptSegment oldSegment = TranscriptSegment.Create(oldRevision.Id, 0, 0, 1.5, "Old text", detectedLanguage: "en");
        TranscriptRevision currentRevision = TranscriptRevision.Create(projectId, currentRevisionRunId, 2, now);
        TranscriptSegment currentSegment = TranscriptSegment.Create(currentRevision.Id, 0, 0, 1.5, "Current text", detectedLanguage: "en");
        transcripts.Seed(oldRevision, [oldSegment]);
        transcripts.Seed(currentRevision, [currentSegment]);
        await artifactStore.WriteJsonAsync(
            ProjectArtifactPaths.ManifestRelativePath,
            new ProjectManifest(
                projectId,
                "Scoped review provenance",
                1,
                now,
                now,
                UiSettings: new ProjectUiSettings(SegmentStageRuns: new SegmentStageRunMap(
                    Asr: new Dictionary<int, Guid> { [oldSegment.SegmentIndex] = oldSegmentRunId },
                    AsrTranscriptRevisionId: oldRevision.Id))),
            TestContext.Current.CancellationToken);
        var service = new SegmentReviewService(reviewRepository, transcripts, artifactStore);

        SegmentReviewRecord review = await service.RecordDecisionAsync(
            new RecordSegmentReviewRequest(projectId, oldRevision.Id, oldSegment.Id, SegmentReviewDecision.Accepted),
            TestContext.Current.CancellationToken);

        Assert.Equal(oldSegmentRunId, review.StageRunId);
    }

    [Fact]
    public async Task RecordDecisionAsync_uses_historical_provenance_after_a_later_asr_run()
    {
        var reviewRepository = new FakeSegmentReviewRepository();
        var transcripts = new FakeTranscriptRepository();
        var artifactStore = new FakeArtifactStore();
        Guid projectId = Guid.NewGuid();
        Guid historicalRunId = Guid.NewGuid();
        Guid currentRunId = Guid.NewGuid();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        TranscriptRevision historicalRevision = TranscriptRevision.Create(projectId, historicalRunId, 1, now);
        TranscriptSegment historicalSegment = TranscriptSegment.Create(historicalRevision.Id, 0, 0, 1, "Historical", detectedLanguage: "en");
        TranscriptRevision currentRevision = TranscriptRevision.Create(projectId, currentRunId, 2, now);
        TranscriptSegment currentSegment = TranscriptSegment.Create(currentRevision.Id, 0, 0, 1, "Current", detectedLanguage: "en");
        transcripts.Seed(historicalRevision, [historicalSegment]);
        transcripts.Seed(currentRevision, [currentSegment]);
        await artifactStore.WriteJsonAsync(
            ProjectArtifactPaths.ManifestRelativePath,
            new ProjectManifest(
                projectId,
                "Historical review provenance",
                1,
                now,
                now,
                UiSettings: new ProjectUiSettings(SegmentStageRuns: new SegmentStageRunMap(
                    Asr: new Dictionary<int, Guid> { [0] = currentRunId },
                    AsrTranscriptRevisionId: currentRevision.Id,
                    AsrByTranscriptRevision: new Dictionary<Guid, IReadOnlyDictionary<int, Guid>>
                    {
                        [historicalRevision.Id] = new Dictionary<int, Guid> { [0] = historicalRunId },
                    }))),
            TestContext.Current.CancellationToken);
        var service = new SegmentReviewService(reviewRepository, transcripts, artifactStore);

        SegmentReviewRecord review = await service.RecordDecisionAsync(
            new RecordSegmentReviewRequest(projectId, historicalRevision.Id, historicalSegment.Id, SegmentReviewDecision.Accepted),
            TestContext.Current.CancellationToken);

        Assert.Equal(historicalRunId, review.StageRunId);
    }

    [Fact]
    public async Task RecordDecisionAsync_does_not_fall_back_when_revision_map_omits_segment()
    {
        var transcripts = new FakeTranscriptRepository();
        var artifactStore = new FakeArtifactStore();
        Guid revisionRunId = Guid.NewGuid();
        Guid mappedDifferentSegmentRunId = Guid.NewGuid();
        (Guid projectId, TranscriptRevision revision, TranscriptSegment segment) = SeedProject(transcripts, revisionRunId);
        DateTimeOffset now = DateTimeOffset.UtcNow;
        await artifactStore.WriteJsonAsync(
            ProjectArtifactPaths.ManifestRelativePath,
            new ProjectManifest(
                projectId,
                "Partial revision map",
                1,
                now,
                now,
                UiSettings: new ProjectUiSettings(SegmentStageRuns: new SegmentStageRunMap(
                    Asr: new Dictionary<int, Guid> { [segment.SegmentIndex + 1] = mappedDifferentSegmentRunId },
                    AsrTranscriptRevisionId: revision.Id))),
            TestContext.Current.CancellationToken);

        var newReviewService = new SegmentReviewService(new FakeSegmentReviewRepository(), transcripts, artifactStore);
        SegmentReviewRecord newReview = await newReviewService.RecordDecisionAsync(
            new RecordSegmentReviewRequest(projectId, revision.Id, segment.Id, SegmentReviewDecision.Accepted),
            TestContext.Current.CancellationToken);

        var rereviewRepository = new FakeSegmentReviewRepository();
        await rereviewRepository.UpsertAsync(
            SegmentReviewRecord.Create(
                projectId,
                revision.Id,
                segment.Id,
                SegmentReviewDecision.Accepted,
                segment.Text,
                editedText: null,
                speakerId: null,
                stageRunId: revisionRunId),
            TestContext.Current.CancellationToken);
        var rereviewService = new SegmentReviewService(rereviewRepository, transcripts, artifactStore);
        SegmentReviewRecord rereview = await rereviewService.RecordDecisionAsync(
            new RecordSegmentReviewRequest(projectId, revision.Id, segment.Id, SegmentReviewDecision.Rejected),
            TestContext.Current.CancellationToken);

        Assert.Null(newReview.StageRunId);
        Assert.Null(rereview.StageRunId);
    }

    [Fact]
    public void SegmentReviewRecord_requires_edit_text_only_for_edited_decisions()
    {
        Guid projectId = Guid.NewGuid();
        Guid revisionId = Guid.NewGuid();
        Guid segmentId = Guid.NewGuid();
        SegmentReviewRecord accepted = SegmentReviewRecord.Create(
            projectId,
            revisionId,
            segmentId,
            SegmentReviewDecision.Accepted,
            "Original",
            editedText: null,
            speakerId: null,
            stageRunId: null);

        Assert.Throws<ArgumentException>(() => SegmentReviewRecord.Create(
            projectId,
            revisionId,
            segmentId,
            SegmentReviewDecision.Edited,
            "Original",
            editedText: " ",
            speakerId: null,
            stageRunId: null));
        Assert.Throws<ArgumentException>(() => accepted.WithDecision(
            SegmentReviewDecision.Edited,
            "Original",
            editedText: null,
            speakerId: null,
            stageRunId: null));
        Assert.Throws<ArgumentException>(() => accepted.WithDecision(
            SegmentReviewDecision.Accepted,
            "Original",
            editedText: "unrelated edit",
            speakerId: null,
            stageRunId: null));
        Assert.Throws<ArgumentException>(() => SegmentReviewRecord.Create(
            projectId,
            revisionId,
            segmentId,
            SegmentReviewDecision.Rejected,
            "Original",
            editedText: "unrelated edit",
            speakerId: null,
            stageRunId: null));
    }

    [Fact]
    public async Task RecordDecisionAsync_rereview_preserves_segment_provenance_when_map_is_unavailable()
    {
        var reviewRepository = new FakeSegmentReviewRepository();
        var transcripts = new FakeTranscriptRepository();
        var artifactStore = new FakeArtifactStore();
        Guid segmentStageRunId = Guid.NewGuid();
        (Guid projectId, TranscriptRevision revision, TranscriptSegment segment) = SeedProject(transcripts, Guid.NewGuid());
        SegmentReviewRecord existing = SegmentReviewRecord.Create(
            projectId,
            revision.Id,
            segment.Id,
            SegmentReviewDecision.Accepted,
            segment.Text,
            null,
            null,
            segmentStageRunId);
        await reviewRepository.UpsertAsync(existing, TestContext.Current.CancellationToken);
        var service = new SegmentReviewService(reviewRepository, transcripts, artifactStore);

        SegmentReviewRecord rereview = await service.RecordDecisionAsync(
            new RecordSegmentReviewRequest(projectId, revision.Id, segment.Id, SegmentReviewDecision.Edited, "Revised"),
            TestContext.Current.CancellationToken);

        Assert.Equal(segmentStageRunId, rereview.StageRunId);
    }

    [Fact]
    public async Task RecordDecisionAsync_ignores_a_segment_map_scoped_to_an_older_revision()
    {
        var reviewRepository = new FakeSegmentReviewRepository();
        var transcripts = new FakeTranscriptRepository();
        var artifactStore = new FakeArtifactStore();
        Guid projectId = Guid.NewGuid();
        Guid oldRevisionRunId = Guid.NewGuid();
        Guid currentRevisionRunId = Guid.NewGuid();
        Guid staleSegmentRunId = Guid.NewGuid();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        TranscriptRevision oldRevision = TranscriptRevision.Create(projectId, oldRevisionRunId, 1, now);
        TranscriptSegment oldSegment = TranscriptSegment.Create(oldRevision.Id, 4, 0, 1.5, "Old text", detectedLanguage: "en");
        TranscriptRevision currentRevision = TranscriptRevision.Create(projectId, currentRevisionRunId, 2, now);
        TranscriptSegment currentSegment = TranscriptSegment.Create(currentRevision.Id, 4, 0, 1.5, "Split segment", detectedLanguage: "en");
        transcripts.Seed(oldRevision, [oldSegment]);
        transcripts.Seed(currentRevision, [currentSegment]);
        await artifactStore.WriteJsonAsync(
            ProjectArtifactPaths.ManifestRelativePath,
            new ProjectManifest(
                projectId,
                "Stale provenance map",
                1,
                now,
                now,
                UiSettings: new ProjectUiSettings(SegmentStageRuns: new SegmentStageRunMap(
                    Asr: new Dictionary<int, Guid> { [currentSegment.SegmentIndex] = staleSegmentRunId },
                    AsrTranscriptRevisionId: oldRevision.Id))),
            TestContext.Current.CancellationToken);
        var service = new SegmentReviewService(reviewRepository, transcripts, artifactStore);

        SegmentReviewRecord review = await service.RecordDecisionAsync(
            new RecordSegmentReviewRequest(projectId, currentRevision.Id, currentSegment.Id, SegmentReviewDecision.Accepted),
            TestContext.Current.CancellationToken);

        Assert.Equal(currentRevisionRunId, review.StageRunId);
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
