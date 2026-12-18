using Trackdub.Application.Projects;
using Trackdub.Contracts;
using Trackdub.Contracts.Projects;
using Trackdub.Contracts.Transcripts;
using Trackdub.Domain.Transcript;

namespace Trackdub.Application.Transcripts;

/// <summary>
/// Records human review decisions on transcript segments.
/// Called only from the product shell: core save paths are reachable from non-human hosts
/// (headless CLI, API, cloud workers), so human provenance is captured at the shell edge.
/// </summary>
public sealed class SegmentReviewService(
    ISegmentReviewRepository reviewRepository,
    ITranscriptRepository transcriptRepository,
    IArtifactStore? artifactStore = null)
{
    public async Task<SegmentReviewRecord> RecordDecisionAsync(
        RecordSegmentReviewRequest request,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);

        TranscriptRevision? sourceRevision = await transcriptRepository.GetRevisionAsync(
            request.SourceRevisionId, cancellationToken).ConfigureAwait(false);
        if (sourceRevision is null || sourceRevision.ProjectId != request.ProjectId)
        {
            throw new InvalidOperationException($"Cannot record a review for missing transcript revision '{request.SourceRevisionId}'.");
        }

        IReadOnlyList<TranscriptSegment> segments = await transcriptRepository.GetSegmentsAsync(
            request.SourceRevisionId, cancellationToken).ConfigureAwait(false);
        TranscriptSegment? segment = segments.FirstOrDefault(candidate => candidate.Id == request.SegmentId);
        if (segment is null)
        {
            throw new InvalidOperationException($"Cannot record a review for missing segment '{request.SegmentId}'.");
        }

        ProjectManifest? manifest = artifactStore is null
            ? null
            : await artifactStore.ReadJsonAsync<ProjectManifest>(
                ProjectArtifactPaths.ManifestRelativePath,
                cancellationToken).ConfigureAwait(false);
        TranscriptRevision? currentRevision = await transcriptRepository.GetCurrentRevisionAsync(
            request.ProjectId, cancellationToken).ConfigureAwait(false);
        SegmentStageRunMap? candidateStageRunMap = manifest?.ProjectId == request.ProjectId
            ? manifest.UiSettings?.SegmentStageRuns
            : null;
        SegmentStageRunMap? stageRunMap = currentRevision?.Id == sourceRevision.Id &&
            candidateStageRunMap?.AsrTranscriptRevisionId == sourceRevision.Id
                ? candidateStageRunMap
                : null;
        Guid? mappedStageRunId = SegmentStageRunProvenanceStore.ResolveStageRunId(
            segment.SegmentIndex,
            stageRunMap,
            translation: false,
            revisionStageRunId: null);

        SegmentReviewRecord? existing = (await reviewRepository.ListByRevisionAsync(
            request.ProjectId,
            request.SourceRevisionId,
            cancellationToken).ConfigureAwait(false))
            .FirstOrDefault(record => record.SegmentId == request.SegmentId);

        SegmentReviewRecord record = existing is null
            ? SegmentReviewRecord.Create(
                request.ProjectId,
                request.SourceRevisionId,
                request.SegmentId,
                request.Decision,
                segment.Text,
                request.EditedText,
                request.SpeakerId,
                mappedStageRunId ?? sourceRevision.StageRunId)
            : existing.WithDecision(
                request.Decision,
                segment.Text,
                request.EditedText,
                request.SpeakerId,
                mappedStageRunId ?? existing.StageRunId ?? sourceRevision.StageRunId);

        return await reviewRepository.UpsertAsync(record, cancellationToken).ConfigureAwait(false);
    }
}
