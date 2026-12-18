using System.Text.Json;
using Trackdub.Contracts;
using Trackdub.Contracts.Transcripts;
using Trackdub.Domain;
using Trackdub.Domain.Transcript;

namespace Trackdub.Application.Transcripts;

/// <summary>
/// Builds correction pairs from captured review decisions and exports them as JSONL.
/// The export is gated by IDatasetExportGate; a missing gate fails closed because the
/// payload carries human review data off-machine. The gate policy (consent, tiers,
/// field allow-list) is supplied by the consuming product.
/// </summary>
public sealed class CorrectionDatasetExportService(
    ISegmentReviewRepository reviewRepository,
    ITranscriptRepository transcriptRepository,
    IProjectStageRunStore stageRunStore,
    IDatasetExportGate? gate = null)
{
    public async Task<IReadOnlyList<CorrectionPair>> BuildCorrectionPairsAsync(
        Guid projectId,
        CancellationToken cancellationToken)
    {
        IReadOnlyList<SegmentReviewRecord> reviews = await reviewRepository.ListByProjectAsync(projectId, cancellationToken).ConfigureAwait(false);
        IReadOnlyList<StageRunRecord> stageRuns = await stageRunStore.ListByProjectAsync(projectId, cancellationToken).ConfigureAwait(false);
        Dictionary<Guid, StageRunRecord> stageRunsById = stageRuns.ToDictionary(stageRun => stageRun.Id);

        var pairs = new List<CorrectionPair>();
        foreach (SegmentReviewRecord review in reviews)
        {
            TranscriptRevision? revision = await transcriptRepository.GetRevisionAsync(review.SourceRevisionId, cancellationToken).ConfigureAwait(false);
            if (revision is null || revision.ProjectId != projectId)
            {
                continue;
            }

            IReadOnlyList<TranscriptSegment> segments = await transcriptRepository.GetSegmentsAsync(review.SourceRevisionId, cancellationToken).ConfigureAwait(false);
            TranscriptSegment? segment = segments.FirstOrDefault(candidate => candidate.Id == review.SegmentId);
            if (segment is null)
            {
                continue;
            }

            StageRunRecord? stageRun = review.StageRunId is { } stageRunId && stageRunsById.TryGetValue(stageRunId, out StageRunRecord? match)
                ? match
                : null;
            StageRunRuntimeInfo? runtimeInfo = stageRun?.RuntimeInfo;

            pairs.Add(new CorrectionPair(
                review.ProjectId,
                review.SourceRevisionId,
                review.SegmentId,
                segment.Text,
                review.EditedText,
                review.Decision,
                review.StageRunId,
                runtimeInfo?.ModelId,
                runtimeInfo?.SelectedProvider,
                runtimeInfo?.BenchmarkEvidenceId,
                review.UpdatedAtUtc));
        }

        return pairs;
    }

    public async Task<DatasetExportResult> ExportAsync(
        Guid projectId,
        string outputPath,
        IReadOnlyList<string> requestedFields,
        CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(outputPath);

        IReadOnlyList<CorrectionPair> pairs = await BuildCorrectionPairsAsync(projectId, cancellationToken).ConfigureAwait(false);
        DatasetExportGateResult gateResult = gate is null
            ? new DatasetExportGateResult(false, "No dataset export policy is configured.")
            : await gate.EvaluateAsync(
                new DatasetExportContext(projectId, pairs.Count, requestedFields),
                cancellationToken).ConfigureAwait(false);
        if (!gateResult.IsAllowed)
        {
            throw new InvalidOperationException($"Dataset export blocked: {gateResult.BlockReason}");
        }

        string[] lines = pairs.Select(pair => JsonSerializer.Serialize(pair)).ToArray();
        await File.WriteAllLinesAsync(outputPath, lines, cancellationToken).ConfigureAwait(false);
        return new DatasetExportResult(outputPath, pairs.Count);
    }
}
