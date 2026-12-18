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
        var segmentsByRevisionId = new Dictionary<Guid, IReadOnlyDictionary<Guid, TranscriptSegment>>();
        var invalidRevisionIds = new HashSet<Guid>();
        foreach (SegmentReviewRecord review in reviews)
        {
            if (invalidRevisionIds.Contains(review.SourceRevisionId))
            {
                continue;
            }

            if (!segmentsByRevisionId.TryGetValue(review.SourceRevisionId, out IReadOnlyDictionary<Guid, TranscriptSegment>? segmentsById))
            {
                TranscriptRevision? revision = await transcriptRepository.GetRevisionAsync(review.SourceRevisionId, cancellationToken).ConfigureAwait(false);
                if (revision is null || revision.ProjectId != projectId)
                {
                    invalidRevisionIds.Add(review.SourceRevisionId);
                    continue;
                }

                IReadOnlyList<TranscriptSegment> segments = await transcriptRepository.GetSegmentsAsync(review.SourceRevisionId, cancellationToken).ConfigureAwait(false);
                segmentsById = segments.ToDictionary(segment => segment.Id);
                segmentsByRevisionId.Add(review.SourceRevisionId, segmentsById);
            }

            if (!segmentsById.TryGetValue(review.SegmentId, out TranscriptSegment? segment))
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
        string[] fields = NormalizeRequestedFields(requestedFields);
        DatasetExportGateResult gateResult = gate is null
            ? new DatasetExportGateResult(false, "No dataset export policy is configured.")
            : await gate.EvaluateAsync(
                new DatasetExportContext(projectId, pairs.Count, fields),
                cancellationToken).ConfigureAwait(false);
        if (!gateResult.IsAllowed)
        {
            throw new InvalidOperationException($"Dataset export blocked: {gateResult.BlockReason}");
        }

        string[] lines = pairs.Select(pair => JsonSerializer.Serialize(
            fields.ToDictionary(field => field, field => ReadField(pair, field), StringComparer.Ordinal))).ToArray();
        string? outputDirectory = Path.GetDirectoryName(Path.GetFullPath(outputPath));
        if (!string.IsNullOrEmpty(outputDirectory))
        {
            Directory.CreateDirectory(outputDirectory);
        }

        await File.WriteAllLinesAsync(outputPath, lines, cancellationToken).ConfigureAwait(false);
        return new DatasetExportResult(outputPath, pairs.Count);
    }

    private static readonly IReadOnlyDictionary<string, Func<CorrectionPair, object?>> ExportFields =
        new Dictionary<string, Func<CorrectionPair, object?>>(StringComparer.OrdinalIgnoreCase)
        {
            ["project_id"] = pair => pair.ProjectId,
            ["source_revision_id"] = pair => pair.SourceRevisionId,
            ["segment_id"] = pair => pair.SegmentId,
            ["machine_output"] = pair => pair.MachineOutput,
            ["human_edit"] = pair => pair.HumanEdit,
            ["decision"] = pair => pair.Decision,
            ["stage_run_id"] = pair => pair.StageRunId,
            ["model_id"] = pair => pair.ModelId,
            ["selected_provider"] = pair => pair.SelectedProvider,
            ["benchmark_evidence_id"] = pair => pair.BenchmarkEvidenceId,
            ["reviewed_at_utc"] = pair => pair.ReviewedAtUtc,
        };

    private static string[] NormalizeRequestedFields(IReadOnlyList<string> requestedFields)
    {
        ArgumentNullException.ThrowIfNull(requestedFields);

        var fields = new HashSet<string>(StringComparer.Ordinal);
        foreach (string requestedField in requestedFields)
        {
            if (!ExportFields.TryGetValue(requestedField, out _))
            {
                throw new ArgumentException($"Unknown correction export field '{requestedField}'.", nameof(requestedFields));
            }

            fields.Add(ExportFields.Keys.First(field => field.Equals(requestedField, StringComparison.OrdinalIgnoreCase)));
        }

        return fields.ToArray();
    }

    private static object? ReadField(CorrectionPair pair, string field) =>
        ExportFields[field](pair);
}
