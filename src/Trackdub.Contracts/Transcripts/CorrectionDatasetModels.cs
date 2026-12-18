using Trackdub.Domain.Transcript;

namespace Trackdub.Contracts.Transcripts;

/// <summary>One machine-output -> human-decision pair, with stage provenance.</summary>
public sealed record CorrectionPair(
    Guid ProjectId,
    Guid SourceRevisionId,
    Guid SegmentId,
    string MachineOutput,
    string? HumanEdit,
    SegmentReviewDecision Decision,
    Guid? StageRunId,
    string? ModelId,
    string? SelectedProvider,
    string? BenchmarkEvidenceId,
    DateTimeOffset ReviewedAtUtc);

public sealed record DatasetExportResult(
    string OutputPath,
    int RecordCount);
