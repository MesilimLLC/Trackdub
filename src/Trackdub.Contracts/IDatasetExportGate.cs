namespace Trackdub.Contracts;

/// <summary>
/// Checks whether a project's correction dataset may leave the machine.
/// The public core ships no concrete implementation; a consuming product supplies its own policy.
/// A missing gate fails closed: exports carrying human review data are blocked.
/// </summary>
public interface IDatasetExportGate
{
    Task<DatasetExportGateResult> EvaluateAsync(DatasetExportContext context, CancellationToken cancellationToken);
}

public sealed record DatasetExportContext(
    Guid ProjectId,
    int RecordCount,
    IReadOnlyList<string> RequestedFields);

public sealed record DatasetExportGateResult(
    bool IsAllowed,
    string? BlockReason);
