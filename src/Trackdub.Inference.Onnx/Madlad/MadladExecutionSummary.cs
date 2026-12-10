using Trackdub.Contracts.Pipeline;

namespace Trackdub.Inference.Onnx.Madlad;

internal sealed record MadladSegmentExecution(string Text, StageRuntimeExecutionSummary Summary);

internal sealed class MadladExecutionSummary
{
    private readonly List<string> bootstrapDetails = [];
    private StageRuntimeExecutionSummary? metadata;

    public StageRuntimeExecutionSummary? Summary => metadata is { } current
        ? current with { BootstrapDetail = DescribeBootstrap(current) }
        : null;

    public void Record(MadladSegmentExecution segment)
    {
        StageRuntimeExecutionSummary next = segment.Summary;
        if (!string.IsNullOrWhiteSpace(next.BootstrapDetail) && !bootstrapDetails.Contains(next.BootstrapDetail, StringComparer.Ordinal))
        {
            bootstrapDetails.Add(next.BootstrapDetail);
        }

        metadata = metadata is { } previous ? Merge(previous, next) : next;
    }

    private string? DescribeBootstrap(StageRuntimeExecutionSummary current)
    {
        string details = string.Join(" ", bootstrapDetails);
        return current.SelectedProvider == "mixed"
            ? $"MADLAD ran segments on multiple providers. {details}".TrimEnd()
            : bootstrapDetails.Count > 0 ? details : null;
    }

    private static StageRuntimeExecutionSummary Merge(StageRuntimeExecutionSummary previous, StageRuntimeExecutionSummary next) =>
        previous with
        {
            SelectedProvider = previous.SelectedProvider == next.SelectedProvider ? previous.SelectedProvider : "mixed",
            ModelId = Match(previous.ModelId, next.ModelId),
            ModelAlias = Match(previous.ModelAlias, next.ModelAlias),
            ModelVariant = Match(previous.ModelVariant, next.ModelVariant)
        };

    private static string? Match(string? previous, string? next) =>
        string.Equals(previous, next, StringComparison.Ordinal) ? previous : null;
}
