using Trackdub.Contracts.Pipeline;

namespace Trackdub.Inference.Onnx.Madlad;

internal sealed record MadladSegmentExecution(string Text, StageRuntimeExecutionSummary Summary);

internal sealed class MadladExecutionSummary
{
    private const int MaxListedTruncatedSegments = 10;

    private readonly List<string> bootstrapDetails = [];
    private readonly List<MadladSegmentTiming> timings = [];
    private StageRuntimeExecutionSummary? metadata;

    public IReadOnlyList<MadladSegmentTiming> Timings => timings;

    public void RecordTiming(MadladSegmentTiming timing)
    {
        timings.Add(timing);
        MadladSegmentDiagnostics.LogIfEnabled(timing);
    }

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
        string? bootstrap = current.SelectedProvider == "mixed"
            ? $"MADLAD ran segments on multiple providers. {details}".TrimEnd()
            : bootstrapDetails.Count > 0 ? details : null;
        string? truncation = DescribeTruncation();
        return truncation is null ? bootstrap : bootstrap is null ? truncation : $"{bootstrap} {truncation}";
    }

    private string? DescribeTruncation()
    {
        int[] indexes = timings.Where(static timing => timing.LooksTruncated).Select(static timing => timing.Index).ToArray();
        if (indexes.Length == 0)
        {
            return null;
        }

        string listed = string.Join(", ", indexes.Take(MaxListedTruncatedSegments));
        string more = indexes.Length > MaxListedTruncatedSegments ? $" and {indexes.Length - MaxListedTruncatedSegments} more" : string.Empty;
        return $"MADLAD output was under half the source length for {indexes.Length} segment(s) and may have dropped sentences (segment {listed}{more}).";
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
