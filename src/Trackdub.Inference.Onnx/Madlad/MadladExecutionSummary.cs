using Trackdub.Contracts.Pipeline;

namespace Trackdub.Inference.Onnx.Madlad;

internal sealed record MadladSegmentExecution(string Text, StageRuntimeExecutionSummary Summary, bool RetriedOnCpu);

internal sealed class MadladExecutionSummary
{
    private string? cpuRetryDetail;

    public StageRuntimeExecutionSummary? Summary { get; private set; }

    public void Record(MadladSegmentExecution segment)
    {
        StageRuntimeExecutionSummary next = segment.Summary;
        if (segment.RetriedOnCpu)
        {
            cpuRetryDetail ??= $"MADLAD retried decoder overflow on {next.SelectedProvider} ({next.ModelVariant ?? "variant unknown"}).";
            if (!string.IsNullOrWhiteSpace(next.BootstrapDetail) && !cpuRetryDetail.Contains(next.BootstrapDetail, StringComparison.Ordinal))
            {
                cpuRetryDetail = $"{cpuRetryDetail} {next.BootstrapDetail}";
            }
        }

        Summary = Summary is { } previous ? Merge(previous, next) : next;
        if (Summary.SelectedProvider == "mixed")
        {
            Summary = Summary with { BootstrapDetail = $"MADLAD completed segments on multiple providers. {cpuRetryDetail}".TrimEnd() };
        }
        else if (cpuRetryDetail is not null)
        {
            Summary = Summary with { BootstrapDetail = cpuRetryDetail };
        }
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
