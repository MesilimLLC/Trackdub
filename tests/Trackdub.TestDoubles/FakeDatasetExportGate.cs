using Trackdub.Contracts;

namespace Trackdub.TestDoubles;

public sealed class FakeDatasetExportGate : IDatasetExportGate
{
    public bool Allow { get; set; } = true;

    public string? BlockReason { get; set; }

    public DatasetExportContext? LastContext { get; private set; }

    public Task<DatasetExportGateResult> EvaluateAsync(DatasetExportContext context, CancellationToken cancellationToken)
    {
        LastContext = context;
        return Task.FromResult(Allow
            ? new DatasetExportGateResult(true, null)
            : new DatasetExportGateResult(false, BlockReason ?? "Blocked by fake gate."));
    }
}
