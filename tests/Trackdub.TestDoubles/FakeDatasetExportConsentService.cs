using Trackdub.Contracts;
using Trackdub.Domain.Projects;

namespace Trackdub.TestDoubles;

public sealed class FakeDatasetExportConsentService : IDatasetExportConsentService
{
    private readonly Dictionary<Guid, DatasetExportConsentRecord> records = new();

    public Task<bool> IsConsentGrantedAsync(Guid projectId, CancellationToken cancellationToken)
    {
        bool granted = records.TryGetValue(projectId, out DatasetExportConsentRecord? record) && record.IsActive;
        return Task.FromResult(granted);
    }

    public Task<DatasetExportConsentRecord?> GetConsentAsync(Guid projectId, CancellationToken cancellationToken)
    {
        records.TryGetValue(projectId, out DatasetExportConsentRecord? record);
        return Task.FromResult(record);
    }

    public Task<DatasetExportConsentRecord> RecordConsentAsync(
        Guid projectId,
        string? notes,
        CancellationToken cancellationToken)
    {
        DatasetExportConsentRecord record = DatasetExportConsentRecord.Create(projectId, notes);
        records[projectId] = record;
        return Task.FromResult(record);
    }

    public Task RevokeConsentAsync(Guid projectId, CancellationToken cancellationToken)
    {
        if (records.TryGetValue(projectId, out DatasetExportConsentRecord? record))
        {
            records[projectId] = record with { RevokedAtUtc = DateTimeOffset.UtcNow };
        }

        return Task.CompletedTask;
    }

    public void GrantConsent(Guid projectId) =>
        records[projectId] = DatasetExportConsentRecord.Create(projectId, notes: null);
}
