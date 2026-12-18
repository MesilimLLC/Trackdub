using Trackdub.Domain.Projects;

namespace Trackdub.Contracts;

/// <summary>
/// Durable project-scoped consent for correction dataset export, persisted with the project.
/// </summary>
public interface IDatasetExportConsentService
{
    Task<bool> IsConsentGrantedAsync(Guid projectId, CancellationToken cancellationToken);

    Task<DatasetExportConsentRecord?> GetConsentAsync(Guid projectId, CancellationToken cancellationToken);

    Task<DatasetExportConsentRecord> RecordConsentAsync(
        Guid projectId,
        string? notes,
        CancellationToken cancellationToken);

    Task RevokeConsentAsync(Guid projectId, CancellationToken cancellationToken);
}
