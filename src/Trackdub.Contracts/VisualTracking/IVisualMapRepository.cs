using Trackdub.Domain.VisualTracking;

namespace Trackdub.Contracts.VisualTracking;

public interface IVisualMapRepository
{
    /// <summary>Returns the stored pointer only. ReadAsync verifies the manifest before use.</summary>
    Task<Guid?> GetCurrentIdAsync(Guid projectId, Guid assetId, CancellationToken cancellationToken);

    /// <summary>A null revision selects the most recently committed revision for this asset.</summary>
    Task<VisualMapRevision?> ReadAsync(Guid projectId, Guid assetId, Guid? revisionId, CancellationToken cancellationToken);

    /// <summary>A null parent is valid only when publishing the first revision.</summary>
    Task<VisualMapRevision> PublishAsync(VisualMap map, Guid? expectedParent, CancellationToken cancellationToken);
}
