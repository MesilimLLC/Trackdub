using Trackdub.Domain.VisualTracking;

namespace Trackdub.Contracts.VisualTracking;

/// <summary>Immutable, project-local conditioning bytes. Does not publish a map revision or grant model use.</summary>
public interface IVisualConditioningArtifactStore
{
    Task PublishAsync(VisualConditioningArtifact artifact, Stream source, CancellationToken cancellationToken);

    /// <summary>Returns a verified readable stream at position zero. The caller owns its lifetime.</summary>
    Task<Stream> OpenVerifiedAsync(VisualConditioningArtifact artifact, CancellationToken cancellationToken);
}
