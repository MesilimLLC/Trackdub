using Trackdub.Domain;

namespace Trackdub.Contracts.Licensing;

/// <summary>
/// Registers locally available model files so runtime planning can use them.
/// </summary>
public interface IModelCacheRegistrar
{
    Task RegisterAsync(
        LocalModelCacheRecord record,
        CancellationToken cancellationToken = default);

    /// <summary>Registers a model and clears prior failures only for paths verified against manifest hashes.</summary>
    Task RegisterVerifiedAsync(
        LocalModelCacheRecord record,
        IReadOnlyList<string> verifiedRelativePaths,
        CancellationToken cancellationToken = default) => RegisterAsync(record, cancellationToken);
}
