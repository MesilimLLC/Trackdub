using Trackdub.Contracts.Licensing;
using Trackdub.Domain;

namespace Trackdub.Infrastructure.Persistence.Repositories;

public sealed class LocalModelCacheRegistrar(LocalModelCacheRecordStore recordStore) : IModelCacheRegistrar
{
    private readonly LocalModelCacheRecordStore recordStore = recordStore ?? throw new ArgumentNullException(nameof(recordStore));

    public Task RegisterAsync(
        LocalModelCacheRecord record,
        CancellationToken cancellationToken = default) => RegisterVerifiedAsync(record, [], cancellationToken);

    public async Task RegisterVerifiedAsync(
        LocalModelCacheRecord record,
        IReadOnlyList<string> verifiedRelativePaths,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(record);
        ArgumentNullException.ThrowIfNull(verifiedRelativePaths);

        await recordStore
            .MutateAsync(
                existingRecords =>
                {
                    LocalModelCacheRecord? existing = existingRecords.FirstOrDefault(candidate =>
                        string.Equals(candidate.ModelId, record.ModelId, StringComparison.OrdinalIgnoreCase) &&
                        LocalModelCacheRecordStore.RootsEqual(candidate.RootPath, record.RootPath));

                    LocalModelCacheRecord merged = existing is null
                        ? record
                        : record with
                        {
                            FailedOptionalArtifactPaths = MergeFailedOptionalArtifactPaths(existing, record, verifiedRelativePaths),
                            Variants = LocalModelCacheRecordStore.CompatibleVariants(record, existing.Variants.Concat(record.Variants))
                        };

                    return existingRecords
                        .Where(candidate =>
                            !string.Equals(candidate.ModelId, record.ModelId, StringComparison.OrdinalIgnoreCase) ||
                            !LocalModelCacheRecordStore.RootsEqual(candidate.RootPath, record.RootPath))
                        .Append(merged)
                        .ToArray();
                },
                cancellationToken)
            .ConfigureAwait(false);
    }

    private static IReadOnlyList<string>? MergeFailedOptionalArtifactPaths(
        LocalModelCacheRecord existing,
        LocalModelCacheRecord record,
        IReadOnlyList<string> verifiedRelativePaths)
    {
        string[] paths = (existing.FailedOptionalArtifactPaths ?? [])
            .Except(verifiedRelativePaths, StringComparer.OrdinalIgnoreCase)
            .Union(record.FailedOptionalArtifactPaths ?? [], StringComparer.OrdinalIgnoreCase).ToArray();
        return paths.Length == 0 ? null : paths;
    }
}
