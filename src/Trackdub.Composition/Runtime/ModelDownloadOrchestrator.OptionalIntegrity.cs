using Trackdub.Contracts;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Infrastructure.Persistence.Repositories;

namespace Trackdub.Composition.Runtime;

public sealed partial class ModelDownloadOrchestrator
{
    // Null means a verified mismatch has been recorded and the caller should attempt repair.
    private async Task<ModelDownloadResult?> CheckInstalledHashesForDownloadAsync(
        BundledModelManifestEntry entry,
        InstalledModelFiles installed,
        CancellationToken cancellationToken)
    {
        var (failedPath, hashResult) = await VerifyRequiredFilesAsync(
            entry, installed.RootDirectory, installed.RequiredFiles, cancellationToken).ConfigureAwait(false);

        if (!hashResult.IsValid)
        {
            if (!hashResult.WasVerified)
                return new ModelDownloadResult(entry.ModelId, false, installed.State, hashResult.FailureReason);

            await RecordInstalledHashFailureAsync(entry, installed.RootDirectory, failedPath, cancellationToken).ConfigureAwait(false);
            logger?.LogWarning($"Model '{entry.ModelId}' file '{failedPath}' failed hash verification (expected {hashResult.ExpectedSha256}, actual {hashResult.ActualSha256}). Repair is required.");
            return null;
        }

        if (hashResult.WasVerified)
            await ClearVerifiedOptionalArtifactsAsync(installed.Record, entry, installed.RequiredFiles, cancellationToken).ConfigureAwait(false);

        return new ModelDownloadResult(entry.ModelId, true, installed.State, null);
    }

    private Task RecordInstalledHashFailureAsync(
        BundledModelManifestEntry entry,
        string rootDirectory,
        string failedPath,
        CancellationToken cancellationToken)
    {
        if (ModelDownloadManifestFiles.ResolveRequiredFiles(entry).Contains(failedPath, StringComparer.OrdinalIgnoreCase))
        {
            return SetModelIntegrityStateAsync(entry.ModelId, integrityFailed: true, entry, rootDirectory, cancellationToken);
        }

        return cacheStore.MutateAsync(records => records.Select(record => Matches(record, entry, rootDirectory)
            ? record with
            {
                FailedOptionalArtifactPaths = (record.FailedOptionalArtifactPaths ?? []).Append(failedPath)
                    .Distinct(StringComparer.OrdinalIgnoreCase).ToArray()
            }
            : record).ToArray(), cancellationToken);
    }

    private Task ClearVerifiedOptionalArtifactsAsync(
        LocalModelCacheRecord? selectedRecord,
        BundledModelManifestEntry entry,
        IReadOnlyList<string> verifiedFiles,
        CancellationToken cancellationToken)
    {
        if (selectedRecord?.FailedOptionalArtifactPaths is not { } failedPaths || !failedPaths.Intersect(verifiedFiles, StringComparer.OrdinalIgnoreCase).Any())
        {
            return Task.CompletedTask;
        }

        return cacheStore.MutateAsync(records => records.Select(record => Matches(record, entry, selectedRecord.RootPath)
            ? record with { FailedOptionalArtifactPaths = KeepUnverifiedOptionalArtifacts(record, entry, verifiedFiles) }
            : record).ToArray(), cancellationToken);
    }

    private static IReadOnlyList<string>? KeepUnverifiedOptionalArtifacts(
        LocalModelCacheRecord record,
        BundledModelManifestEntry entry,
        IReadOnlyList<string> verifiedFiles)
    {
        if (record.FailedOptionalArtifactPaths is not { Count: > 0 } failedPaths)
            return null;

        string[] remaining = failedPaths.Except(
            verifiedFiles.Where(path => entry.DownloadFileHashes.TryGetValue(path, out string? hash) && !string.IsNullOrWhiteSpace(hash)),
            StringComparer.OrdinalIgnoreCase).ToArray();
        return remaining.Length == 0 ? null : remaining;
    }

    private static bool Matches(LocalModelCacheRecord record, BundledModelManifestEntry entry, string rootDirectory) =>
        record.ModelId.Equals(entry.ModelId, StringComparison.OrdinalIgnoreCase) &&
        LocalModelCacheRecordStore.RootsEqual(record.RootPath, rootDirectory);

    private sealed record InstalledModelFiles(
        LocalModelCacheRecord? Record,
        string RootDirectory,
        IReadOnlyList<string> RequiredFiles,
        ModelCacheState State);

    private sealed record VerifiedModelFiles(HashVerificationResult Hash, IReadOnlyList<string> RequiredPaths);
}
