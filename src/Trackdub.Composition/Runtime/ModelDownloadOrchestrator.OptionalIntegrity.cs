using Trackdub.Contracts;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Infrastructure.Persistence.Repositories;

namespace Trackdub.Composition.Runtime;

public sealed partial class ModelDownloadOrchestrator
{
    // A null result means a verified mismatch was recorded and repair may proceed.
    private async Task<(ModelDownloadResult? Result, IReadOnlyList<string>? OptionalRepairFiles)> CheckInstalledHashesForDownloadAsync(
        BundledModelManifestEntry entry,
        InstalledModelFiles installed,
        string downloadRoot,
        CancellationToken cancellationToken)
    {
        var (failedPath, hashResult) = await VerifyRequiredFilesAsync(
            entry, installed.RootDirectory, installed.RequiredFiles, cancellationToken).ConfigureAwait(false);

        if (!hashResult.IsValid)
        {
            if (!hashResult.WasVerified)
                return (new ModelDownloadResult(entry.ModelId, false, installed.State, hashResult.FailureReason), null);

            await RecordInstalledHashFailureAsync(entry, installed.RootDirectory, failedPath, cancellationToken).ConfigureAwait(false);
            logger?.LogWarning($"Model '{entry.ModelId}' file '{failedPath}' failed hash verification (expected {hashResult.ExpectedSha256}, actual {hashResult.ActualSha256}). Repair is required.");
            return (null, ResolveOptionalRepairFiles(entry, installed.RootDirectory, downloadRoot, failedPath));
        }

        if (hashResult.WasVerified)
            await ClearVerifiedOptionalArtifactsAsync(installed.Record, entry, installed.RequiredFiles, cancellationToken).ConfigureAwait(false);

        return (new ModelDownloadResult(entry.ModelId, true, installed.State, null), null);
    }

    private static IReadOnlyList<string> SelectDownloadFiles(
        IReadOnlyList<string>? optionalRepairFiles,
        IReadOnlyList<string>? deltaFiles,
        IReadOnlyList<string> allRequiredFiles) => optionalRepairFiles ?? deltaFiles ?? allRequiredFiles;

    private static IReadOnlyList<string>? ResolveOptionalRepairFiles(
        BundledModelManifestEntry entry, string installedRoot, string downloadRoot, string failedPath) =>
        LocalModelCacheRecordStore.RootsEqual(installedRoot, downloadRoot) && !IsDefaultArtifact(entry, failedPath)
            ? [failedPath]
            : null;

    private static bool IsVerifiedDefaultArtifactFailure(
        BundledModelManifestEntry entry, HashVerificationResult result, string path) =>
        result.WasVerified && IsDefaultArtifact(entry, path);

    private static bool IsDefaultArtifact(BundledModelManifestEntry entry, string path) =>
        ModelDownloadManifestFiles.ResolveRequiredFiles(entry).Contains(path, StringComparer.OrdinalIgnoreCase);

    private Task RecordDownloadedHashFailureAsync(
        BundledModelManifestEntry entry,
        string rootDirectory,
        (string Path, IReadOnlyList<string>? OptionalRepairFiles, IReadOnlyList<string>? DeltaFiles) failure,
        CancellationToken cancellationToken) =>
        failure.OptionalRepairFiles is not null || failure.DeltaFiles is not null
            ? RecordInstalledHashFailureAsync(entry, rootDirectory, failure.Path, cancellationToken)
            : SetModelIntegrityStateAsync(entry.ModelId, integrityFailed: true, entry, rootDirectory, cancellationToken);

    private Task RecordInstalledHashFailureAsync(
        BundledModelManifestEntry entry,
        string rootDirectory,
        string failedPath,
        CancellationToken cancellationToken)
    {
        if (IsDefaultArtifact(entry, failedPath))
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
