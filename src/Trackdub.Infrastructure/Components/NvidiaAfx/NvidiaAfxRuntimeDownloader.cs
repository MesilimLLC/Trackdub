using System.IO.Compression;
using System.Security.Cryptography;
using Trackdub.Contracts;
using Trackdub.Infrastructure.Components;

namespace Trackdub.Infrastructure.Components.NvidiaAfx;

public sealed class NvidiaAfxRuntimeDownloader(
    ComponentStore componentStore,
    HttpClient httpClient,
    IApplicationLogger logger,
    Func<bool>? isStubbed = null,
    IComponentPackageAuthorizer? authorizer = null,
    TimeProvider? timeProvider = null,
    Func<TimeSpan, CancellationToken, Task>? delay = null)
{
    private readonly Func<bool> _isStubbed = isStubbed ?? NvidiaAfxIntegration.IsStubbed;
    private readonly ResumablePartTransfer _transfer = new(
        httpClient,
        authorizer ?? new PublicUrlComponentPackageAuthorizer(),
        logger,
        timeProvider,
        delay);

    public const string ComponentId = "nvidia-afx-runtime";
    private const string TempSuffix = ".downloading";
    private const string StagingSuffix = ".staging";

    public async Task<string> DownloadAndInstallAsync(
        NvidiaAfxRuntimePackage package,
        IProgress<double>? progress,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(package);

        if (_isStubbed())
        {
            throw new InvalidOperationException(NvidiaAfxIntegration.StubReason);
        }

        if (!NvidiaAfxRuntimePackageGates.IsDownloadable(package))
        {
            throw new InvalidOperationException(NvidiaAfxRuntimePackageGates.DescribeBlocker(package));
        }

        string componentDirectory = componentStore.GetComponentDirectory(ComponentId);
        string archivePath = Path.Join(componentDirectory, $"{package.Architecture}{TempSuffix}");
        Directory.CreateDirectory(componentDirectory);

        try
        {
            await DownloadArchiveAsync(package, archivePath, progress, cancellationToken).ConfigureAwait(false);

            string installPath = await ExtractAtomicallyAsync(componentDirectory, archivePath, cancellationToken).ConfigureAwait(false);
            componentStore.MarkInstalled(ComponentId);
            progress?.Report(1.0);
            logger.LogInformation($"NVIDIA AFX runtime package installed at '{installPath}' ({package.Architecture}).");
            return installPath;
        }
        catch
        {
            TryDelete(archivePath);
            throw;
        }
    }

    private static void TryDelete(string path)
    {
        try
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // Preserve the original failure; a leftover partial archive is retried and truncated
            // by the next download.
        }
    }

    /// <summary>
    /// Fetches the archive through the resumable cache (package id = architecture bucket). A size
    /// overrun discards the cache; network and authorization failures keep it for the next attempt.
    /// </summary>
    private async Task DownloadArchiveAsync(
        NvidiaAfxRuntimePackage package,
        string destinationPath,
        IProgress<double>? progress,
        CancellationToken cancellationToken)
    {
        var request = new PartTransferRequest(
            ComponentId,
            package.Architecture,
            package.DownloadUrl,
            package.RuntimeVersion,
            package.PartCount,
            package.SizeBytes,
            package.Sha256,
            (path, token) => VerifyArchiveAsync(path, package.Sha256, package.SizeBytes, token));
        string cacheDirectory = ResumablePartTransfer.GetCacheDirectory(componentStore.RootDirectory, request);
        try
        {
            await _transfer.DownloadAsync(
                request,
                cacheDirectory,
                destinationPath,
                written =>
                {
                    if (package.SizeBytes > 0)
                    {
                        progress?.Report((double)written / package.SizeBytes * 0.9d);
                    }
                },
                cancellationToken).ConfigureAwait(false);
        }
        catch (ComponentPackageIntegrityException ex)
        {
            // Size overrun or size/checksum mismatch: the cached bytes are bad, discard them.
            ResumablePartTransfer.DeleteCache(componentStore.RootDirectory, cacheDirectory);
            throw new InvalidOperationException($"NVIDIA AFX runtime archive download failed: {ex.Message}", ex);
        }
        // Verified and moved to destinationPath: the cache is spent.
        ResumablePartTransfer.DeleteCache(componentStore.RootDirectory, cacheDirectory);
    }

    private static async Task VerifyArchiveAsync(
        string archivePath,
        string expectedSha256,
        long expectedBytes,
        CancellationToken cancellationToken)
    {
        var fileInfo = new FileInfo(archivePath);
        if (expectedBytes > 0 && fileInfo.Length != expectedBytes)
        {
            throw new ComponentPackageIntegrityException($"NVIDIA AFX runtime archive size mismatch. Expected {expectedBytes}, got {fileInfo.Length}.");
        }

        await using FileStream stream = File.OpenRead(archivePath);
        string actualHash = Convert.ToHexString(await SHA256.HashDataAsync(stream, cancellationToken).ConfigureAwait(false)).ToLowerInvariant();
        if (!string.Equals(actualHash, expectedSha256, StringComparison.OrdinalIgnoreCase))
        {
            throw new ComponentPackageIntegrityException("NVIDIA AFX runtime archive checksum verification failed.");
        }
    }

    private static async Task<string> ExtractAtomicallyAsync(
        string componentDirectory,
        string archivePath,
        CancellationToken cancellationToken)
    {
        string parent = Path.GetDirectoryName(componentDirectory) ?? componentDirectory;
        string staging = Path.Join(parent, $"{Path.GetFileName(componentDirectory)}{StagingSuffix}");
        if (Directory.Exists(staging))
        {
            Directory.Delete(staging, recursive: true);
        }

        Directory.CreateDirectory(staging);
        await Task.Run(() => ZipFile.ExtractToDirectory(archivePath, staging, overwriteFiles: true), cancellationToken).ConfigureAwait(false);

        if (Directory.Exists(componentDirectory))
        {
            Directory.Delete(componentDirectory, recursive: true);
        }

        Directory.Move(staging, componentDirectory);
        return componentDirectory;
    }
}
