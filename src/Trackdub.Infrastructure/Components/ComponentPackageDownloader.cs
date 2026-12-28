using System.Formats.Tar;
using System.IO.Compression;
using System.Security.Cryptography;
using System.Text.Json;
using Trackdub.Contracts;
using Trackdub.Domain;
namespace Trackdub.Infrastructure.Components;
/// <summary>Sidecar written next to an installed variant-archive component.</summary>
public sealed record ComponentPackageSidecar(
    string ComponentId,
    string RuntimeVersion,
    IReadOnlyList<ComponentPackageSidecarEntry> Packages);
public sealed record ComponentPackageSidecarEntry(string PackageId, string Sha256);
public sealed class ComponentPackageDownloader(
    ComponentStore componentStore,
    HttpClient httpClient,
    IApplicationLogger logger,
    IComponentPackageAuthorizer? authorizer = null,
    TimeProvider? timeProvider = null,
    Func<TimeSpan, CancellationToken, Task>? delay = null)
{
    private readonly ResumablePartTransfer transfer = new(
        httpClient,
        authorizer ?? new PublicUrlComponentPackageAuthorizer(),
        logger,
        timeProvider,
        delay);

    public const string SidecarFileName = "component-package.json";
    private const string TempSuffix = ".downloading";
    private const string StagingSuffix = ".staging";
    public async Task<string> DownloadAndInstallAsync(
        ComponentPackageSpec spec,
        IReadOnlyList<ComponentPackageFile> packages,
        IProgress<double>? progress,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(spec);
        ArgumentNullException.ThrowIfNull(packages);
        if (packages.Count == 0)
        {
            throw new InvalidOperationException("No component packages were resolved for installation.");
        }
        foreach (ComponentPackageFile package in packages)
        {
            if (!ComponentPackageGates.IsDownloadable(package))
            {
                throw new InvalidOperationException(ComponentPackageGates.DescribeBlocker(package));
            }
        }
        string componentDirectory = componentStore.GetComponentDirectory(spec.ComponentId);
        string parent = Path.GetDirectoryName(componentDirectory) ?? componentDirectory;
        string staging = Path.Join(parent, $"{Path.GetFileName(componentDirectory)}{StagingSuffix}");
        string tempDirectory = Path.Join(parent, $"{Path.GetFileName(componentDirectory)}{TempSuffix}");
        bool keepResumeCache = false;
        try
        {
            ResetDirectory(staging);
            ResetDirectory(tempDirectory);
            long totalBytes = packages.Sum(static p => p.SizeBytes);
            long completedBytes = 0;
            foreach (ComponentPackageFile package in packages)
            {
                string archivePath = Path.Join(tempDirectory, $"{package.PackageId}{(package.IsTarGzip ? ".tar.gz" : ".zip")}");
                try
                {
                    await DownloadArchiveAsync(spec, package, archivePath, completedBytes, totalBytes, progress, cancellationToken)
                        .ConfigureAwait(false);
                }
                catch
                {
                    keepResumeCache = true;
                    throw;
                }

                await ExtractAsync(package, archivePath, staging, cancellationToken).ConfigureAwait(false);
                File.Delete(archivePath);
                completedBytes += package.SizeBytes;
            }
            VerifyRequiredPaths(spec, staging);
            await WriteSidecarAsync(spec, packages, staging, cancellationToken).ConfigureAwait(false);
            if (Directory.Exists(componentDirectory))
            {
                Directory.Delete(componentDirectory, recursive: true);
            }
            Directory.Move(staging, componentDirectory);
            componentStore.MarkInstalled(spec.ComponentId);
            DeletePackageCaches(spec, packages);

            progress?.Report(1.0);
            logger.LogInformation($"Component '{spec.ComponentId}' installed at '{componentDirectory}'.");
            return componentDirectory;
        }
        catch
        {
            TryDeleteDirectory(staging);
            if (!keepResumeCache && !cancellationToken.IsCancellationRequested)
            {
                DeletePackageCaches(spec, packages);
            }

            throw;
        }
        finally
        {
            TryDeleteDirectory(tempDirectory);
        }
    }
    /// <summary>
    /// Extracts into <paramref name="destination"/>. Both extractors refuse entries that resolve outside
    /// it (zip throws <see cref="IOException"/>; tar also refuses links whose target leaves it), and tar
    /// keeps the symbolic links Linux shared libraries use for their version names.
    /// </summary>
    private static async Task ExtractAsync(
        ComponentPackageFile package,
        string archivePath,
        string destination,
        CancellationToken cancellationToken)
    {
        if (!package.IsTarGzip)
        {
            await Task.Run(() => ZipFile.ExtractToDirectory(archivePath, destination, overwriteFiles: true), cancellationToken)
                .ConfigureAwait(false);
            return;
        }

        await using FileStream file = File.OpenRead(archivePath);
        await using var gzip = new GZipStream(file, CompressionMode.Decompress);
        await TarFile.ExtractToDirectoryAsync(gzip, destination, overwriteFiles: true, cancellationToken).ConfigureAwait(false);
    }

    /// <summary>Reads the sidecar of an installed component directory; null when absent or unreadable.</summary>
    public static ComponentPackageSidecar? TryReadSidecar(string componentDirectory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(componentDirectory);
        string path = Path.Join(componentDirectory, SidecarFileName);
        try
        {
            return File.Exists(path)
                ? JsonSerializer.Deserialize(File.ReadAllText(path), InfrastructureSerializationContext.Default.ComponentPackageSidecar)
                : null;
        }
        catch (Exception ex) when (ex is IOException or JsonException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    /// <summary>
    /// Fetches the package through the resumable cache. A size overrun or checksum mismatch discards
    /// the cache; network and authorization failures keep it so the next attempt resumes.
    /// </summary>
    private async Task DownloadArchiveAsync(
        ComponentPackageSpec spec,
        ComponentPackageFile package,
        string destinationPath,
        long completedBytes,
        long totalBytes,
        IProgress<double>? progress,
        CancellationToken cancellationToken)
    {
        PartTransferRequest request = CreateTransferRequest(spec, package);
        string cacheDirectory = ResumablePartTransfer.GetCacheDirectory(componentStore.RootDirectory, request);
        try
        {
            await transfer.DownloadAsync(
                request,
                cacheDirectory,
                destinationPath,
                written =>
                {
                    if (totalBytes > 0)
                    {
                        progress?.Report((double)(completedBytes + written) / totalBytes * 0.9d);
                    }
                },
                cancellationToken).ConfigureAwait(false);
        }
        catch (ComponentPackageIntegrityException)
        {
            // Size overrun or size/checksum mismatch: the cached bytes are bad, discard them.
            ResumablePartTransfer.DeleteCache(componentStore.RootDirectory, cacheDirectory);
            throw;
        }
    }

    private static PartTransferRequest CreateTransferRequest(ComponentPackageSpec spec, ComponentPackageFile package) =>
        new(
            spec.ComponentId,
            package.PackageId,
            package.DownloadUrl,
            package.RuntimeVersion,
            package.PartCount,
            package.SizeBytes,
            package.Sha256,
            (path, token) => VerifyArchiveAsync(package, path, token));

    private void DeletePackageCaches(ComponentPackageSpec spec, IReadOnlyList<ComponentPackageFile> packages)
    {
        foreach (ComponentPackageFile package in packages)
        {
            PartTransferRequest request = CreateTransferRequest(spec, package);
            string cacheDirectory = ResumablePartTransfer.GetCacheDirectory(componentStore.RootDirectory, request);
            ResumablePartTransfer.DeleteCache(componentStore.RootDirectory, cacheDirectory);
        }
    }

    private static async Task VerifyArchiveAsync(ComponentPackageFile package, string archivePath, CancellationToken cancellationToken)
    {
        long length = new FileInfo(archivePath).Length;
        if (length != package.SizeBytes)
        {
            throw new ComponentPackageIntegrityException(
                $"Package '{package.PackageId}' size mismatch. Expected {package.SizeBytes}, got {length}.");
        }
        await using FileStream stream = File.OpenRead(archivePath);
        string actual = Convert.ToHexString(await SHA256.HashDataAsync(stream, cancellationToken).ConfigureAwait(false)).ToLowerInvariant();
        if (!string.Equals(actual, package.Sha256, StringComparison.OrdinalIgnoreCase))
        {
            throw new ComponentPackageIntegrityException($"Package '{package.PackageId}' checksum verification failed.");
        }
    }
    private static void VerifyRequiredPaths(ComponentPackageSpec spec, string staging)
    {
        foreach (string relative in spec.RequiredPaths)
        {
            string path = Path.Join(staging, relative);
            if (!File.Exists(path) && !Directory.Exists(path))
            {
                throw new InvalidOperationException(
                    $"Installed component '{spec.ComponentId}' is missing required path '{relative}'.");
            }
        }
    }
    private static async Task WriteSidecarAsync(
        ComponentPackageSpec spec,
        IReadOnlyList<ComponentPackageFile> packages,
        string staging,
        CancellationToken cancellationToken)
    {
        var sidecar = new ComponentPackageSidecar(
            spec.ComponentId,
            packages[0].RuntimeVersion,
            [.. packages.Select(static p => new ComponentPackageSidecarEntry(p.PackageId, p.Sha256.ToLowerInvariant()))]);
        await File.WriteAllTextAsync(
            Path.Join(staging, SidecarFileName),
            JsonSerializer.Serialize(sidecar, InfrastructureSerializationContext.Default.ComponentPackageSidecar),
            cancellationToken).ConfigureAwait(false);
    }
    private static void ResetDirectory(string path)
    {
        if (Directory.Exists(path))
        {
            Directory.Delete(path, recursive: true);
        }
        Directory.CreateDirectory(path);
    }
    private static void TryDeleteDirectory(string path)
    {
        try
        {
            if (Directory.Exists(path))
            {
                Directory.Delete(path, recursive: true);
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // Preserve the original failure; leftovers are reset by the next install.
        }
    }
}
