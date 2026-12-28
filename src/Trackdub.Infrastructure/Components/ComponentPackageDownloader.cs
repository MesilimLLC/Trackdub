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
    IApplicationLogger logger)
{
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
        try
        {
            ResetDirectory(staging);
            ResetDirectory(tempDirectory);
            long totalBytes = packages.Sum(static p => p.SizeBytes);
            long completedBytes = 0;
            foreach (ComponentPackageFile package in packages)
            {
                string archivePath = Path.Join(tempDirectory, $"{package.PackageId}{(package.IsTarGzip ? ".tar.gz" : ".zip")}");
                await DownloadArchiveAsync(package, archivePath, completedBytes, totalBytes, progress, cancellationToken).ConfigureAwait(false);
                await VerifyArchiveAsync(package, archivePath, cancellationToken).ConfigureAwait(false);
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
            progress?.Report(1.0);
            logger.LogInformation($"Component '{spec.ComponentId}' installed at '{componentDirectory}'.");
            return componentDirectory;
        }
        catch
        {
            TryDeleteDirectory(staging);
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

    private async Task DownloadArchiveAsync(
        ComponentPackageFile package,
        string destinationPath,
        long completedBytes,
        long totalBytes,
        IProgress<double>? progress,
        CancellationToken cancellationToken)
    {
        await using FileStream output = File.Create(destinationPath);
        byte[] buffer = new byte[65536];
        long written = 0;
        for (int partIndex = 1; partIndex <= package.PartCount; partIndex++)
        {
            string partUrl = package.PartCount == 1 ? package.DownloadUrl : BuildPartUrl(package.DownloadUrl, partIndex);
            using HttpResponseMessage response = await httpClient.GetAsync(
                partUrl, HttpCompletionOption.ResponseHeadersRead, cancellationToken).ConfigureAwait(false);
            response.EnsureSuccessStatusCode();
            await using Stream content = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
            int read;
            while ((read = await content.ReadAsync(buffer.AsMemory(), cancellationToken).ConfigureAwait(false)) > 0)
            {
                if (written + read > package.SizeBytes)
                {
                    throw new InvalidOperationException(
                        $"Package '{package.PackageId}' exceeds the declared size of {package.SizeBytes} bytes.");
                }
                await output.WriteAsync(buffer.AsMemory(0, read), cancellationToken).ConfigureAwait(false);
                written += read;
                if (totalBytes > 0)
                {
                    progress?.Report((double)(completedBytes + written) / totalBytes * 0.9d);
                }
            }
        }
    }
    private static string BuildPartUrl(string url, int partIndex)
    {
        var builder = new UriBuilder(url);
        builder.Path += $".part{partIndex:D3}";
        return builder.Uri.AbsoluteUri;
    }
    private static async Task VerifyArchiveAsync(ComponentPackageFile package, string archivePath, CancellationToken cancellationToken)
    {
        long length = new FileInfo(archivePath).Length;
        if (length != package.SizeBytes)
        {
            throw new InvalidOperationException(
                $"Package '{package.PackageId}' size mismatch. Expected {package.SizeBytes}, got {length}.");
        }
        await using FileStream stream = File.OpenRead(archivePath);
        string actual = Convert.ToHexString(await SHA256.HashDataAsync(stream, cancellationToken).ConfigureAwait(false)).ToLowerInvariant();
        if (!string.Equals(actual, package.Sha256, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidOperationException($"Package '{package.PackageId}' checksum verification failed.");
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
