using System.Diagnostics;
using System.Net.Http;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace Trackdub.Media.Playback;

/// <summary>
/// One-time bootstrap that downloads libmpv into %LocalAppData%\Trackdub\native\{rid}\ when the
/// git-tracked <c>runtime/win-native-deps.manifest.json</c> is present next to the app (same URLs as
/// <c>tools/dev/Fetch-WinNativeDeps.ps1</c>).
/// </summary>
public static class LibMpvWindowsBootstrap
{
    private const int DownloadBufferSize = 65536;
    private static readonly Lock Gate = new();
    private static bool Attempted;

    private static readonly HttpClient HttpClient = CreateHttpClient();

    public static void TryEnsureIfManifestPresent()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }

        lock (Gate)
        {
            if (Attempted)
            {
                return;
            }

            Attempted = true;
        }

        try
        {
            TryEnsureCoreAsync(CancellationToken.None).GetAwaiter().GetResult();
        }
        catch (Exception ex) when (ex is HttpRequestException or IOException or UnauthorizedAccessException or InvalidOperationException)
        {
            // Match LibMpvMacBootstrap: a failed first-run download must leave a
            // trace instead of failing silently.
            Trace.TraceWarning($"LibMpv bootstrap failed: {ex}");
        }
    }

    /// <summary>
    /// Async variant of <see cref="TryEnsureIfManifestPresent"/> for non-blocking bootstrap.
    /// </summary>
    public static async Task TryEnsureIfManifestPresentAsync(CancellationToken cancellationToken)
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }

        lock (Gate)
        {
            if (Attempted)
            {
                return;
            }

            Attempted = true;
        }

        try
        {
            await TryEnsureCoreAsync(cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is HttpRequestException or IOException or UnauthorizedAccessException or InvalidOperationException)
        {
            Trace.TraceWarning($"LibMpv bootstrap failed: {ex}");
        }
    }

    private static async Task TryEnsureCoreAsync(CancellationToken cancellationToken)
    {
        string rid = ResolveWindowsRid();
        string destinationDll = Path.Join(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "Trackdub",
            "native",
            rid,
            "libmpv-2.dll");

        if (File.Exists(destinationDll))
        {
            return;
        }

        WinNativeDepsManifestRoot? manifest = WinNativeDepsManifestLoader.TryLoadFromApplicationDirectory();
        if (manifest is null ||
            string.IsNullOrWhiteSpace(manifest.SevenZipPortableExeUrl) ||
            manifest.Runtimes is null ||
            !manifest.Runtimes.TryGetValue(rid, out WinNativeDepsRuntimeEntry? entry) ||
            string.IsNullOrWhiteSpace(entry.LibmpvDevArchiveUrl))
        {
            return;
        }

        string member = string.IsNullOrWhiteSpace(entry.LibmpvExtractMember)
            ? "libmpv-2.dll"
            : entry.LibmpvExtractMember.Trim();

        string scratch = Path.Join(Path.GetTempPath(), "trackdub-libmpv-" + Guid.NewGuid().ToString("n"));
        Directory.CreateDirectory(scratch);

        try
        {
            string sevenZip = Path.Join(scratch, "7zr.exe");
            string archivePath = Path.Join(scratch, "mpv-dev.7z");
            await DownloadToFileAsync(manifest.SevenZipPortableExeUrl, sevenZip, cancellationToken).ConfigureAwait(false);
            await DownloadToFileAsync(entry.LibmpvDevArchiveUrl, archivePath, cancellationToken).ConfigureAwait(false);

            // Mirror LibMpvMacBootstrap: when the manifest pins a SHA-256 for the
            // archive, verify it before extraction so a replaced or tampered archive
            // is rejected instead of loaded.
            if (!string.IsNullOrWhiteSpace(entry.LibmpvDevArchiveSha256))
            {
                string actualDigest = ComputeSha256(archivePath);
                string expectedDigest = entry.LibmpvDevArchiveSha256.Trim();
                if (!string.Equals(actualDigest, expectedDigest, StringComparison.OrdinalIgnoreCase))
                {
                    throw new InvalidOperationException(
                        $"libmpv archive integrity check failed. Expected SHA256: {expectedDigest}, Actual: {actualDigest}");
                }
            }

            ProcessStartInfo psi = new()
            {
                FileName = sevenZip,
                WorkingDirectory = scratch,
                UseShellExecute = false,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                CreateNoWindow = true,
                ArgumentList = { "x", archivePath, member, "-y" },
            };

            using Process process = Process.Start(psi)
                ?? throw new InvalidOperationException("Failed to start 7zr for libmpv extraction.");

            process.WaitForExit();
            if (process.ExitCode != 0)
            {
                return;
            }

            string extracted = Path.Join(scratch, Path.GetFileName(member));
            if (!File.Exists(extracted))
            {
                return;
            }

            string? destDir = Path.GetDirectoryName(destinationDll);
            if (!string.IsNullOrWhiteSpace(destDir))
            {
                Directory.CreateDirectory(destDir);
            }

            File.Copy(extracted, destinationDll, overwrite: true);
        }
        finally
        {
            try
            {
                Directory.Delete(scratch, recursive: true);
            }
            catch (IOException)
            {
            }
            catch (UnauthorizedAccessException)
            {
            }
        }
    }

    private static string ResolveWindowsRid() =>
        RuntimeInformation.OSArchitecture == Architecture.Arm64 ? "win-arm64" : "win-x64";

    private static async Task DownloadToFileAsync(string uri, string destinationPath, CancellationToken cancellationToken)
    {
        using var request = new HttpRequestMessage(HttpMethod.Get, uri);
        using HttpResponseMessage response = await HttpClient.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, cancellationToken).ConfigureAwait(false);
        response.EnsureSuccessStatusCode();

        using Stream networkStream = await response.Content.ReadAsStreamAsync(cancellationToken).ConfigureAwait(false);
        using var fileStream = new FileStream(
            destinationPath,
            FileMode.Create,
            FileAccess.Write,
            FileShare.None,
            DownloadBufferSize,
            useAsync: true);

        await networkStream.CopyToAsync(fileStream, cancellationToken).ConfigureAwait(false);
    }

    private static void DownloadToFile(string uri, string destinationPath)
    {
        DownloadToFileAsync(uri, destinationPath, CancellationToken.None).GetAwaiter().GetResult();
    }

    private static string ComputeSha256(string filePath)
    {
        using FileStream stream = File.OpenRead(filePath);
        byte[] hash = SHA256.HashData(stream);
        return Convert.ToHexString(hash).ToLowerInvariant();
    }

    private static HttpClient CreateHttpClient()
    {
        HttpClient client = new();
        client.DefaultRequestHeaders.UserAgent.ParseAdd("Trackdub/1.0");
        return client;
    }
}
