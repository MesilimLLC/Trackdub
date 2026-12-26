using System.Diagnostics;
using System.IO.Compression;
using System.Net.Http;
using System.Runtime.InteropServices;
using System.Security.Cryptography;

namespace Trackdub.Media.Process;

/// <summary>
/// A resolved ffmpeg download target. <see cref="Sha256"/> is <c>null</c> when the
/// source is a mutable/rolling release (e.g. a "latest" tag that gets republished with
/// new assets over time) — there is no fixed content to publish a hash for ahead of time.
/// <see cref="FfmpegAutoDownloader"/> falls back to trust-on-first-use for those: the
/// first download's hash is persisted and compared against on any later re-download,
/// which doesn't authenticate the first download but does catch a rolling release
/// silently changing underneath an already-trusted install. A non-null value means the
/// source is an immutable, versioned release with a real hash checked every time.
/// </summary>
internal sealed record FfmpegDownloadPackage(
    string VersionTag,
    string AssetFileName,
    string DownloadUrl,
    string? Sha256);

internal sealed class FfmpegAutoDownloader : IFfmpegAutoDownloader
{
    private const string ToolsDirectoryName = "tools";
    private const string FfmpegDirectoryName = "ffmpeg";
    private const string ExtractedPayloadDirectoryName = "payload";
    private const string ToolCacheRootEnvironmentVariable = "TRACKDUB_TOOL_CACHE_ROOT";
    private const string CacheRootEnvironmentVariable = "TRACKDUB_CACHE_ROOT";
    private const int BufferSize = 65536;

    private static readonly Lock SyncRoot = new();
    private static readonly HttpClient SharedHttpClient = CreateHttpClient();

    // Windows x64: GyanD (gyan.dev), an immutable-per-version distributor (100+ retained
    // releases going back to 2025-10, no observed pruning, unlike BtbN's dated
    // autobuild-* tags — see #23). "essentials_build" is a real GPLv3 build with
    // libx264 present (verified directly: extracted the binary, ran `-encoders`, saw
    // libx264/libx264rgb; `-version` reports --enable-gpl --enable-version3
    // --enable-libx264 — see #24). Hash computed by downloading the exact asset and
    // running sha256sum; GyanD doesn't publish its own checksums.
    private static readonly FfmpegDownloadPackage DefaultX64Package = new(
        "gyan-8.1.2-win64-gpl-essentials",
        "ffmpeg-8.1.2-essentials_build.zip",
        "https://github.com/GyanD/codexffmpeg/releases/download/8.1.2/ffmpeg-8.1.2-essentials_build.zip",
        "db580001caa24ac104c8cb856cd113a87b0a443f7bdf47d8c12b1d740584a2ec");

    // GyanD doesn't publish arm64/Linux builds. BtbN's literal "latest" tag (not a dated
    // autobuild-* tag) is their continuously-republished current-pointer — confirmed live,
    // never observed to 404, unlike the dated tags this used to pin to. Sha256 is
    // intentionally null: there's no fixed asset to hash against a moving target (see
    // FfmpegDownloadPackage's doc comment). "gpl-shared" (not "lgpl-shared") so libx264
    // is present here too — see #24.
    private static readonly FfmpegDownloadPackage DefaultArm64Package = new(
        "btbn-latest-winarm64-gpl-shared",
        "ffmpeg-master-latest-winarm64-gpl-shared.zip",
        "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-winarm64-gpl-shared.zip",
        null);

    private static readonly FfmpegDownloadPackage ExplicitLinuxX64Package = new(
        "explicit-ffmpeg-linux64-gpl-shared-latest",
        "ffmpeg-master-latest-linux64-gpl-shared.tar.xz",
        "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl-shared.tar.xz",
        null);
    private static readonly FfmpegDownloadPackage ExplicitLinuxArm64Package = new(
        "explicit-ffmpeg-linuxarm64-gpl-shared-latest",
        "ffmpeg-master-latest-linuxarm64-gpl-shared.tar.xz",
        "https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linuxarm64-gpl-shared.tar.xz",
        null);

    // macOS explicit install: evermeet.cx removed its getrelease endpoints (both return
    // HTTP 410 today) and never shipped Apple Silicon binaries, so the in-app installer
    // was broken on every Mac. martin-riedl.de publishes static, signed macOS builds for
    // both architectures with vendor SHA-256 sidecars; its release channel is immutable
    // per version and retains old releases (7.1.1 and later are still listed). Each hash
    // below is the vendor-published sidecar value, re-verified by downloading the exact
    // archive and running sha256sum; the arm64 zips were also confirmed to contain native
    // ARM64 Mach-O binaries (cputype 0x0100000C), not Intel slices. Builds are GPL with
    // libx264/libx265 present (versions.txt: --enable-gpl --enable-libx264 --enable-libx265),
    // matching the GyanD/BtbN GPL choice on the other platforms. Note the vendor
    // discontinues macOS Intel builds across 2026-2027; the amd64 pin below covers
    // existing Intel Macs until then.
    private static readonly FfmpegDownloadPackage ExplicitMacOsArm64FfmpegPackage = new(
        "martin-riedl-9.1-macos-arm64-ffmpeg",
        "ffmpeg.zip",
        "https://ffmpeg.martin-riedl.de/download/macos/arm64/1795207104_9.1/ffmpeg.zip",
        "1f66e9a690a7f1c9e60b012379f8869c11818d1797f45b21dbb2f2564ba61ae1");

    private static readonly FfmpegDownloadPackage ExplicitMacOsArm64FfprobePackage = new(
        "martin-riedl-9.1-macos-arm64-ffprobe",
        "ffprobe.zip",
        "https://ffmpeg.martin-riedl.de/download/macos/arm64/1795207104_9.1/ffprobe.zip",
        "6ef2df5f575042923a28537ab37adf936f28bf3e7b85de23a1447ed447ec1dbd");

    private static readonly FfmpegDownloadPackage ExplicitMacOsX64FfmpegPackage = new(
        "martin-riedl-9.1-macos-amd64-ffmpeg",
        "ffmpeg.zip",
        "https://ffmpeg.martin-riedl.de/download/macos/amd64/1795212433_9.1/ffmpeg.zip",
        "35b3d82cccc2c1d644d49d15f5e57eb913a08ef68f798042c90eecec62c51f1e");

    private static readonly FfmpegDownloadPackage ExplicitMacOsX64FfprobePackage = new(
        "martin-riedl-9.1-macos-amd64-ffprobe",
        "ffprobe.zip",
        "https://ffmpeg.martin-riedl.de/download/macos/amd64/1795212433_9.1/ffprobe.zip",
        "41ca7b7cba7992e33f1da3f1bf54db8ec103a4d387b1bfac3162062e8b1074ad");

    internal static FfmpegDownloadPackage DefaultPackage => GetDefaultPackage(RuntimeInformation.OSArchitecture);

    internal static readonly FfmpegAutoDownloader Shared = new();

    private readonly string installRootBase;
    private readonly bool installRootBaseIsToolCacheRoot;
    private readonly HttpClient httpClient;
    private readonly FfmpegDownloadPackage package;
    private readonly bool packageWasSupplied;

    public FfmpegAutoDownloader(
        string? localAppDataRoot = null,
        HttpClient? httpClient = null,
        FfmpegDownloadPackage? package = null)
    {
        if (!string.IsNullOrWhiteSpace(localAppDataRoot))
        {
            installRootBase = NormalizePath(localAppDataRoot);
            installRootBaseIsToolCacheRoot = false;
        }
        else if (!string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable(ToolCacheRootEnvironmentVariable)))
        {
            installRootBase = NormalizePath(Environment.GetEnvironmentVariable(ToolCacheRootEnvironmentVariable)!);
            installRootBaseIsToolCacheRoot = true;
        }
        else if (!string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable(CacheRootEnvironmentVariable)))
        {
            installRootBase = Path.Join(
                NormalizePath(Environment.GetEnvironmentVariable(CacheRootEnvironmentVariable)!),
                ToolsDirectoryName);
            installRootBaseIsToolCacheRoot = true;
        }
        else
        {
            string localAppDataRootFallback = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
            installRootBase = string.IsNullOrWhiteSpace(localAppDataRootFallback)
                ? AppContext.BaseDirectory
                : localAppDataRootFallback;
            installRootBaseIsToolCacheRoot = false;
        }

        this.httpClient = httpClient ?? SharedHttpClient;
        this.package = package ?? DefaultPackage;
        packageWasSupplied = package is not null;
    }

    public string? TryEnsureExecutable(IReadOnlyList<string> fallbacks)
    {
        if (!OperatingSystem.IsWindows() && !packageWasSupplied)
        {
            return null;
        }

        string installRoot = GetInstallRoot();
        string payloadRoot = Path.Join(installRoot, ExtractedPayloadDirectoryName);

        lock (SyncRoot)
        {
            string? existing = FindExecutable(payloadRoot, fallbacks);
            if (!string.IsNullOrWhiteSpace(existing))
            {
                return existing;
            }

            Directory.CreateDirectory(installRoot);

            string tempArchivePath = Path.Join(installRoot, $"{package.AssetFileName}.{Guid.NewGuid():N}.tmp");
            string tempExtractDirectory = Path.Join(installRoot, $"extract-{Guid.NewGuid():N}");

            try
            {
                DownloadArchive(tempArchivePath);
                string? tofuHash = VerifyArchiveHash(tempArchivePath, package.Sha256, package.AssetFileName, installRoot);

                Directory.CreateDirectory(tempExtractDirectory);
                ZipFile.ExtractToDirectory(tempArchivePath, tempExtractDirectory);

                if (Directory.Exists(payloadRoot))
                {
                    Directory.Delete(payloadRoot, recursive: true);
                }

                Directory.Move(tempExtractDirectory, payloadRoot);

                string? downloaded = FindExecutable(payloadRoot, fallbacks);
                if (!string.IsNullOrWhiteSpace(downloaded))
                {
                    // Only now — a working executable was actually located — is this
                    // download considered a fully successful install. Persisting any
                    // earlier (e.g. right after Directory.Move) would record a TOFU
                    // baseline for an archive that extracted but didn't contain what
                    // this call needed, reproducing the exact premature-write failure
                    // mode already fixed for extraction errors, just one step later.
                    PersistTofuBaselineIfNeeded(installRoot, tofuHash);
                    return downloaded;
                }

                throw new InvalidOperationException(
                    $"Downloaded FFmpeg package '{package.AssetFileName}', but could not locate {string.Join(" or ", fallbacks)} in '{payloadRoot}'.");
            }
            catch
            {
                DeleteDirectoryIfExists(tempExtractDirectory);
                throw;
            }
            finally
            {
                DeleteFileIfExists(tempArchivePath);
            }
        }
    }

    internal async Task<bool> InstallExplicitAsync(CancellationToken ct)
    {
        if (OperatingSystem.IsWindows())
        {
            string? result = TryEnsureExecutable(GetPlatformExecutableNames("ffmpeg"));
            return result is not null;
        }

        string installRoot = GetInstallRoot();
        string payloadRoot = Path.Join(installRoot, ExtractedPayloadDirectoryName);

        if (FindExecutable(payloadRoot, GetPlatformExecutableNames("ffmpeg")) is not null &&
            FindExecutable(payloadRoot, GetPlatformExecutableNames("ffprobe")) is not null)
        {
            return true;
        }

        Directory.CreateDirectory(installRoot);

        if (OperatingSystem.IsLinux())
        {
            return await InstallExplicitOnLinuxAsync(installRoot, payloadRoot, ct).ConfigureAwait(false);
        }

        if (OperatingSystem.IsMacOS())
        {
            return await InstallExplicitOnMacOSAsync(installRoot, payloadRoot, ct).ConfigureAwait(false);
        }

        return false;
    }

    private async Task<bool> InstallExplicitOnLinuxAsync(string installRoot, string payloadRoot, CancellationToken ct)
    {
        FfmpegDownloadPackage linuxPackage = RuntimeInformation.OSArchitecture is Architecture.Arm64
            ? ExplicitLinuxArm64Package
            : ExplicitLinuxX64Package;

        string tempArchivePath = Path.Join(installRoot, $"{linuxPackage.AssetFileName}.{Guid.NewGuid():N}.tmp");
        string tempExtractDirectory = Path.Join(installRoot, $"extract-{Guid.NewGuid():N}");

        try
        {
            using var request = new HttpRequestMessage(HttpMethod.Get, linuxPackage.DownloadUrl);
            using HttpResponseMessage response = await httpClient.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, ct)
                .ConfigureAwait(false);
            response.EnsureSuccessStatusCode();

            using Stream networkStream = await response.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
            using (var fileStream = new FileStream(tempArchivePath, FileMode.CreateNew, FileAccess.Write, FileShare.None, BufferSize))
            {
                await networkStream.CopyToAsync(fileStream, ct).ConfigureAwait(false);
                await fileStream.FlushAsync(ct).ConfigureAwait(false);
            }

            // TOFU today (linuxPackage.Sha256 is null — see FfmpegDownloadPackage's doc
            // comment, both Linux packages track BtbN's "latest" tag). Passing
            // linuxPackage's own identity (not this.package, which on Linux is whatever
            // Windows-arch default GetDefaultPackage resolved to and has nothing to do
            // with what's actually being downloaded here) keeps the TOFU cache file and
            // log message tied to the archive actually being verified.
            string? tofuHash = VerifyArchiveHash(tempArchivePath, linuxPackage.Sha256, linuxPackage.AssetFileName, installRoot);

            Directory.CreateDirectory(tempExtractDirectory);

            using var tar = new System.Diagnostics.Process
            {
                StartInfo = new System.Diagnostics.ProcessStartInfo
                {
                    FileName = "tar",
                    ArgumentList = { "-xf", tempArchivePath, "-C", tempExtractDirectory },
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardError = true,
                }
            };
            tar.Start();
            await tar.WaitForExitAsync(ct).ConfigureAwait(false);

            if (tar.ExitCode != 0)
            {
                string stderr = await tar.StandardError.ReadToEndAsync(ct).ConfigureAwait(false);
                throw new InvalidOperationException(
                    $"tar extraction failed (exit {tar.ExitCode}): {stderr}");
            }

            if (Directory.Exists(payloadRoot))
            {
                Directory.Delete(payloadRoot, recursive: true);
            }

            Directory.Move(tempExtractDirectory, payloadRoot);

            SetUnixExecutableBits(payloadRoot);

            bool found = FindExecutable(payloadRoot, GetPlatformExecutableNames("ffmpeg")) is not null;
            if (found)
            {
                // Same reasoning as the Windows path: only persist once a working
                // executable was actually located in the extracted payload, not right
                // after the archive extracted — an archive that extracts cleanly but
                // doesn't contain ffmpeg would otherwise poison the TOFU baseline for
                // content that was never actually installed.
                PersistTofuBaselineIfNeeded(installRoot, tofuHash);
            }

            return found;
        }
        catch (OperationCanceledException)
        {
            DeleteDirectoryIfExists(tempExtractDirectory);
            throw;
        }
        catch
        {
            DeleteDirectoryIfExists(tempExtractDirectory);
            return false;
        }
        finally
        {
            DeleteFileIfExists(tempArchivePath);
        }
    }

    private async Task<bool> InstallExplicitOnMacOSAsync(string installRoot, string payloadRoot, CancellationToken ct)
    {
        (FfmpegDownloadPackage ffmpegPackage, FfmpegDownloadPackage ffprobePackage) =
            GetExplicitMacOsPackages(RuntimeInformation.OSArchitecture);

        string tempDir = Path.Join(installRoot, $"extract-{Guid.NewGuid():N}");
        string ffmpegZipPath = Path.Join(installRoot, $"{ffmpegPackage.AssetFileName}.{Guid.NewGuid():N}.tmp");
        string ffprobeZipPath = Path.Join(installRoot, $"{ffprobePackage.AssetFileName}.{Guid.NewGuid():N}.tmp");

        try
        {
            Directory.CreateDirectory(tempDir);

            await DownloadToFileAsync(ffmpegPackage.DownloadUrl, ffmpegZipPath, ct).ConfigureAwait(false);
            // Both macOS packages carry vendor-pinned SHA-256 values, so this verifies
            // and returns null — no TOFU baseline to persist (the two archives would
            // also collide on a single archive.sha256 in the shared install root).
            _ = VerifyArchiveHash(ffmpegZipPath, ffmpegPackage.Sha256, ffmpegPackage.AssetFileName, installRoot);
            ZipFile.ExtractToDirectory(ffmpegZipPath, tempDir);

            await DownloadToFileAsync(ffprobePackage.DownloadUrl, ffprobeZipPath, ct).ConfigureAwait(false);
            _ = VerifyArchiveHash(ffprobeZipPath, ffprobePackage.Sha256, ffprobePackage.AssetFileName, installRoot);
            ZipFile.ExtractToDirectory(ffprobeZipPath, tempDir);

            if (Directory.Exists(payloadRoot))
            {
                Directory.Delete(payloadRoot, recursive: true);
            }

            Directory.Move(tempDir, payloadRoot);

            SetUnixExecutableBits(payloadRoot);

            // InstallExplicitAsync only skips a re-install when both tools are present,
            // so success here must mean both actually landed in the payload.
            return FindExecutable(payloadRoot, GetPlatformExecutableNames("ffmpeg")) is not null
                && FindExecutable(payloadRoot, GetPlatformExecutableNames("ffprobe")) is not null;
        }
        catch (OperationCanceledException)
        {
            DeleteDirectoryIfExists(tempDir);
            throw;
        }
        catch
        {
            DeleteDirectoryIfExists(tempDir);
            return false;
        }
        finally
        {
            DeleteFileIfExists(ffmpegZipPath);
            DeleteFileIfExists(ffprobeZipPath);
        }
    }

    private async Task DownloadToFileAsync(string url, string destinationPath, CancellationToken ct)
    {
        using var request = new HttpRequestMessage(HttpMethod.Get, url);
        using HttpResponseMessage response = await httpClient.SendAsync(request, HttpCompletionOption.ResponseHeadersRead, ct)
            .ConfigureAwait(false);
        response.EnsureSuccessStatusCode();

        using Stream networkStream = await response.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        using var fileStream = new FileStream(destinationPath, FileMode.CreateNew, FileAccess.Write, FileShare.None, BufferSize);
        await networkStream.CopyToAsync(fileStream, ct).ConfigureAwait(false);
        await fileStream.FlushAsync(ct).ConfigureAwait(false);
    }

    string? IFfmpegAutoDownloader.TryResolveInstallRoot()
    {
        string payloadRoot = Path.Join(GetInstallRoot(), ExtractedPayloadDirectoryName);
        return Directory.Exists(payloadRoot) ? payloadRoot : null;
    }

    internal string GetInstallRoot() =>
        installRootBaseIsToolCacheRoot
            ? Path.Join(installRootBase, FfmpegDirectoryName, package.VersionTag)
            : Path.Join(installRootBase, "Trackdub", ToolsDirectoryName, FfmpegDirectoryName, package.VersionTag);

    private void DownloadArchive(string destinationPath)
    {
        using var request = new HttpRequestMessage(HttpMethod.Get, package.DownloadUrl);
        using HttpResponseMessage response = httpClient.Send(request, HttpCompletionOption.ResponseHeadersRead);
        response.EnsureSuccessStatusCode();

        using Stream networkStream = response.Content.ReadAsStream();
        using var fileStream = new FileStream(destinationPath, FileMode.CreateNew, FileAccess.Write, FileShare.None, BufferSize);
        networkStream.CopyTo(fileStream);
    }

    /// <summary>
    /// Verifies <paramref name="archivePath"/> against <paramref name="expectedSha256"/>
    /// (an immutable, versioned release) or, if that's <c>null</c> (a rolling release —
    /// see <see cref="FfmpegDownloadPackage"/>'s doc comment), against a previously
    /// recorded first-seen hash for <paramref name="installRoot"/>, if one exists.
    /// <paramref name="assetFileName"/> and <paramref name="installRoot"/> must identify
    /// the actual package being verified — not necessarily <c>this.package</c>, which on
    /// a non-Windows OS is whatever Windows-arch default <see cref="GetDefaultPackage"/>
    /// resolved to and has no relation to what's actually being downloaded.
    /// </summary>
    /// <returns>
    /// The computed hash, if it's a new TOFU baseline that should be persisted once the
    /// install fully succeeds via <see cref="PersistTofuBaselineIfNeeded"/> — or
    /// <c>null</c> if nothing needs persisting (either <paramref name="expectedSha256"/>
    /// was provided and matched, or an existing TOFU record already matched). Never
    /// writes anything itself: persisting a baseline before the archive is actually
    /// extracted and installed would let a failed extraction leave a baseline recorded
    /// for content that was never actually installed.
    /// </returns>
    private static string? VerifyArchiveHash(string archivePath, string? expectedSha256, string assetFileName, string installRoot)
    {
        using var stream = new FileStream(archivePath, FileMode.Open, FileAccess.Read, FileShare.Read, BufferSize);
        string hash = Convert.ToHexString(SHA256.HashData(stream)).ToLowerInvariant();

        if (expectedSha256 is not null)
        {
            if (!string.Equals(hash, expectedSha256, StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidOperationException(
                    $"FFmpeg download hash mismatch. Expected {expectedSha256}, got {hash}.");
            }

            return null;
        }

        string hashPath = Path.Join(installRoot, "archive.sha256");
        if (File.Exists(hashPath))
        {
            string trustedHash = File.ReadAllText(hashPath).Trim();
            if (!string.Equals(hash, trustedHash, StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidOperationException(
                    $"FFmpeg rolling-release hash changed. Expected {trustedHash}, got {hash}.");
            }

            return null;
        }

        Console.Error.WriteLine(
            $"FFmpeg package '{assetFileName}' has no published hash; recording first-seen hash (TOFU) once install succeeds: {hash}.");
        return hash;
    }

    /// <summary>
    /// Persists <paramref name="hashToPersist"/> (from <see cref="VerifyArchiveHash"/>) as
    /// the new TOFU baseline for <paramref name="installRoot"/>, if non-null. Must only be
    /// called after the archive has been fully extracted and installed — see
    /// <see cref="VerifyArchiveHash"/>'s doc comment for why.
    /// </summary>
    private static void PersistTofuBaselineIfNeeded(string installRoot, string? hashToPersist)
    {
        if (hashToPersist is null)
        {
            return;
        }

        string hashPath = Path.Join(installRoot, "archive.sha256");
        string temporaryHashPath = $"{hashPath}.{Guid.NewGuid():N}.tmp";
        File.WriteAllText(temporaryHashPath, hashToPersist + Environment.NewLine);
        try
        {
            File.Move(temporaryHashPath, hashPath);
        }
        catch (IOException)
        {
            // Lost a benign race with a concurrent install of the same package (the
            // explicit/Linux install path runs outside SyncRoot's lock). Whichever write
            // landed first is authoritative; if its content actually differs from what we
            // computed, the next VerifyArchiveHash call catches that as a real mismatch
            // rather than us silently overwriting a possibly-legitimate concurrent baseline.
            DeleteFileIfExists(temporaryHashPath);
            if (!File.Exists(hashPath))
            {
                throw;
            }
        }
    }

    internal static string? FindExecutable(string root, IReadOnlyList<string> fallbacks)
    {
        if (!Directory.Exists(root))
        {
            return null;
        }

        foreach (string fallback in fallbacks)
        {
            try
            {
                string? candidate = Directory.EnumerateFiles(root, fallback, SearchOption.AllDirectories).FirstOrDefault();
                if (!string.IsNullOrWhiteSpace(candidate))
                {
                    return candidate;
                }
            }
            catch (UnauthorizedAccessException)
            {
            }
            catch (DirectoryNotFoundException)
            {
            }
            catch (IOException)
            {
            }
        }

        return null;
    }

    private static void SetUnixExecutableBits(string payloadRoot)
    {
        if (!OperatingSystem.IsLinux() && !OperatingSystem.IsMacOS())
        {
            return;
        }

        try
        {
            foreach (string file in Directory.EnumerateFiles(payloadRoot, "*", SearchOption.AllDirectories))
            {
                string fileName = Path.GetFileName(file);
                if (string.Equals(fileName, "ffmpeg", StringComparison.Ordinal) ||
                    string.Equals(fileName, "ffprobe", StringComparison.Ordinal))
                {
                    try
                    {
                        File.SetUnixFileMode(file,
                            UnixFileMode.UserExecute | UnixFileMode.GroupExecute | UnixFileMode.OtherExecute |
                            UnixFileMode.UserRead | UnixFileMode.GroupRead | UnixFileMode.OtherRead);
                    }
                    catch (PlatformNotSupportedException) { }
                    catch (UnauthorizedAccessException) { }
                    catch (IOException) { }
                }
            }
        }
        catch (IOException) { }
        catch (UnauthorizedAccessException) { }
    }

    private static HttpClient CreateHttpClient()
    {
        HttpClient client = new();
        client.DefaultRequestHeaders.UserAgent.ParseAdd("Trackdub/1.0");
        return client;
    }

    internal static FfmpegDownloadPackage GetDefaultPackage(Architecture architecture) =>
        architecture is Architecture.Arm64
            ? DefaultArm64Package
            : DefaultX64Package;

    internal static (FfmpegDownloadPackage Ffmpeg, FfmpegDownloadPackage FFprobe) GetExplicitMacOsPackages(Architecture architecture) =>
        architecture is Architecture.Arm64
            ? (ExplicitMacOsArm64FfmpegPackage, ExplicitMacOsArm64FfprobePackage)
            : (ExplicitMacOsX64FfmpegPackage, ExplicitMacOsX64FfprobePackage);

    private static string NormalizePath(string path) =>
        Path.GetFullPath(Environment.ExpandEnvironmentVariables(path));

    internal static IReadOnlyList<string> GetPlatformExecutableNames(string baseName) =>
        OperatingSystem.IsWindows()
            ? [$"{baseName}.exe", baseName]
            : [baseName];

    private static void DeleteFileIfExists(string path)
    {
        try
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }

    private static void DeleteDirectoryIfExists(string path)
    {
        try
        {
            if (Directory.Exists(path))
            {
                Directory.Delete(path, recursive: true);
            }
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }
}
