using System.IO.Compression;
using System.Security.Cryptography;

namespace Trackdub.Inference.Onnx.Runtime;

/// <summary>
/// Acquires the pinned NVIDIA runtime stack (CUDA runtime libraries, cuDNN, classic TensorRT)
/// into a user-local install root under %LOCALAPPDATA%\Trackdub\nvidia-runtime. Downloads are
/// hash-verified against pinned SHA-256 values and extracted atomically: a group directory either
/// contains the complete DLL set or does not exist. The NVIDIA driver itself is out of scope;
/// it is kernel software the machine owner must install. License acceptance is an explicit argument
/// because these components are proprietary NVIDIA redistributables even though the download URLs
/// are public. Installs of one group are serialized across processes by a lock file beside it.
/// </summary>
public static class WindowsNvidiaRuntimeAcquisition
{
    private const string RedistBase = "https://developer.download.nvidia.com/compute/cuda/redist/";

    private const int ErrorSharingViolation = 32;
    private const int ErrorLockViolation = 33;

    private static readonly TimeSpan LockRetryInterval = TimeSpan.FromMilliseconds(250);

    private static readonly HttpClient Http = CreateHttpClient();

    private static HttpClient CreateHttpClient()
    {
        HttpClient client = new();
        client.Timeout = Timeout.InfiniteTimeSpan;
        return client;
    }

    /// <summary>A pinned downloadable archive: where it comes from and how it is verified.</summary>
    internal sealed class Artifact
    {
        public required string Url { get; init; }
        public required long SizeBytes { get; init; }
        public required string Sha256 { get; init; }
        public string DisplayName => Url[(Url.LastIndexOf('/') + 1)..];
    }

    /// <summary>
    /// A self-describing installable component group: the archives to fetch, where the merged
    /// DLL set lands, which archive folder holds the binaries, and the marker proving completeness.
    /// </summary>
    internal sealed class Group
    {
        public required IReadOnlyList<Artifact> Artifacts { get; init; }
        public required string ArchiveBinaryFolder { get; init; }
        public required string MarkerPattern { get; init; }
        public required string DisplayName { get; init; }
        public required Func<string> TargetDir { get; init; }

        /// <summary>Longest a download may wait on a silent server before it fails.</summary>
        public TimeSpan StallTimeout { get; init; } = TimeSpan.FromSeconds(120);

        /// <summary>Longest an install waits for another process's install of the same group (longer than the slowest pinned archive on a slow link).</summary>
        public TimeSpan LockWaitTimeout { get; init; } = TimeSpan.FromHours(2);

        /// <summary>Opens the install lock file exclusively; replaceable so tests can simulate open failures.</summary>
        public Func<string, FileStream> OpenLock { get; init; } = static lockPath =>
            new(lockPath, FileMode.OpenOrCreate, FileAccess.ReadWrite, FileShare.None, bufferSize: 1, FileOptions.DeleteOnClose);

        public bool IsInstalled => DirectoryContains(TargetDir(), MarkerPattern);
    }

    internal static Group CudaGroup => new()
    {
        DisplayName = "CUDA runtime",
        ArchiveBinaryFolder = "bin/x64",
        MarkerPattern = "cudart64_*.dll",
        TargetDir = () => CudaBinDir,
        Artifacts =
        [
            new Artifact
            {
                Url = RedistBase + "cuda_cudart/windows-x86_64/cuda_cudart-windows-x86_64-13.4.92-archive.zip",
                SizeBytes = 2737397,
                Sha256 = "621a70c4778287b1abf8c27c61b841d797fda2aeff01033374dd19624bcfa249",
            },
            new Artifact
            {
                Url = RedistBase + "cuda_nvrtc/windows-x86_64/cuda_nvrtc-windows-x86_64-13.4.92-archive.zip",
                SizeBytes = 319966721,
                Sha256 = "92e4db6e79550665e1dbdc6cc09c934452a667881f5ed49a51681429874a8f0d",
            },
            new Artifact
            {
                Url = RedistBase + "libcublas/windows-x86_64/libcublas-windows-x86_64-13.8.0.4-archive.zip",
                SizeBytes = 422415931,
                Sha256 = "0974318e9861a61cb9091cf7de8d4c2880e9787fe311cb4bcbd08865663c5f43",
            },
            new Artifact
            {
                Url = RedistBase + "libcufft/windows-x86_64/libcufft-windows-x86_64-12.4.0.43-archive.zip",
                SizeBytes = 159602693,
                Sha256 = "69d0ad8dc3a1be66f01a748a8206d0ceaafa56939474663fbe790dc3e91d2009",
            },
            new Artifact
            {
                Url = RedistBase + "libcurand/windows-x86_64/libcurand-windows-x86_64-10.4.4.72-archive.zip",
                SizeBytes = 56255209,
                Sha256 = "5f15b55cb83938b36a1f01aa9fb32715984e8495c2217081387a0c8ca836ff62",
            },
        ],
    };

    internal static Group CuDnnGroup => new()
    {
        DisplayName = "cuDNN",
        ArchiveBinaryFolder = "bin/x64",
        MarkerPattern = "cudnn64_9.dll",
        TargetDir = () => CuDnnBinDir,
        Artifacts =
        [
            new Artifact
            {
                Url = "https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/windows-x86_64/cudnn-windows-x86_64-9.26.0.51_cuda13-archive.zip",
                SizeBytes = 1279656673,
                Sha256 = "f8610d403685c918e690de5b1ec68da0b4b1358a6be62627591362b7eb811644",
            },
        ],
    };

    internal static Group TensorRtGroup => new()
    {
        DisplayName = "TensorRT",
        // TensorRT ships its runtime DLLs under lib/ rather than bin/ in the Windows zip.
        ArchiveBinaryFolder = "lib",
        MarkerPattern = "nvinfer_10.dll",
        TargetDir = () => TensorRtBinDir,
        Artifacts =
        [
            new Artifact
            {
                Url = "https://developer.download.nvidia.com/compute/machine-learning/tensorrt/10.13.3/zip/TensorRT-10.13.3.9.Windows.win10.cuda-13.0.zip",
                SizeBytes = 1546175955,
                Sha256 = "10ada15b14498e0ec8556cb19433129fd362a8e3debf75db06ccacd8659d9662",
            },
        ],
    };

    public static string InstallRoot { get; } = Path.Join(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "Trackdub",
        "nvidia-runtime");

    /// <summary>Directory holding the merged CUDA runtime DLL set (cudart, cublas, cufft, curand, nvrtc).</summary>
    public static string CudaBinDir => Path.Join(InstallRoot, "cuda", "bin");

    /// <summary>
    /// Directory holding the cuDNN DLL set. The path mimics NVIDIA's bin\&lt;cuda version&gt;\x64
    /// layout segment so discovery's version-pairing heuristics apply unchanged.
    /// </summary>
    public static string CuDnnBinDir => Path.Join(InstallRoot, "cudnn", "bin", "13.4", "x64");

    /// <summary>Directory holding the classic TensorRT 10 runtime DLL set.</summary>
    public static string TensorRtBinDir => Path.Join(InstallRoot, "tensorrt", "bin");

    public static bool IsCudaRuntimeInstalled => CudaGroup.IsInstalled;
    public static bool IsCuDnnInstalled => CuDnnGroup.IsInstalled;
    public static bool IsTensorRtInstalled => TensorRtGroup.IsInstalled;

    /// <summary>Ensures the CUDA runtime library set is installed and returns its directory.</summary>
    public static Task<string> EnsureCudaRuntimeAsync(bool licenseAccepted, CancellationToken cancellationToken = default) =>
        EnsureGroupAsync(CudaGroup, licenseAccepted, progress: null, cancellationToken);

    /// <summary>Ensures cuDNN is installed and returns its directory.</summary>
    public static Task<string> EnsureCuDnnAsync(bool licenseAccepted, CancellationToken cancellationToken = default) =>
        EnsureGroupAsync(CuDnnGroup, licenseAccepted, progress: null, cancellationToken);

    /// <summary>Ensures classic TensorRT 10 is installed and returns its directory.</summary>
    public static Task<string> EnsureTensorRtAsync(bool licenseAccepted, CancellationToken cancellationToken = default) =>
        EnsureGroupAsync(TensorRtGroup, licenseAccepted, progress: null, cancellationToken);

    public static string DescribeMissingComponents()
    {
        var missing = new List<string>();
        foreach (Group group in new[] { CudaGroup, CuDnnGroup, TensorRtGroup })
        {
            if (!group.IsInstalled)
            {
                missing.Add(group.DisplayName);
            }
        }

        return missing.Count == 0
            ? "All NVIDIA runtime components are installed under " + InstallRoot
            : "Missing: " + string.Join(", ", missing);
    }

    internal static async Task<string> EnsureGroupAsync(
        Group group,
        bool licenseAccepted,
        IProgress<string>? progress,
        CancellationToken cancellationToken)
    {
        string targetDir = group.TargetDir();
        if (group.IsInstalled)
        {
            return targetDir;
        }

        if (!licenseAccepted)
        {
            throw LicenseNotAccepted();
        }

        await using FileStream installLock = await AcquireInstallLockAsync(group, progress, cancellationToken)
            .ConfigureAwait(false);
        if (group.IsInstalled)
        {
            return targetDir;
        }

        return await InstallGroupAsync(group, cancellationToken).ConfigureAwait(false);
    }

    private static async Task<string> InstallGroupAsync(Group group, CancellationToken cancellationToken)
    {
        string targetDir = group.TargetDir();
        string staging = targetDir + ".staging-" + Guid.NewGuid().ToString("N")[..8];
        string downloadDir = Path.Join(Path.GetTempPath(), "trackdub-nvidia-dl-" + Guid.NewGuid().ToString("N")[..8]);
        try
        {
            Directory.CreateDirectory(staging);
            Directory.CreateDirectory(downloadDir);
            foreach (Artifact artifact in group.Artifacts)
            {
                string archivePath = await DownloadVerifiedAsync(artifact, group, downloadDir, cancellationToken)
                    .ConfigureAwait(false);
                ExtractBinaries(archivePath, group, staging);
            }

            if (!DirectoryContains(staging, group.MarkerPattern))
            {
                throw new InvalidDataException(
                    $"Extraction completed but {group.MarkerPattern} is absent in {staging}; the archive layout may have changed.");
            }

            if (Directory.Exists(targetDir))
            {
                Directory.Delete(targetDir, recursive: true);
            }

            Directory.Move(staging, targetDir);
            return targetDir;
        }
        finally
        {
            TryDelete(staging);
            TryDelete(downloadDir);
        }
    }

    private static InvalidOperationException LicenseNotAccepted() =>
        new("NVIDIA runtime components are proprietary redistributables. Accept the NVIDIA software "
            + "license terms with `trackdub providers nvidia-runtime install --accept-license` before download. "
            + "The NVIDIA driver itself is not covered by this installer and must be present already.");

    // The lock file is held open exclusively for the whole install and deleted on close, so a
    // crashed installer never leaves a stale lock behind.
    private static async Task<FileStream> AcquireInstallLockAsync(
        Group group,
        IProgress<string>? progress,
        CancellationToken cancellationToken)
    {
        string lockPath = group.TargetDir() + ".install.lock";
        Directory.CreateDirectory(Path.GetDirectoryName(lockPath)!);
        DateTime deadline = DateTime.UtcNow + group.LockWaitTimeout;
        int waits = 0;
        while (true)
        {
            try
            {
                return group.OpenLock(lockPath);
            }
            catch (Exception ex) when (IsLockContention(ex) && DateTime.UtcNow < deadline)
            {
                if (waits++ == 0)
                {
                    progress?.Report($"Waiting for another Trackdub install of {group.DisplayName}…");
                }

                await Task.Delay(LockRetryInterval, cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex) when (IsLockContention(ex))
            {
                throw new IOException(
                    $"Timed out waiting for the {group.DisplayName} install lock at {lockPath}.",
                    ex);
            }
        }
    }

    // A lock file another installer holds, or one still pending deletion after it closed, is the
    // only failure worth waiting on; anything else (disk full, bad path) will not clear by itself.
    private static bool IsLockContention(Exception exception) => exception switch
    {
        UnauthorizedAccessException => true,
        IOException io when OperatingSystem.IsWindows() =>
            (io.HResult & 0xFFFF) is ErrorSharingViolation or ErrorLockViolation,
        // Unix reports flock contention as EWOULDBLOCK, whose errno differs between platforms.
        IOException => true,
        _ => false,
    };

    private static async Task<string> DownloadVerifiedAsync(
        Artifact artifact,
        Group group,
        string downloadDir,
        CancellationToken cancellationToken)
    {
        string archivePath = Path.Join(downloadDir, artifact.DisplayName);
        await using (FileStream output = new(archivePath, FileMode.Create, FileAccess.Write, FileShare.None))
        {
            await DownloadAsync(artifact, output, group.StallTimeout, cancellationToken).ConfigureAwait(false);
        }

        var fileInfo = new FileInfo(archivePath);
        if (fileInfo.Length != artifact.SizeBytes)
        {
            throw new InvalidDataException(
                $"Size mismatch for {artifact.DisplayName}: expected {artifact.SizeBytes}, got {fileInfo.Length}.");
        }

        using FileStream input = new(archivePath, FileMode.Open, FileAccess.Read, FileShare.Read);
        byte[] hash = await SHA256.HashDataAsync(input, cancellationToken).ConfigureAwait(false);
        string hex = Convert.ToHexString(hash).ToLowerInvariant();
        if (!string.Equals(hex, artifact.Sha256, StringComparison.Ordinal))
        {
            throw new InvalidDataException(
                $"SHA-256 mismatch for {artifact.DisplayName}: expected {artifact.Sha256}, got {hex}.");
        }

        return archivePath;
    }

    // The client has no timeout because any overall deadline would abort the multi-gigabyte
    // archives on a slow link, so each wait on the server is bounded here instead.
    private static async Task DownloadAsync(
        Artifact artifact,
        Stream output,
        TimeSpan stallTimeout,
        CancellationToken cancellationToken)
    {
        try
        {
            using CancellationTokenSource headerStall = StartStallTimer(stallTimeout, cancellationToken);
            using HttpResponseMessage response = await Http.GetAsync(
                    artifact.Url,
                    HttpCompletionOption.ResponseHeadersRead,
                    headerStall.Token)
                .ConfigureAwait(false);
            response.EnsureSuccessStatusCode();
            await using Stream content = await response.Content.ReadAsStreamAsync(headerStall.Token)
                .ConfigureAwait(false);
            byte[] buffer = new byte[81920];
            while (true)
            {
                // A canceled source cannot be re-armed, so a timer that fires just as one read
                // completes must not carry over to the next.
                using CancellationTokenSource readStall = StartStallTimer(stallTimeout, cancellationToken);
                int read = await content.ReadAsync(buffer, readStall.Token).ConfigureAwait(false);
                if (read == 0)
                {
                    return;
                }

                await output.WriteAsync(buffer.AsMemory(0, read), cancellationToken).ConfigureAwait(false);
            }
        }
        catch (OperationCanceledException ex) when (!cancellationToken.IsCancellationRequested)
        {
            throw new IOException(
                $"Download of {artifact.DisplayName} stalled: no response for {stallTimeout.TotalSeconds:0.###}s.",
                ex);
        }
    }

    private static CancellationTokenSource StartStallTimer(TimeSpan stallTimeout, CancellationToken cancellationToken)
    {
        var stall = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        stall.CancelAfter(stallTimeout);
        return stall;
    }

    private static void ExtractBinaries(string archivePath, Group group, string targetDir)
    {
        using ZipArchive archive = ZipFile.OpenRead(archivePath);
        string folderSegment = "/" + group.ArchiveBinaryFolder + "/";
        foreach (ZipArchiveEntry entry in archive.Entries)
        {
            if (!entry.FullName.Contains(folderSegment, StringComparison.Ordinal)
                || !entry.Name.EndsWith(".dll", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            string destination = Path.Join(targetDir, entry.Name);
            entry.ExtractToFile(destination, overwrite: true);
        }
    }

    private static bool DirectoryContains(string directory, string pattern)
    {
        try
        {
            return Directory.Exists(directory) && Directory.EnumerateFiles(directory, pattern).Any();
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    private static void TryDelete(string directory)
    {
        try
        {
            if (Directory.Exists(directory))
            {
                Directory.Delete(directory, recursive: true);
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // Staging cleanup is best-effort; a leftover staging directory is inert.
        }
    }
}
