using System.Globalization;
using System.Runtime.InteropServices;
using Trackdub.Contracts.ApplicationContracts;

namespace Trackdub.Inference.Onnx.Runtime;

/// <summary>
/// Discovers locally installed NVIDIA CUDA runtime and cuDNN binaries for the stock ORT CUDA
/// host. ORT 1.32 delay-loads cudnn64_9.dll and the cublas/cudart family by name through the
/// plain native search order, so a machine-wide install that is not on PATH leaves the CUDA EP
/// dead. Scanning the standard NVIDIA install roots and prepending matches to this process's
/// PATH before the first ORT touch makes a correct installation discoverable without requiring
/// machine-wide environment edits. Version pairing matters: the cuDNN build must match the CUDA
/// toolkit major (bin\13.x with cudart64_13), or EP initialization crashes natively.
/// </summary>
public static class WindowsCudaRuntimeDiscovery
{
    /// <summary>
    /// Prepends discovered CUDA/cuDNN binary directories to the process PATH when the cuDNN the
    /// process would resolve is missing or certainly broken. Returns the directories prepended,
    /// newest/preferred first, or empty when the existing resolution is plausible or no
    /// installation was found.
    /// </summary>
    /// <remarks>
    /// Certainly broken means the cudnn64_9.dll the loader would resolve targets a CUDA major
    /// (the NVIDIA bin\&lt;major.minor&gt;\x64 layout) whose cudart64_&lt;major&gt;.dll exists nowhere
    /// loadable: the pairing can never execute a kernel, because cuDNN 9 loads as a bare shim
    /// and engages the CUDA runtime only when kernels run. Loadability alone cannot see this,
    /// so a loadable-but-mismatched cuDNN earlier on PATH would otherwise suppress discovery
    /// and leave the CUDA EP dead even when a correct pairing is installed. Only certain
    /// breakage is repaired: when the resolved cuDNN's target runtime exists, or its layout
    /// carries no version segment, the system PATH configuration always wins.
    /// </remarks>
    public static IReadOnlyList<string> EnsureCudaRuntimeDiscoverable()
    {
        if (!OperatingSystem.IsWindows())
        {
            return [];
        }

        int? driverCudaMajor = NvidiaDriverCudaVersion.CurrentMajor;
        string? pathCudnn = ResolveCudnnOnSearchPath();
        if (pathCudnn is not null)
        {
            // A resolved file is only trustworthy when it actually loads; a present but
            // unloadable cuDNN (corrupt, wrong bitness) must still allow the repair below.
            // A cuDNN built for a CUDA major above the driver's is certainly broken too, even
            // with its runtime on PATH: that runtime cannot initialize on this driver.
            string? targetMajor = ExtractCudaMajorFromCudnnPath(pathCudnn);
            if (IsCuDnnLoadable() &&
                (targetMajor is null || (CudaRuntimeExists(targetMajor) && !ExceedsDriver(targetMajor, driverCudaMajor))))
            {
                return [];
            }
        }
        else if (IsCuDnnLoadable())
        {
            return [];
        }

        List<string> prepend = FindPreferredPrepend(driverCudaMajor);
        if (prepend.Count == 0)
        {
            return [];
        }

        PrependToPath(prepend);
        return prepend;
    }

    // cuDNN 9 builds target CUDA 11.8 and later; the file name carries no minor, so 11 is the floor.
    private const int MinimumCuDnn9CudaMajor = 11;

    /// <summary>
    /// The pairing this machine's installations support, without mutating anything: the newest
    /// cuDNN build whose CUDA major has an installed toolkit runtime the driver can run, plus
    /// those runtime bins with the paired major first. Toolkits newer than the driver's CUDA
    /// capability are left out, so a side-by-side 12.x and 13.x install pairs on 12.x under a
    /// CUDA 12 driver. Empty when no runnable pairing is found.
    /// </summary>
    internal static List<string> FindPreferredPrepend() => FindPreferredPrepend(NvidiaDriverCudaVersion.CurrentMajor);

    internal static List<string> FindPreferredPrepend(int? driverCudaMajor)
    {
        List<string> cudnnDirs = FindDirectoriesContaining(FindCuDnnRoots(), "cudnn64_9.dll");
        if (cudnnDirs.Count == 0)
        {
            return [];
        }

        List<string> toolkitBins = FilterToolkitBinsForDriver(FindCudaToolkitBins(), driverCudaMajor);
        List<int> runtimeMajors = RunnableRuntimeMajors(toolkitBins, SearchPathDirectories(), driverCudaMajor);
        string? cudnnDir = ChooseCuDnnDirectory(cudnnDirs, runtimeMajors, driverCudaMajor);
        if (cudnnDir is null)
        {
            return [];
        }

        int? pairedMajor = ParseMajor(ExtractCudaMajorFromCudnnPath(cudnnDir));
        var prepend = new List<string> { cudnnDir };
        string tensorRtBin = WindowsNvidiaRuntimeAcquisition.TensorRtBinDir;
        try
        {
            if (Directory.Exists(tensorRtBin) && Directory.EnumerateFiles(tensorRtBin, "nvinfer_10.dll").Any())
            {
                prepend.Add(tensorRtBin);
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
        }

        // OrderByDescending is stable, so bins keep newest-first order within each group.
        prepend.AddRange(toolkitBins.OrderByDescending(bin =>
            pairedMajor is not null && CudaRuntimeMajors(bin).Contains(pairedMajor.Value)));
        return prepend;
    }

    /// <summary>
    /// The CUDA runtime majors a cuDNN build can pair with, newest first: those in the installed
    /// toolkit bins plus those already reachable through the native search path (a runtime
    /// installed outside the standard toolkit roots), capped at the driver's CUDA major. Majors
    /// older than cuDNN 9 supports are left out, so a legacy runtime never pairs with it.
    /// </summary>
    internal static List<int> RunnableRuntimeMajors(
        IEnumerable<string> toolkitBins,
        IEnumerable<string> searchPathDirectories,
        int? driverCudaMajor) =>
        toolkitBins
            .Concat(searchPathDirectories)
            .SelectMany(CudaRuntimeMajors)
            .Where(major => major >= MinimumCuDnn9CudaMajor && (driverCudaMajor is null || major <= driverCudaMajor))
            .Distinct()
            .OrderDescending()
            .ToList();

    /// <summary>Every CUDA major among the cudart64_*.dll files in a directory.</summary>
    internal static IReadOnlyList<int> CudaRuntimeMajors(string directory)
    {
        List<string> files;
        try
        {
            files = Directory.Exists(directory)
                ? Directory.EnumerateFiles(directory, "cudart64_*.dll").ToList()
                : [];
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException)
        {
            return [];
        }

        return files
            .Select(static file => ParseCudartMajor(Path.GetFileNameWithoutExtension(file)))
            .OfType<int>()
            .ToList();
    }

    /// <summary>
    /// Drops toolkit runtime bins with no CUDA runtime that both the driver and cuDNN 9 can use. A
    /// bin holding several cudart majors (12 and 13 side by side) is kept when any of them can run.
    /// The driver cap is skipped when the driver did not answer, and a bin whose majors cannot be
    /// read is kept.
    /// </summary>
    internal static List<string> FilterToolkitBinsForDriver(IEnumerable<string> toolkitBins, int? driverCudaMajor) =>
        toolkitBins
            .Where(bin =>
            {
                IReadOnlyList<int> majors = CudaRuntimeMajors(bin);
                return majors.Count == 0 ||
                    majors.Any(major => major >= MinimumCuDnn9CudaMajor && (driverCudaMajor is null || major <= driverCudaMajor));
            })
            .ToList();

    /// <summary>
    /// Reads the CUDA major from a cudart file name. CUDA 12 and later name it by major alone
    /// (cudart64_12); CUDA 11 and earlier encoded major and minor (cudart64_110, cudart64_102,
    /// and two digits for CUDA 9 and earlier: cudart64_92, cudart64_80).
    /// </summary>
    internal static int? ParseCudartMajor(string fileNameWithoutExtension)
    {
        const string prefix = "cudart64_";
        if (!fileNameWithoutExtension.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
        {
            return null;
        }

        string digits = fileNameWithoutExtension[prefix.Length..];
        if (!int.TryParse(digits, NumberStyles.None, CultureInfo.InvariantCulture, out int value) || value <= 0)
        {
            return null;
        }

        // Two-digit major-only names run 12 to 19; a two-digit value of 20 or more is a pre-CUDA 10
        // major and minor pair.
        return digits.Length >= 3 || value >= 20 ? value / 10 : value;
    }

    private static bool ExceedsDriver(string cudaMajor, int? driverCudaMajor) =>
        driverCudaMajor is int driver &&
        int.TryParse(cudaMajor, NumberStyles.None, CultureInfo.InvariantCulture, out int major) &&
        major > driver;

    internal static string? ResolveCudnnOnSearchPath() => ResolveOnSearchPath("cudnn64_9.dll");

    /// <summary>
    /// The path the native loader would resolve for a bare dll name: application directory
    /// first, then PATH in order. The system directories are reached through PATH like any
    /// other entry; a machine cuDNN installed there carries no version segment, so it is
    /// treated as carrying no pairing information and the system PATH still wins.
    /// </summary>
    internal static string? ResolveOnSearchPath(string fileName)
    {
        foreach (string dir in SearchPathDirectories())
        {
            string candidate = Path.Join(dir, fileName);
            if (File.Exists(candidate))
            {
                return candidate;
            }
        }

        return null;
    }

    private static IEnumerable<string> SearchPathDirectories()
    {
        yield return AppContext.BaseDirectory;
        string path = Environment.GetEnvironmentVariable("PATH") ?? string.Empty;
        foreach (string dir in path.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries))
        {
            yield return dir;
        }
    }

    internal static string? ExtractCudaMajorFromCudnnPath(string cudnnPath)
    {
        // NVIDIA cuDNN 9 CUDA-targeted layout: ...\CUDNN\v9.x\bin\<cuda major.minor>\x64\.
        // The CUDA target segment sits directly under "bin". Layouts without that segment
        // carry no pairing information and yield null.
        string[] segments = cudnnPath.Split(Path.DirectorySeparatorChar);
        for (int i = segments.Length - 1; i > 0; i--)
        {
            if (!string.Equals(segments[i - 1], "bin", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            string segment = segments[i];
            int dot = segment.IndexOf('.', StringComparison.Ordinal);
            if (dot > 0 && long.TryParse(segment.AsSpan(0, dot), out _))
            {
                return segment[..dot];
            }
        }

        return null;
    }

    private static bool CudaRuntimeExists(string major)
    {
        // Only locations the loader can already reach count: toolkit bins that are not yet on
        // PATH become reachable only when discovery prepends them, so treating an off-PATH
        // toolkit bin as "exists" would suppress the repair and leave cudart unloadable.
        string cudartName = $"cudart64_{major}.dll";
        return SearchPathDirectories()
            .Select(dir => Path.Join(dir, cudartName))
            .Any(File.Exists);
    }

    private static bool IsCuDnnLoadable()
    {
        try
        {
            if (!NativeLibrary.TryLoad("cudnn64_9.dll", out nint handle))
            {
                return false;
            }

            NativeLibrary.Free(handle);
            return true;
        }
        catch
        {
            return false;
        }
    }

    private static IEnumerable<string> FindCuDnnRoots()
    {
        string programFiles = Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles);
        string root = Path.Join(programFiles, "NVIDIA", "CUDNN");
        string acquiredRoot = Path.Join(
            WindowsNvidiaRuntimeAcquisition.InstallRoot,
            "cudnn");
        var roots = new List<string>();
        if (Directory.Exists(root))
        {
            roots.Add(root);
        }

        if (Directory.Exists(acquiredRoot))
        {
            roots.Add(acquiredRoot);
        }

        return roots;
    }

    private static List<string> FindDirectoriesContaining(IEnumerable<string> roots, string fileName)
    {
        var directories = new SortedSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach (string root in roots)
        {
            IEnumerable<string> matches;
            try
            {
                matches = Directory.EnumerateFiles(root, fileName, SearchOption.AllDirectories).ToList();
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                continue;
            }

            foreach (string match in matches)
            {
                directories.Add(Path.GetDirectoryName(match)!);
            }
        }

        return directories.ToList();
    }

    private static List<string> FindCudaToolkitBins()
    {
        var bins = new List<string>();
        string acquiredBin = WindowsNvidiaRuntimeAcquisition.CudaBinDir;
        if (ContainsCudaRuntime(acquiredBin))
        {
            bins.Add(acquiredBin);
        }

        string programFiles = Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles);
        string cudaRoot = Path.Join(programFiles, "NVIDIA GPU Computing Toolkit", "CUDA");
        if (!Directory.Exists(cudaRoot))
        {
            return bins;
        }

        foreach (string versionDir in EnumerateDirectoriesSafe(cudaRoot, "v*")
                     .OrderByDescending(static dir => ParseToolkitVersion(dir))
                     .ThenByDescending(static dir => dir, StringComparer.OrdinalIgnoreCase))
        {
            foreach (string candidate in new[] { Path.Join(versionDir, "bin", "x64"), Path.Join(versionDir, "bin") })
            {
                if (ContainsCudaRuntime(candidate))
                {
                    bins.Add(candidate);
                }
            }
        }

        return bins;
    }

    private static IEnumerable<string> EnumerateDirectoriesSafe(string root, string pattern)
    {
        IReadOnlyList<string> directories;
        try
        {
            directories = Directory.EnumerateDirectories(root, pattern).ToList();
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return [];
        }

        return directories;
    }

    private static Version ParseToolkitVersion(string versionDir)
    {
        // Toolkit directories are named v<major>.<minor>; lexicographic ordering would put
        // v9 above v13, so order by the parsed numeric version.
        string name = Path.GetFileName(versionDir);
        return name.Length > 1 && Version.TryParse(name.AsSpan(1), out Version? version)
            ? version
            : new Version(0, 0);
    }

    private static bool ContainsCudaRuntime(string directory)
    {
        try
        {
            return Directory.Exists(directory) && Directory.EnumerateFiles(directory, "cudart64_*.dll").Any();
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    /// <summary>
    /// Chooses the cuDNN directory to pair with the available CUDA runtimes. Candidates built
    /// for a CUDA major above the driver's capability are never chosen. Among the rest, the
    /// newest cuDNN targeting the newest runtime major wins, then the next runtime major, then a
    /// layout without a CUDA target segment. A cuDNN targeting a major with no reachable runtime
    /// cannot run and is never chosen, and nothing is chosen when no runtime is reachable at all.
    /// Null when nothing qualifies.
    /// </summary>
    /// <param name="toolkitMajors">
    /// CUDA runtime majors the driver can run, newest first, from toolkit bins and the search path.
    /// </param>
    internal static string? ChooseCuDnnDirectory(
        IReadOnlyList<string> cudnnDirs,
        IReadOnlyList<int> toolkitMajors,
        int? driverCudaMajor)
    {
        List<(string Dir, int? Major)> runnable = cudnnDirs
            .OrderByDescending(static dir => dir, VersionSegmentComparer.Instance)
            .Select(static dir => (Dir: dir, Major: ParseMajor(ExtractCudaMajorFromCudnnPath(dir))))
            .Where(candidate => driverCudaMajor is null || candidate.Major is null || candidate.Major <= driverCudaMajor)
            .ToList();

        foreach (int major in toolkitMajors)
        {
            string? matched = runnable.FirstOrDefault(candidate => candidate.Major == major).Dir;
            if (matched is not null)
            {
                return matched;
            }
        }

        // With no reachable runtime at all, no cuDNN can run, versioned or not.
        return toolkitMajors.Count == 0
            ? null
            : runnable.FirstOrDefault(static candidate => candidate.Major is null).Dir;
    }

    private static int? ParseMajor(string? major) =>
        int.TryParse(major, NumberStyles.None, CultureInfo.InvariantCulture, out int value) ? value : null;

    /// <summary>
    /// Orders paths by their version-like segments compared numerically, so cuDNN v9.10 sorts
    /// above v9.8 and a CUDA 13.0 target above 12.9; ordinal string order gets both wrong.
    /// </summary>
    private sealed class VersionSegmentComparer : IComparer<string>
    {
        public static readonly VersionSegmentComparer Instance = new();

        public int Compare(string? x, string? y)
        {
            List<Version> left = VersionSegments(x);
            List<Version> right = VersionSegments(y);
            for (int i = 0; i < Math.Min(left.Count, right.Count); i++)
            {
                int compared = left[i].CompareTo(right[i]);
                if (compared != 0)
                {
                    return compared;
                }
            }

            int byCount = left.Count.CompareTo(right.Count);
            return byCount != 0 ? byCount : StringComparer.OrdinalIgnoreCase.Compare(x, y);
        }

        private static List<Version> VersionSegments(string? path)
        {
            var versions = new List<Version>();
            if (path is null)
            {
                return versions;
            }

            foreach (string segment in path.Split(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar))
            {
                string token = segment.StartsWith('v') || segment.StartsWith('V') ? segment[1..] : segment;
                if (token.Contains('.', StringComparison.Ordinal) && Version.TryParse(token, out Version? version))
                {
                    versions.Add(version);
                }
            }

            return versions;
        }
    }

    /// <summary>
    /// The CUDA runtime dll (cudart64_*.dll, any version) the native loader would resolve
    /// through the same search order as <see cref="ResolveCudnnOnSearchPath"/>, or null when no
    /// CUDA runtime is loadable by name. Resolution knowledge lives here so every consumer
    /// (discovery itself, the probe fingerprint) shares one approximation of the loader order.
    /// </summary>
    internal static string? ResolveCudaRuntimeOnSearchPath()
    {
        foreach (string dir in SearchPathDirectories())
        {
            try
            {
                string? cudart = Directory.EnumerateFiles(dir, "cudart64_*.dll").FirstOrDefault();
                if (cudart is not null)
                {
                    return cudart;
                }
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                // Unreadable PATH entries carry no resolution information.
            }
        }

        return null;
    }

    /// <summary>
    /// Prepends directories to this process's PATH. Single owner of CUDA search-environment
    /// mutation: discovery uses it for repair, the probe viability module uses it to apply an
    /// empirically validated pairing so real session creation inherits the probed environment.
    /// </summary>
    internal static void PrependToPath(IReadOnlyList<string> directories)
    {
        if (directories.Count == 0)
        {
            return;
        }

        string current = Environment.GetEnvironmentVariable("PATH") ?? string.Empty;
        string addition = string.Join(Path.PathSeparator, directories);
        Environment.SetEnvironmentVariable("PATH", addition + Path.PathSeparator + current);
    }
}
