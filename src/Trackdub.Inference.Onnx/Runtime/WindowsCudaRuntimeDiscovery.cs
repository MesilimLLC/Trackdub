using System.Runtime.InteropServices;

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

        string? pathCudnn = ResolveCudnnOnSearchPath();
        if (pathCudnn is not null)
        {
            // A resolved file is only trustworthy when it actually loads; a present but
            // unloadable cuDNN (corrupt, wrong bitness) must still allow the repair below.
            string? targetMajor = ExtractCudaMajorFromCudnnPath(pathCudnn);
            if (IsCuDnnLoadable() && (targetMajor is null || CudaRuntimeExists(targetMajor)))
            {
                return [];
            }
        }
        else if (IsCuDnnLoadable())
        {
            return [];
        }

        List<string> prepend = FindPreferredPrepend();
        if (prepend.Count == 0)
        {
            return [];
        }

        PrependToPath(prepend);
        return prepend;
    }

    /// <summary>
    /// The pairing this machine's installations support, without mutating anything: the cuDNN
    /// build matching the newest installed CUDA toolkit major plus every toolkit runtime bin,
    /// preferred first. Empty when no cuDNN installation is found.
    /// </summary>
    internal static List<string> FindPreferredPrepend()
    {
        List<string> cudnnDirs = FindDirectoriesContaining(FindCuDnnRoots(), "cudnn64_9.dll");
        if (cudnnDirs.Count == 0)
        {
            return [];
        }

        List<string> toolkitBins = FindCudaToolkitBins();
        string? preferredMajor = PreferredCudaMajor(toolkitBins);
        string cudnnDir = ChooseCuDnnDirectory(cudnnDirs, preferredMajor);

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

        prepend.AddRange(toolkitBins);
        return prepend;
    }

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

    private static string? PreferredCudaMajor(List<string> toolkitBins)
    {
        foreach (string bin in toolkitBins)
        {
            string? cudart;
            try
            {
                cudart = Directory.EnumerateFiles(bin, "cudart64_*.dll").FirstOrDefault();
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                continue;
            }

            if (cudart is null)
            {
                continue;
            }

            string name = Path.GetFileNameWithoutExtension(cudart);
            string major = name.Replace("cudart64_", string.Empty, StringComparison.Ordinal);
            if (major.Length > 0)
            {
                return major;
            }
        }

        return null;
    }

    internal static string ChooseCuDnnDirectory(List<string> cudnnDirs, string? preferredMajor)
    {
        IOrderedEnumerable<string> newestFirst = cudnnDirs.OrderByDescending(static dir => dir, StringComparer.OrdinalIgnoreCase);
        if (preferredMajor is not null)
        {
            string? matched = newestFirst.FirstOrDefault(dir => ContainsCudaMajorSegment(dir, preferredMajor));
            if (matched is not null)
            {
                return matched;
            }
        }

        return newestFirst.First();
    }

    private static bool ContainsCudaMajorSegment(string directory, string major) =>
        directory.Split(Path.DirectorySeparatorChar).Any(segment => segment.StartsWith(major + ".", StringComparison.Ordinal));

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
