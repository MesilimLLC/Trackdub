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
    /// Prepends discovered CUDA/cuDNN binary directories to the process PATH when cuDNN is not
    /// already loadable. Returns the directories prepended, newest/preferred first, or empty
    /// when cuDNN was already available or no installation was found.
    /// </summary>
    public static IReadOnlyList<string> EnsureCudaRuntimeDiscoverable()
    {
        if (!OperatingSystem.IsWindows() || IsCuDnnLoadable())
        {
            return [];
        }

        List<string> cudnnDirs = FindDirectoriesContaining(FindCuDnnRoots(), "cudnn64_9.dll");
        if (cudnnDirs.Count == 0)
        {
            return [];
        }

        List<string> toolkitBins = FindCudaToolkitBins();
        string? preferredMajor = PreferredCudaMajor(toolkitBins);
        string cudnnDir = ChooseCuDnnDirectory(cudnnDirs, preferredMajor);

        var prepend = new List<string> { cudnnDir };
        prepend.AddRange(toolkitBins);
        PrependToPath(prepend);
        return prepend;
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
        return Directory.Exists(root) ? [root] : [];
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
        string programFiles = Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles);
        string cudaRoot = Path.Join(programFiles, "NVIDIA GPU Computing Toolkit", "CUDA");
        if (!Directory.Exists(cudaRoot))
        {
            return [];
        }

        var bins = new List<string>();
        foreach (string versionDir in Directory.EnumerateDirectories(cudaRoot, "v*"))
        {
            foreach (string candidate in new[] { Path.Join(versionDir, "bin", "x64"), Path.Join(versionDir, "bin") })
            {
                if (ContainsCudaRuntime(candidate))
                {
                    bins.Add(candidate);
                }
            }
        }

        return bins.OrderByDescending(static path => path, StringComparer.OrdinalIgnoreCase).ToList();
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
            string? cudart = Directory.EnumerateFiles(bin, "cudart64_*.dll").FirstOrDefault();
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

    private static string ChooseCuDnnDirectory(List<string> cudnnDirs, string? preferredMajor)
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

    private static void PrependToPath(List<string> directories)
    {
        string current = Environment.GetEnvironmentVariable("PATH") ?? string.Empty;
        string addition = string.Join(Path.PathSeparator, directories);
        Environment.SetEnvironmentVariable("PATH", addition + Path.PathSeparator + current);
    }
}
