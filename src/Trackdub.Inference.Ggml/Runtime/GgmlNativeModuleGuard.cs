using System.Diagnostics;

namespace Trackdub.Inference.Ggml.Runtime;

/// <summary>
/// Windows resolves a native library's imports by DLL name, so two GGML-native runtimes loaded from
/// different folders in one process would bind to whichever <c>ggml*.dll</c> copy was loaded first.
/// </summary>
internal static class GgmlNativeModuleGuard
{
    private static readonly string[] GgmlStems = ["ggml-base", "ggml-cpu", "ggml-vulkan", "ggml"];
    private static readonly object LoadGate = new();

    /// <summary>
    /// Serializes the conflict check and native load of every GGML-native runtime in this process, so
    /// two lanes loading from different folders at once cannot both pass the check before either loads.
    /// </summary>
    internal static T SerializeLoad<T>(Func<T> load)
    {
        ArgumentNullException.ThrowIfNull(load);
        lock (LoadGate)
        {
            return load();
        }
    }

    /// <summary>Refuses to load a GGML runtime when a ggml module from another folder is already loaded.</summary>
    internal static void EnsureNoConflictingModules(string libraryPath)
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }

        string? directory = Path.GetDirectoryName(Path.GetFullPath(libraryPath));
        if (string.IsNullOrWhiteSpace(directory))
        {
            return;
        }

        string runtimeFileName = Path.GetFileName(libraryPath);
        string[] expectedCompanions = [.. GgmlStems.Select(stem => Path.Join(directory, stem + ".dll"))];
        string? conflict = FindConflictingModule(runtimeFileName, expectedCompanions, LoadedModulePaths());
        if (conflict is not null)
        {
            throw new InvalidOperationException(conflict);
        }
    }

    /// <summary>
    /// Describes the first ggml companion whose file name is already loaded from a different folder,
    /// or null when nothing would be displaced.
    /// </summary>
    internal static string? FindConflictingModule(
        string runtimeFileName,
        IEnumerable<string> dependencyPaths,
        IEnumerable<string> loadedModulePaths)
    {
        ILookup<string, string> loadedByName = loadedModulePaths.ToLookup(
            path => Path.GetFileName(path),
            StringComparer.OrdinalIgnoreCase);

        foreach (string dependency in dependencyPaths)
        {
            string directory = NormalizeRoot(Path.GetDirectoryName(dependency) ?? string.Empty);
            string? other = loadedByName[Path.GetFileName(dependency)].FirstOrDefault(loaded =>
                !string.Equals(
                    NormalizeRoot(Path.GetDirectoryName(loaded) ?? string.Empty),
                    directory,
                    StringComparison.OrdinalIgnoreCase));
            if (other is not null)
            {
                return $"GGML runtime '{runtimeFileName}' needs its own {Path.GetFileName(dependency)}, but a different copy " +
                    $"is already loaded from '{other}'. Loading both could bind one GGML runtime to the other's ggml libraries " +
                    "and crash the process, so it was not started.";
            }
        }

        return null;
    }

    private static string NormalizeRoot(string path) =>
        Path.TrimEndingDirectorySeparator(Path.GetFullPath(path));

    private static List<string> LoadedModulePaths()
    {
        try
        {
            using Process process = Process.GetCurrentProcess();
            return process.Modules
                .Cast<ProcessModule>()
                .Select(module => module.FileName)
                .ToList();
        }
        catch (Exception ex) when (ex is InvalidOperationException or System.ComponentModel.Win32Exception or NotSupportedException)
        {
            // Without a module list the conflict check cannot run; the load itself still reports failures.
            return [];
        }
    }
}
