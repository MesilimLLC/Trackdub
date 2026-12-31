using System.Diagnostics;
using System.Reflection.Metadata;
using System.Reflection.PortableExecutable;
using System.Text;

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

        string runtimeFileName = Path.GetFileName(libraryPath);
        string[] expectedCompanions = ResolveImportedWindowsCompanionDependencyPaths(libraryPath);
        string? conflict = FindConflictingModule(runtimeFileName, expectedCompanions, LoadedModulePaths());
        if (conflict is not null)
        {
            throw new InvalidOperationException(conflict);
        }
    }

    /// <summary>
    /// The ggml companion files a Windows runtime imports; statically linked artifacts import none.
    /// </summary>
    internal static string[] ResolveImportedWindowsCompanionDependencyPaths(string libraryPath)
    {
        string? directory = Path.GetDirectoryName(Path.GetFullPath(libraryPath));
        if (string.IsNullOrWhiteSpace(directory))
        {
            return [];
        }

        string[] companions = [.. GgmlStems.Select(stem => Path.Join(directory, stem + ".dll"))];
        string[]? importedModuleNames = TryReadImportedModuleNames(libraryPath);
        if (importedModuleNames is null)
        {
            // If inspection fails, assume dynamic linkage so Windows cannot silently bind an incompatible copy.
            return companions;
        }

        HashSet<string> importedFileNames = importedModuleNames.Select(ModuleFileName).ToHashSet(StringComparer.OrdinalIgnoreCase);
        return [.. companions.Where(path => importedFileNames.Contains(Path.GetFileName(path)))];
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

    private static string[]? TryReadImportedModuleNames(string libraryPath)
    {
        try
        {
            return ReadImportedModuleNames(libraryPath);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or BadImageFormatException
            or InvalidDataException or InvalidOperationException or ArgumentException)
        {
            return null;
        }
    }

    private static string[] ReadImportedModuleNames(string libraryPath)
    {
        using FileStream stream = File.OpenRead(libraryPath);
        using var peReader = new PEReader(stream);
        PEHeader? header = peReader.PEHeaders.PEHeader;
        if (header is null || header.ImportTableDirectory.RelativeVirtualAddress == 0)
        {
            return [];
        }

        PEMemoryBlock table = peReader.GetSectionData(header.ImportTableDirectory.RelativeVirtualAddress);
        if (table.Length == 0)
        {
            throw new InvalidDataException("The PE import table is not inside a section.");
        }

        BlobReader reader = table.GetReader();
        List<string> names = [];
        for (int index = 0; index < 1024; index++)
        {
            if (reader.RemainingBytes < 20)
            {
                throw new InvalidDataException("The PE import table has no terminating descriptor.");
            }

            uint originalFirstThunk = reader.ReadUInt32();
            uint timeDateStamp = reader.ReadUInt32();
            uint forwarderChain = reader.ReadUInt32();
            uint nameRva = reader.ReadUInt32();
            uint firstThunk = reader.ReadUInt32();
            if ((originalFirstThunk | timeDateStamp | forwarderChain | nameRva | firstThunk) == 0)
            {
                return [.. names];
            }

            if (nameRva != 0)
            {
                if (nameRva > int.MaxValue)
                {
                    throw new InvalidDataException("A PE import module name has an invalid RVA.");
                }

                PEMemoryBlock nameBlock = peReader.GetSectionData((int)nameRva);
                if (nameBlock.Length == 0)
                {
                    throw new InvalidDataException("A PE import module name is not inside a section.");
                }

                names.Add(ReadNullTerminatedAscii(nameBlock.GetReader()));
            }
        }

        throw new InvalidDataException("The PE import table has no terminating descriptor.");
    }

    private static string ReadNullTerminatedAscii(BlobReader reader)
    {
        using MemoryStream bytes = new();
        for (int index = 0; index < 512; index++)
        {
            if (reader.RemainingBytes == 0)
            {
                throw new InvalidDataException("A PE import module name is unterminated.");
            }

            byte value = reader.ReadByte();
            if (value == 0)
            {
                return Encoding.ASCII.GetString(bytes.ToArray());
            }

            bytes.WriteByte(value);
        }

        throw new InvalidDataException("A PE import module name is unterminated.");
    }

    private static string ModuleFileName(string importedName)
    {
        int separator = Math.Max(importedName.LastIndexOf('/'), importedName.LastIndexOf('\\'));
        return separator < 0 ? importedName : importedName[(separator + 1)..];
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
