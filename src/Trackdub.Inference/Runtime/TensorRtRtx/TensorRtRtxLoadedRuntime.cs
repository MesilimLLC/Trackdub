using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.RegularExpressions;

namespace Trackdub.Inference.Runtime.TensorRtRtx;

/// <summary>Reads the version of the TensorRT-RTX runtime this process loaded, from the library itself.</summary>
internal static partial class TensorRtRtxLoadedRuntime
{
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int VersionPart();

    /// <returns>major.minor.patch, or null when the runtime cannot be identified unambiguously.</returns>
    public static string? ReadVersion(string? pluginLibraryPath) =>
        ReadVersion(pluginLibraryPath, OperatingSystem.IsWindows(), FindLoadedRuntimes, File.Exists, ReadLibraryVersion);

    internal static string? ReadVersion(
        string? pluginLibraryPath,
        bool isWindows,
        Func<IReadOnlyList<string>> findLoadedRuntimes,
        Func<string, bool> fileExists,
        Func<string, string?> readLibraryVersion)
    {
        string? directory = Path.GetDirectoryName(pluginLibraryPath);
        string? besidePlugin = string.IsNullOrEmpty(directory)
            ? null
            : Path.Join(directory, TensorRtRtxProviderConstants.TensorRtRuntimeFileName);
        if (besidePlugin is not null && !fileExists(besidePlugin))
        {
            besidePlugin = null;
        }

        // Windows resolves the plugin's imports from its own directory. On Linux a runtime loaded earlier
        // under the same SONAME wins over the one beside the plugin, so only the loaded set is evidence.
        IReadOnlyList<string> candidates = isWindows && besidePlugin is not null ? [besidePlugin] : findLoadedRuntimes();
        if (candidates.Count == 0 && besidePlugin is not null)
        {
            candidates = [besidePlugin];
        }

        string?[] versions = candidates.Select(readLibraryVersion).Distinct(StringComparer.Ordinal).ToArray();
        return versions.Length == 1 ? versions[0] : null;
    }

    internal static bool IsRuntimeLibrary(string path)
    {
        string fileName = Path.GetFileName(path);
        return fileName.StartsWith(TensorRtRtxProviderConstants.TensorRtRuntimeFileNameLinux, StringComparison.Ordinal)
            || fileName.StartsWith("tensorrt_rtx_", StringComparison.OrdinalIgnoreCase);
    }

    internal static string? VersionFromFileName(string path)
    {
        Match match = VersionedSharedObject().Match(Path.GetFileName(path));
        return match.Success ? match.Groups[1].Value : null;
    }

    private static IReadOnlyList<string> FindLoadedRuntimes()
    {
        try
        {
            using Process process = Process.GetCurrentProcess();
            return process.Modules
                .Cast<ProcessModule>()
                .Select(static module => module.FileName)
                .Where(IsRuntimeLibrary)
                .Distinct(StringComparer.Ordinal)
                .ToArray();
        }
        catch (Exception ex) when (ex is Win32Exception or InvalidOperationException or NotSupportedException or IOException or UnauthorizedAccessException)
        {
            return [];
        }
    }

    internal static string? ReadLibraryVersion(string path)
    {
        if (NativeLibrary.TryLoad(path, out IntPtr handle))
        {
            if (ReadPart(handle, "getInferLibMajorVersion") is { } major
                && ReadPart(handle, "getInferLibMinorVersion") is { } minor
                && ReadPart(handle, "getInferLibPatchVersion") is { } patch)
            {
                // Not freed: this resolves to the runtime the plugin already uses.
                return FormattableString.Invariant($"{major}.{minor}.{patch}");
            }

            NativeLibrary.Free(handle);
        }

        return VersionFromFileName(path);
    }

    private static int? ReadPart(IntPtr library, string export) =>
        NativeLibrary.TryGetExport(library, export, out IntPtr address)
            ? Marshal.GetDelegateForFunctionPointer<VersionPart>(address)()
            : null;

    [GeneratedRegex(@"\.so\.(\d+\.\d+\.\d+)$", RegexOptions.CultureInvariant)]
    private static partial Regex VersionedSharedObject();
}
