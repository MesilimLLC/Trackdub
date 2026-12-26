using System.Diagnostics;
using System.Runtime.InteropServices;

namespace Trackdub.Media.Playback;

/// <summary>
/// Resolves the path to the bundled libmpv runtime library.
/// </summary>
public interface ILibMpvRuntimeLocator
{
    /// <summary>
    /// Resolves the full path to the libmpv runtime library, or null if it is unavailable.
    /// </summary>
    string? ResolveRuntimeLibraryPath();
}

/// <summary>
/// Probes for bundled, user-specified, and system libmpv native libraries.
/// </summary>
public sealed class LibMpvRuntimeLocator(string? baseDirectory = null) : ILibMpvRuntimeLocator
{
    private static readonly string[] WindowsLibraryNames =
    [
        "libmpv-2.dll",
        "libmpv-1.dll",
        "mpv-2.dll",
        "mpv-1.dll",
    ];

    private static readonly string[] MacLibraryNames =
    [
        "libmpv.2.dylib",
        "libmpv.1.dylib",
        "libmpv.dylib",
    ];

    private static readonly string[] LinuxLibraryNames =
    [
        "libmpv.so.2",
        "libmpv.so.1",
        "libmpv.so",
    ];

    private static readonly string[] LinuxArm64SystemLibraryDirectories =
    [
        "/usr/lib/aarch64-linux-gnu",
        "/usr/lib",
        "/usr/local/lib",
        "/usr/lib64",
        "/lib",
        "/lib/aarch64-linux-gnu",
    ];

    private static readonly string[] LinuxX64SystemLibraryDirectories =
    [
        "/usr/lib/x86_64-linux-gnu",
        "/usr/lib",
        "/usr/local/lib",
        "/usr/lib64",
        "/lib",
        "/lib/x86_64-linux-gnu",
    ];

    private static readonly string[] MacArm64SystemLibraryDirectories =
    [
        "/opt/homebrew/lib",
        "/usr/local/lib",
    ];

    private static readonly string[] MacX64SystemLibraryDirectories =
    [
        "/usr/local/lib",
        "/opt/homebrew/lib",
    ];

    private readonly string baseDirectory = baseDirectory ?? AppContext.BaseDirectory;

    public string? ResolveRuntimeLibraryPath()
    {
        if (OperatingSystem.IsWindows())
        {
            return ResolveFromCandidates(EnumerateWindowsCandidatePaths());
        }

        if (OperatingSystem.IsMacOS())
        {
            return ResolveFromCandidates(EnumerateMacCandidatePaths(), CanLoadMacLibrary);
        }

        if (OperatingSystem.IsLinux())
        {
            return ResolveFromCandidates(EnumerateLinuxCandidatePaths(Environment.GetEnvironmentVariable("TRACKDUB_LIBMPV_PATH")));
        }

        return null;
    }

    internal static string? ResolveFromCandidates(IEnumerable<string> candidates, Func<string, bool>? canLoad = null)
    {
        foreach (string candidate in candidates)
        {
            if (!File.Exists(candidate))
            {
                continue;
            }

            string fullPath = Path.GetFullPath(candidate);
            if (canLoad is null || canLoad(fullPath))
            {
                return fullPath;
            }
        }

        return null;
    }

    internal static bool CanLoadMacLibrary(string libraryPath)
    {
        // Let dyld validate the process architecture and resolve the required dependencies,
        // including dependencies of dependencies and paths relative to this library.
        if (!NativeLibrary.TryLoad(libraryPath, out IntPtr library))
        {
            return false;
        }

        NativeLibrary.Free(library);
        return true;
    }

    internal static IReadOnlyList<string> GetMacSystemLibraryDirectories(Architecture architecture) =>
        architecture == Architecture.Arm64
            ? MacArm64SystemLibraryDirectories
            : MacX64SystemLibraryDirectories;

    internal static IReadOnlyList<string> GetLinuxSystemLibraryDirectories(Architecture architecture) =>
        architecture == Architecture.Arm64
            ? LinuxArm64SystemLibraryDirectories
            : LinuxX64SystemLibraryDirectories;

    internal static IEnumerable<string> EnumerateLinuxOverrideCandidatePaths(string? explicitLibraryPath)
    {
        if (string.IsNullOrWhiteSpace(explicitLibraryPath))
        {
            yield break;
        }

        string trimmed = explicitLibraryPath.Trim();
        if (File.Exists(trimmed))
        {
            yield return trimmed;
        }
        else
        {
            // An override that points at a missing file must not silently fall
            // through to another copy: say so, then keep probing.
            Trace.TraceWarning(
                $"TRACKDUB_LIBMPV_PATH is set to '{trimmed}', but that file does not exist; falling back to packaged and system libmpv locations.");
        }
    }

    internal static IEnumerable<string> EnumerateLinuxSystemCandidatePaths(
        Architecture architecture,
        string? homeDirectory)
    {
        foreach (string systemDirectory in GetLinuxSystemLibraryDirectories(architecture))
        {
            foreach (string libraryName in LinuxLibraryNames)
            {
                yield return Path.Join(systemDirectory, libraryName);
            }
        }

        if (!string.IsNullOrWhiteSpace(homeDirectory))
        {
            foreach (string libraryName in LinuxLibraryNames)
            {
                yield return Path.Join(homeDirectory, ".local", "lib", libraryName);
                yield return Path.Join(homeDirectory, ".local", "lib64", libraryName);
            }
        }
    }

    private IEnumerable<string> EnumerateWindowsCandidatePaths()
    {
        string rid = RuntimeInformation.ProcessArchitecture switch
        {
            Architecture.Arm64 => "win-arm64",
            _ => "win-x64",
        };

        foreach (string path in EnumerateNativeRootPaths(rid, WindowsLibraryNames))
        {
            yield return path;
        }
    }

    private IEnumerable<string> EnumerateMacCandidatePaths()
    {
        Architecture arch = RuntimeInformation.ProcessArchitecture;
        string rid = arch switch
        {
            Architecture.Arm64 => "osx-arm64",
            _ => "osx-x64",
        };

        foreach (string path in EnumerateNativeRootPaths(rid, MacLibraryNames))
        {
            yield return path;
        }

        foreach (string systemDir in GetMacSystemLibraryDirectories(arch))
        {
            foreach (string libraryName in MacLibraryNames)
            {
                yield return Path.Join(systemDir, libraryName);
            }
        }
    }

    internal IEnumerable<string> EnumerateLinuxCandidatePaths(string? explicitLibraryPath)
    {
        string rid = RuntimeInformation.ProcessArchitecture switch
        {
            Architecture.Arm64 => "linux-arm64",
            _ => "linux-x64",
        };

        // An explicit override wins over every probed location, so a user
        // replacing a stale or broken copy actually gets their library.
        foreach (string path in EnumerateLinuxOverrideCandidatePaths(explicitLibraryPath))
        {
            yield return path;
        }

        // Then a packaged runtime, then system package installs and the per-user copy.
        foreach (string path in EnumerateBaseDirectoryNativePaths(rid, LinuxLibraryNames))
        {
            yield return path;
        }

        foreach (string path in EnumerateLinuxSystemCandidatePaths(
                     RuntimeInformation.ProcessArchitecture,
                     Environment.GetEnvironmentVariable("HOME")))
        {
            yield return path;
        }

        string localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        if (!string.IsNullOrWhiteSpace(localAppData))
        {
            foreach (string libraryName in LinuxLibraryNames)
            {
                yield return Path.Join(localAppData, "Trackdub", "native", rid, libraryName);
            }
        }
    }

    private IEnumerable<string> EnumerateNativeRootPaths(string rid, IReadOnlyList<string> libraryNames)
    {
        string safeRid = Path.GetFileName(rid);
        if (string.IsNullOrWhiteSpace(safeRid) || !string.Equals(safeRid, rid, StringComparison.Ordinal))
        {
            yield break;
        }

        // Prefer libraries shipped next to the app (publish / bin output) before user-profile bootstrap
        // downloads. A stale or partial %LocalAppData% copy must not override a good bundled runtime.
        foreach (string path in EnumerateBaseDirectoryNativePaths(safeRid, libraryNames))
        {
            yield return path;
        }

        string? appSupport = OperatingSystem.IsMacOS()
            ? Path.Join(
                Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
                "Library",
                "Application Support",
                "Trackdub",
                "native",
                safeRid)
            : null;

        string localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        if (!string.IsNullOrWhiteSpace(localAppData))
        {
            foreach (string libraryName in libraryNames)
            {
                yield return Path.Join(localAppData, "Trackdub", "native", safeRid, libraryName);
            }
        }

        if (!string.IsNullOrWhiteSpace(appSupport))
        {
            foreach (string libraryName in libraryNames)
            {
                yield return Path.Join(appSupport, libraryName);
            }
        }
    }

    private IEnumerable<string> EnumerateBaseDirectoryNativePaths(string safeRid, IReadOnlyList<string> libraryNames)
    {
        int depth = 0;
        for (string? current = baseDirectory; !string.IsNullOrWhiteSpace(current) && depth < 14; depth++)
        {
            foreach (string libraryName in libraryNames)
            {
                yield return Path.Join(current, "native", safeRid, libraryName);
                yield return Path.Join(current, libraryName);
            }

            current = Directory.GetParent(current)?.FullName;
        }
    }
}
