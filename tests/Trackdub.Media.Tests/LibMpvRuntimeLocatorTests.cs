using System.Runtime.InteropServices;
using Trackdub.Media.Playback;

namespace Trackdub.Media.Tests;

public sealed class LibMpvRuntimeLocatorTests
{
    [Fact]
    public void ResolveRuntimeLibraryPath_finds_library_under_base_directory_native_tree()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }

        string rid = RuntimeInformation.ProcessArchitecture == Architecture.Arm64
            ? "win-arm64"
            : "win-x64";

        string root = Path.Join(Path.GetTempPath(), "trackdub-mpv-locator-" + Guid.NewGuid().ToString("N"));
        string bundledPath = Path.Join(root, "native", rid, "libmpv-2.dll");
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(bundledPath)!);
            File.WriteAllBytes(bundledPath, [0x4D, 0x5A]);

            string? resolved = new LibMpvRuntimeLocator(root).ResolveRuntimeLibraryPath();

            Assert.NotNull(resolved);
            Assert.Equal(Path.GetFullPath(bundledPath), resolved, ignoreCase: true);
        }
        finally
        {
            try
            {
                Directory.Delete(root, recursive: true);
            }
            catch (IOException)
            {
            }
        }
    }

    [Fact]
    public void ResolveRuntimeLibraryPath_prefers_bundled_tree_over_local_app_data_when_both_exist()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }

        string rid = RuntimeInformation.ProcessArchitecture == Architecture.Arm64
            ? "win-arm64"
            : "win-x64";

        string sandbox = Path.Join(Path.GetTempPath(), Guid.NewGuid().ToString());
        string appDataPath = Path.Join(sandbox, "appdata", "Trackdub", "native", rid, "libmpv-2.dll");

        string root = Path.Join(sandbox, "bundled");
        string bundledPath = Path.Join(root, "native", rid, "libmpv-2.dll");
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(appDataPath)!);
            File.WriteAllBytes(appDataPath, [0x4D, 0x5A]);

            Directory.CreateDirectory(Path.GetDirectoryName(bundledPath)!);
            File.WriteAllBytes(bundledPath, [0x4D, 0x5A]);

            string? resolved = new LibMpvRuntimeLocator(root).ResolveRuntimeLibraryPath();

            Assert.NotNull(resolved);
            Assert.StartsWith(Path.GetFullPath(root), resolved, StringComparison.OrdinalIgnoreCase);
        }
        finally
        {
            try
            {
                Directory.Delete(sandbox, recursive: true);
            }
            catch (IOException)
            {
                // Best-effort cleanup
            }
        }
    }

    [Fact]
    public void ResolveFromCandidates_skips_existing_library_if_loader_rejects_it()
    {
        string root = Directory.CreateTempSubdirectory("trackdub-mpv-locator-").FullName;
        try
        {
            string missing = Path.Join(root, "missing.dylib");
            string bundled = Path.Join(root, "bundled.dylib");
            string system = Path.Join(root, "system.dylib");
            File.WriteAllText(bundled, string.Empty);
            File.WriteAllText(system, string.Empty);
            var probed = new List<string>();

            string? resolved = LibMpvRuntimeLocator.ResolveFromCandidates([missing, bundled, system], path =>
            {
                probed.Add(path);
                return path == system;
            });

            Assert.Equal(system, resolved);
            Assert.Equal([bundled, system], probed);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void GetMacSystemLibraryDirectories_prefers_homebrew_arm64_then_intel()
    {
        IReadOnlyList<string> armDirs = LibMpvRuntimeLocator.GetMacSystemLibraryDirectories(Architecture.Arm64);
        IReadOnlyList<string> x64Dirs = LibMpvRuntimeLocator.GetMacSystemLibraryDirectories(Architecture.X64);

        Assert.Equal(["/opt/homebrew/lib", "/usr/local/lib"], armDirs);
        Assert.Equal(["/usr/local/lib", "/opt/homebrew/lib"], x64Dirs);
    }
}
