using System.Diagnostics;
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

    [Fact]
    public void GetLinuxSystemLibraryDirectories_includes_architecture_specific_and_common_paths()
    {
        IReadOnlyList<string> armDirs = LibMpvRuntimeLocator.GetLinuxSystemLibraryDirectories(Architecture.Arm64);
        IReadOnlyList<string> x64Dirs = LibMpvRuntimeLocator.GetLinuxSystemLibraryDirectories(Architecture.X64);

        Assert.Equal(
            ["/usr/lib/aarch64-linux-gnu", "/usr/lib", "/usr/local/lib", "/usr/lib64", "/lib", "/lib/aarch64-linux-gnu"],
            armDirs);
        Assert.Equal(
            ["/usr/lib/x86_64-linux-gnu", "/usr/lib", "/usr/local/lib", "/usr/lib64", "/lib", "/lib/x86_64-linux-gnu"],
            x64Dirs);
    }

    [Fact]
    public void EnumerateLinuxSystemCandidatePaths_includes_system_libraries_and_user_local_paths()
    {
        string[] candidates = LibMpvRuntimeLocator.EnumerateLinuxSystemCandidatePaths(
            Architecture.Arm64,
            Path.Join(Path.GetTempPath(), "trackdub-home"))
            .ToArray();

        Assert.Equal(Path.Join("/usr/lib/aarch64-linux-gnu", "libmpv.so.2"), candidates[0]);
        Assert.Contains(Path.Join("/usr/lib/aarch64-linux-gnu", "libmpv.so.1"), candidates);
        Assert.Contains(Path.Join("/usr/lib", "libmpv.so"), candidates);
        Assert.Contains(Path.Join(Path.GetTempPath(), "trackdub-home", ".local", "lib", "libmpv.so.2"), candidates);
        Assert.Contains(Path.Join(Path.GetTempPath(), "trackdub-home", ".local", "lib64", "libmpv.so.2"), candidates);
    }

    [Fact]
    public void EnumerateLinuxOverrideCandidatePaths_yields_existing_override_without_warning()
    {
        string root = Directory.CreateTempSubdirectory("trackdub-mpv-locator-").FullName;
        var listener = new CollectingTraceListener();
        Trace.Listeners.Add(listener);
        try
        {
            string overridePath = Path.Join(root, "custom-libmpv.so.2");
            File.WriteAllText(overridePath, string.Empty);

            string[] candidates = LibMpvRuntimeLocator.EnumerateLinuxOverrideCandidatePaths(overridePath).ToArray();

            Assert.Equal([overridePath], candidates);
            Assert.DoesNotContain(listener.Messages, m => m.Contains("TRACKDUB_LIBMPV_PATH", StringComparison.Ordinal));
        }
        finally
        {
            Trace.Listeners.Remove(listener);
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void EnumerateLinuxOverrideCandidatePaths_warns_and_yields_nothing_when_override_file_is_missing()
    {
        string root = Directory.CreateTempSubdirectory("trackdub-mpv-locator-").FullName;
        var listener = new CollectingTraceListener();
        Trace.Listeners.Add(listener);
        try
        {
            string missingPath = Path.Join(root, "missing-libmpv.so.2");

            string[] candidates = LibMpvRuntimeLocator.EnumerateLinuxOverrideCandidatePaths(missingPath).ToArray();

            Assert.Empty(candidates);
            string traced = string.Join(Environment.NewLine, listener.Messages);
            Assert.Contains("TRACKDUB_LIBMPV_PATH", traced, StringComparison.Ordinal);
            Assert.Contains(missingPath, traced, StringComparison.Ordinal);
        }
        finally
        {
            Trace.Listeners.Remove(listener);
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void EnumerateLinuxOverrideCandidatePaths_ignores_unset_override_without_warning()
    {
        var listener = new CollectingTraceListener();
        Trace.Listeners.Add(listener);
        try
        {
            Assert.Empty(LibMpvRuntimeLocator.EnumerateLinuxOverrideCandidatePaths(null));
            Assert.Empty(LibMpvRuntimeLocator.EnumerateLinuxOverrideCandidatePaths("  "));
            Assert.DoesNotContain(listener.Messages, m => m.Contains("TRACKDUB_LIBMPV_PATH", StringComparison.Ordinal));
        }
        finally
        {
            Trace.Listeners.Remove(listener);
        }
    }

    [Fact]
    public void EnumerateLinuxCandidatePaths_checks_override_before_packaged_and_system_paths()
    {
        string root = Directory.CreateTempSubdirectory("trackdub-mpv-locator-").FullName;
        string? previousOverride = Environment.GetEnvironmentVariable("TRACKDUB_LIBMPV_PATH");
        try
        {
            string rid = RuntimeInformation.ProcessArchitecture == Architecture.Arm64 ? "linux-arm64" : "linux-x64";
            string packagedPath = Path.Join(root, "native", rid, "libmpv.so.2");
            Directory.CreateDirectory(Path.GetDirectoryName(packagedPath)!);
            File.WriteAllText(packagedPath, string.Empty);

            string overridePath = Path.Join(root, "override-libmpv.so.2");
            File.WriteAllText(overridePath, string.Empty);
            Environment.SetEnvironmentVariable("TRACKDUB_LIBMPV_PATH", overridePath);

            string[] candidates = new LibMpvRuntimeLocator(root).EnumerateLinuxCandidatePaths().ToArray();

            Assert.Equal(overridePath, candidates[0]);
            Assert.Contains(packagedPath, candidates);
        }
        finally
        {
            Environment.SetEnvironmentVariable("TRACKDUB_LIBMPV_PATH", previousOverride);
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void EnumerateLinuxCandidatePaths_falls_back_to_packaged_path_and_warns_when_override_file_is_missing()
    {
        string root = Directory.CreateTempSubdirectory("trackdub-mpv-locator-").FullName;
        string? previousOverride = Environment.GetEnvironmentVariable("TRACKDUB_LIBMPV_PATH");
        var listener = new CollectingTraceListener();
        Trace.Listeners.Add(listener);
        try
        {
            string rid = RuntimeInformation.ProcessArchitecture == Architecture.Arm64 ? "linux-arm64" : "linux-x64";
            string packagedPath = Path.Join(root, "native", rid, "libmpv.so.2");
            Directory.CreateDirectory(Path.GetDirectoryName(packagedPath)!);
            File.WriteAllText(packagedPath, string.Empty);

            Environment.SetEnvironmentVariable("TRACKDUB_LIBMPV_PATH", Path.Join(root, "missing-libmpv.so.2"));

            string[] candidates = new LibMpvRuntimeLocator(root).EnumerateLinuxCandidatePaths().ToArray();

            Assert.Equal(packagedPath, candidates[0]);
            Assert.Contains(listener.Messages, m => m.Contains("TRACKDUB_LIBMPV_PATH", StringComparison.Ordinal));
        }
        finally
        {
            Trace.Listeners.Remove(listener);
            Environment.SetEnvironmentVariable("TRACKDUB_LIBMPV_PATH", previousOverride);
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void ResolveFromCandidates_finds_explicit_linux_library_path()
    {
        string root = Directory.CreateTempSubdirectory("trackdub-mpv-locator-").FullName;
        try
        {
            string explicitPath = Path.Join(root, "custom-libmpv.so.2");
            File.WriteAllText(explicitPath, string.Empty);

            string? resolved = LibMpvRuntimeLocator.ResolveFromCandidates(
                LibMpvRuntimeLocator.EnumerateLinuxOverrideCandidatePaths(explicitPath));

            Assert.Equal(Path.GetFullPath(explicitPath), resolved);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    private sealed class CollectingTraceListener : TraceListener
    {
        public List<string> Messages { get; } = [];

        public override void Write(string? message)
        {
            if (message is not null)
            {
                Messages.Add(message);
            }
        }

        public override void WriteLine(string? message)
        {
            if (message is not null)
            {
                Messages.Add(message);
            }
        }
    }
}
