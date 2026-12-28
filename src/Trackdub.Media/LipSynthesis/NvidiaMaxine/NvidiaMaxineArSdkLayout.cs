namespace Trackdub.Media.LipSynthesis.NvidiaMaxine;

/// <summary>
/// Folder layout of an NVIDIA Maxine AR SDK install, which differs by operating system. Windows
/// keeps libraries in <c>bin</c> (<c>bin/nvARPose.dll</c>, <c>features/&lt;name&gt;/bin</c>,
/// <c>bin/models</c>); Linux keeps them in <c>lib</c> (<c>lib/libnvARPose.so</c>,
/// <c>features/&lt;name&gt;/lib</c>, <c>lib/models</c>) and ships CUDA and TensorRT under
/// <c>external/&lt;name&gt;/lib</c>. This matches NVIDIA's <c>install_feature.ps1</c> and
/// <c>install_feature.sh</c>.
/// </summary>
public static class NvidiaMaxineArSdkLayout
{
    public static string LibraryFolderName(bool isWindows) => isWindows ? "bin" : "lib";

    public static string CoreLibraryFileName(bool isWindows) => isWindows ? "nvARPose.dll" : "libnvARPose.so";

    public static string ModelDirectory(string sdkRoot, bool isWindows) =>
        Path.Join(sdkRoot, LibraryFolderName(isWindows), "models");

    public static string CoreLibraryPath(string sdkRoot, bool isWindows) =>
        Path.Join(sdkRoot, LibraryFolderName(isWindows), CoreLibraryFileName(isWindows));

    public static string FeatureDirectory(string sdkRoot, string feature) =>
        Path.Join(sdkRoot, "features", feature);

    /// <summary>
    /// Folders the host must be able to load native libraries from, SDK first: the core library
    /// folder, each installed feature's library folder, and on Linux the bundled CUDA and TensorRT
    /// libraries. Only existing feature and external folders are returned.
    /// </summary>
    public static IReadOnlyList<string> NativeLibraryDirectories(string sdkRoot, bool isWindows)
    {
        string libraryFolder = LibraryFolderName(isWindows);
        var directories = new List<string> { Path.Join(sdkRoot, libraryFolder) };
        directories.AddRange(ExistingSubfolders(Path.Join(sdkRoot, "features"), libraryFolder));
        if (!isWindows)
        {
            directories.AddRange(ExistingSubfolders(Path.Join(sdkRoot, "external"), "lib"));
        }

        return directories;
    }

    private static IEnumerable<string> ExistingSubfolders(string parent, string child) =>
        Directory.Exists(parent)
            ? Directory.EnumerateDirectories(parent)
                .Select(directory => Path.Join(directory, child))
                .Where(Directory.Exists)
                .Order(StringComparer.OrdinalIgnoreCase)
            : [];
}
