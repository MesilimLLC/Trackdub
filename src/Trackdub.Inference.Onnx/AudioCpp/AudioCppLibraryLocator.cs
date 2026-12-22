namespace Trackdub.Inference.Onnx.AudioCpp;

/// <summary>
/// Finds the audio.cpp C API library. <c>TRACKDUB_AUDIOCPP_DIR</c> wins over the managed component directory; the
/// system library search path is never used, so an unrelated copy cannot be picked up.
/// </summary>
internal sealed class AudioCppLibraryLocator(string? managedDirectory, string? overrideDirectory)
{
    public const string DirectoryVariable = "TRACKDUB_AUDIOCPP_DIR";

    // The release archives keep the library in libs/, so look a little below the directory as well.
    private static readonly EnumerationOptions SearchOptions = new()
    {
        RecurseSubdirectories = true,
        MaxRecursionDepth = 2,
        IgnoreInaccessible = true,
    };

    public static string LibraryFileName => OperatingSystem.IsWindows() ? "audiocpp.dll" : "libaudiocpp.so";

    public static AudioCppLibraryLocator FromEnvironment(string? managedDirectory) =>
        new(managedDirectory, Environment.GetEnvironmentVariable(DirectoryVariable));

    /// <summary>Full path of the library, or null when it is not installed.</summary>
    public string? Find()
    {
        string? directory = string.IsNullOrWhiteSpace(overrideDirectory) ? managedDirectory : overrideDirectory;
        if (string.IsNullOrWhiteSpace(directory) || !Directory.Exists(directory))
        {
            return null;
        }

        return Directory.EnumerateFiles(Path.GetFullPath(directory), LibraryFileName, SearchOptions)
            .Order(StringComparer.Ordinal)
            .FirstOrDefault();
    }

    public string DescribeMissing() =>
        string.IsNullOrWhiteSpace(overrideDirectory)
            ? $"The audio.cpp library ({LibraryFileName}, Vulkan build) is not installed. Extract the audio.cpp Vulkan library " +
              $"archive to '{managedDirectory ?? "a folder"}' or point {DirectoryVariable} at it."
            : $"{DirectoryVariable} is set to '{overrideDirectory}', which has no audio.cpp library ({LibraryFileName}, Vulkan " +
              "build). Extract the audio.cpp Vulkan library archive there, or clear the variable.";
}
