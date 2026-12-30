namespace Trackdub.Inference.Ggml.Whisper;

/// <summary>
/// Finds the whisper.cpp C API library. <c>TRACKDUB_WHISPERCPP_DIR</c> wins over the managed component directory; the
/// system library search path is never used, so an unrelated copy cannot be picked up.
/// </summary>
internal sealed class WhisperCppLibraryLocator(string? managedDirectory, string? overrideDirectory)
{
    public const string DirectoryVariable = "TRACKDUB_WHISPERCPP_DIR";

    // Build outputs and release packages often keep the library in bin/ or libs/, so look a little below the directory as well.
    private static readonly EnumerationOptions SearchOptions = new()
    {
        RecurseSubdirectories = true,
        MaxRecursionDepth = 2,
        IgnoreInaccessible = true,
    };

    public static string LibraryFileName => LibraryFileNames[0];

    internal static IReadOnlyList<string> LibraryFileNames { get; } = OperatingSystem.IsWindows()
        ? ["whisper.dll"]
        : ["libwhisper.so", "libwhisper.so.1"];

    public static WhisperCppLibraryLocator FromEnvironment(string? managedDirectory) =>
        new(managedDirectory, Environment.GetEnvironmentVariable(DirectoryVariable));

    /// <summary>Full path of the library, or null when it is not installed.</summary>
    public string? Find()
    {
        string? directory = string.IsNullOrWhiteSpace(overrideDirectory) ? managedDirectory : overrideDirectory;
        if (string.IsNullOrWhiteSpace(directory) || !Directory.Exists(directory))
        {
            return null;
        }

        string root = Path.GetFullPath(directory);
        foreach (string fileName in LibraryFileNames)
        {
            string directPath = Path.Join(root, fileName);
            if (File.Exists(directPath))
            {
                return directPath;
            }

            if (Directory.EnumerateFiles(root, fileName, SearchOptions).Order(StringComparer.Ordinal).FirstOrDefault() is { } path)
            {
                return path;
            }
        }

        return null;
    }

    public string DescribeMissing() =>
        string.IsNullOrWhiteSpace(overrideDirectory)
            ? $"The whisper.cpp library ({LibraryFileName}, v1.9.6 Vulkan build) is not installed. Extract the whisper.cpp Vulkan library " +
              $"build output, including its ggml companion libraries, to '{managedDirectory ?? "a folder"}' or point {DirectoryVariable} at it."
            : $"{DirectoryVariable} is set to '{overrideDirectory}', which has no whisper.cpp library ({LibraryFileName}, v1.9.6 Vulkan " +
              "build). Copy the complete whisper.cpp Vulkan build output there, or clear the variable.";
}
