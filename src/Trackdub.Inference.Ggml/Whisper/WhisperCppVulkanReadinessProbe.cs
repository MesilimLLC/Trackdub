using Trackdub.Domain;
using Trackdub.Inference.Ggml.Vulkan;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Ggml.Whisper;

/// <summary>Reports whether whisper.cpp can run on a Vulkan GPU here.</summary>
public interface IWhisperCppVulkanReadinessProbe
{
    ExecutionProviderAvailability Probe();

    string? TryReadInstalledVersion();
}

/// <summary>
/// Ready only when a GPU is visible to Vulkan and the installed whisper.cpp library has exactly the pinned
/// version. It never downloads. Context creation still proves that the build has a usable Vulkan backend.
/// </summary>
public sealed class WhisperCppVulkanReadinessProbe : IWhisperCppVulkanReadinessProbe
{
    /// <summary>Directory name of the whisper.cpp library under the component cache.</summary>
    public const string ComponentId = "whispercpp-vulkan";

    internal static IReadOnlyList<string> EngineFamilies { get; } = [WhisperCppAudioTranscriptionEngine.EngineFamilyName];

    private readonly WhisperCppLibraryLocator locator;
    private readonly Func<VulkanDeviceChoice?> chooseDevice;
    private readonly Func<string, string> loadVersion;
    private readonly object versionGate = new();
    private (string Path, string Version)? installedVersion;

    public WhisperCppVulkanReadinessProbe(string? managedDirectory)
        : this(
            WhisperCppLibraryLocator.FromEnvironment(managedDirectory),
            static () => WhisperCppRuntime.ChooseDevice(VulkanDeviceRouting.Automatic),
            static path => WhisperCppNative.Load(path).Version)
    {
    }

    internal WhisperCppVulkanReadinessProbe(
        WhisperCppLibraryLocator locator,
        Func<VulkanDeviceChoice?> chooseDevice,
        Func<string, string> loadVersion)
    {
        this.locator = locator;
        this.chooseDevice = chooseDevice;
        this.loadVersion = loadVersion;
    }

    public ExecutionProviderAvailability Probe()
    {
        if (locator.Find() is not { } libraryPath)
        {
            return Unavailable(locator.DescribeMissing());
        }

        if (chooseDevice() is not { } device)
        {
            return Unavailable("No Vulkan GPU was found. Install the GPU vendor's current driver.");
        }

        try
        {
            string version = ReadVersion(libraryPath);
            return new ExecutionProviderAvailability(
                ExecutionProviderKind.Vulkan,
                true,
                $"whisper.cpp {version} is installed and Vulkan sees {device.ExpectedName ?? $"device {device.Index}"}. " +
                "The first model open checks that this build supports Vulkan.",
                EngineFamilies);
        }
        catch (Exception ex) when (ex is DllNotFoundException or BadImageFormatException or EntryPointNotFoundException or NotSupportedException or InvalidOperationException)
        {
            return Unavailable($"The whisper.cpp library at '{libraryPath}' cannot be used: {ex.Message}");
        }
    }

    public string? TryReadInstalledVersion()
    {
        if (locator.Find() is not { } libraryPath)
        {
            return null;
        }

        try
        {
            return ReadVersion(libraryPath);
        }
        catch (Exception ex) when (ex is DllNotFoundException or BadImageFormatException or EntryPointNotFoundException or NotSupportedException or InvalidOperationException)
        {
            return null;
        }
    }

    internal static ExecutionProviderAvailability Unavailable(string detail) =>
        new(ExecutionProviderKind.Vulkan, false, detail, EngineFamilies);

    private string ReadVersion(string libraryPath)
    {
        lock (versionGate)
        {
            if (installedVersion is { } cached && cached.Path.Equals(libraryPath, StringComparison.OrdinalIgnoreCase))
            {
                return cached.Version;
            }

            string version = loadVersion(libraryPath);
            installedVersion = (libraryPath, version);
            return version;
        }
    }
}
