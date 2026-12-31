using Trackdub.Domain;
using Trackdub.Inference.Ggml.Vulkan;
using Trackdub.Inference.Ggml.SamAudio;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Ggml.AudioCpp;

/// <summary>Reports whether audio.cpp can run on a Vulkan GPU here.</summary>
public interface IAudioCppVulkanReadinessProbe
{
    ExecutionProviderAvailability Probe();

    /// <summary>The installed library's build version, or null when none can be loaded.</summary>
    string? TryReadInstalledVersion();
}

/// <summary>
/// Ready only when a GPU is visible to Vulkan and the installed library loads with a supported ABI. It never downloads.
/// The C API cannot list a build's backends, so a build without Vulkan is only found out when a session is opened.
/// </summary>
public sealed class AudioCppVulkanReadinessProbe : IAudioCppVulkanReadinessProbe
{
    /// <summary>Directory name of the audio.cpp library under the component cache.</summary>
    public const string ComponentId = "audiocpp-vulkan";

    /// <summary>Engine families that run on audio.cpp. Vulkan is not offered to any other family.</summary>
    internal static IReadOnlyList<string> EngineFamilies { get; } = [SamAudioVulkanStemSeparationEngine.EngineFamilyName];

    private readonly AudioCppLibraryLocator locator;
    private readonly Func<VulkanDeviceChoice?> chooseDevice;
    private readonly Func<string, string> loadVersion;

    /// <param name="managedDirectory">Component directory the library is installed in when no override is set.</param>
    public AudioCppVulkanReadinessProbe(string? managedDirectory)
        : this(
            AudioCppLibraryLocator.FromEnvironment(managedDirectory),
            static () => VulkanDevices.Choose(VulkanDevices.Enumerate(), VulkanDeviceRouting.Automatic),
            static path => AudioCppNative.Load(path).BuildVersion)
    {
    }

    internal AudioCppVulkanReadinessProbe(
        AudioCppLibraryLocator locator,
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
            string version = loadVersion(libraryPath);
            return new ExecutionProviderAvailability(
                ExecutionProviderKind.Vulkan,
                true,
                $"audio.cpp {version} is installed and Vulkan sees {device.ExpectedName ?? $"device {device.Index}"}. " +
                "The first run checks that this build supports Vulkan.",
                EngineFamilies);
        }
        catch (Exception ex) when (ex is DllNotFoundException or BadImageFormatException or EntryPointNotFoundException or NotSupportedException or InvalidOperationException)
        {
            return Unavailable($"The audio.cpp library at '{libraryPath}' cannot be used: {ex.Message}");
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
            return loadVersion(libraryPath);
        }
        catch (Exception ex) when (ex is DllNotFoundException or BadImageFormatException or EntryPointNotFoundException or NotSupportedException or InvalidOperationException)
        {
            return null;
        }
    }

    internal static ExecutionProviderAvailability Unavailable(string detail) =>
        new(ExecutionProviderKind.Vulkan, false, detail, EngineFamilies);
}
