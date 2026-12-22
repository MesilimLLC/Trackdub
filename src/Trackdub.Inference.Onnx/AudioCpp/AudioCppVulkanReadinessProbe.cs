using Trackdub.Domain;
using Trackdub.Inference.Onnx.SamAudio;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.AudioCpp;

/// <summary>Reports whether audio.cpp can run on a Vulkan GPU here.</summary>
public interface IAudioCppVulkanReadinessProbe
{
    ExecutionProviderAvailability Probe();
}

/// <summary>
/// Ready only when a GPU is visible to Vulkan and the installed library loads with a supported ABI. It never downloads.
/// </summary>
public sealed class AudioCppVulkanReadinessProbe : IAudioCppVulkanReadinessProbe
{
    /// <summary>Directory name of the audio.cpp library under the component cache.</summary>
    public const string ComponentId = "audiocpp-vulkan";

    /// <summary>Engine families that run on audio.cpp. Vulkan is not offered to any other family.</summary>
    internal static IReadOnlyList<string> EngineFamilies { get; } = [SamAudioVulkanStemSeparationEngine.EngineFamilyName];

    private readonly AudioCppLibraryLocator locator;
    private readonly Func<IReadOnlyList<VulkanDevice>> enumerateDevices;
    private readonly Func<string, string> loadVersion;

    /// <param name="managedDirectory">Component directory the library is installed in when no override is set.</param>
    public AudioCppVulkanReadinessProbe(string? managedDirectory)
        : this(
            AudioCppLibraryLocator.FromEnvironment(managedDirectory),
            VulkanDevices.Enumerate,
            static path => AudioCppNative.Load(path).BuildVersion)
    {
    }

    internal AudioCppVulkanReadinessProbe(
        AudioCppLibraryLocator locator,
        Func<IReadOnlyList<VulkanDevice>> enumerateDevices,
        Func<string, string> loadVersion)
    {
        this.locator = locator;
        this.enumerateDevices = enumerateDevices;
        this.loadVersion = loadVersion;
    }

    public ExecutionProviderAvailability Probe()
    {
        if (locator.Find() is not { } libraryPath)
        {
            return Unavailable(locator.DescribeMissing());
        }

        if (VulkanDevices.Choose(enumerateDevices()) is not { } device)
        {
            return Unavailable("No Vulkan GPU was found. Install the GPU vendor's current driver.");
        }

        try
        {
            string version = loadVersion(libraryPath);
            return new ExecutionProviderAvailability(
                ExecutionProviderKind.Vulkan,
                true,
                $"audio.cpp {version} can use Vulkan on {device.ExpectedName ?? $"device {device.Index}"}.",
                EngineFamilies);
        }
        catch (Exception ex) when (ex is DllNotFoundException or BadImageFormatException or EntryPointNotFoundException or NotSupportedException)
        {
            return Unavailable($"The audio.cpp library at '{libraryPath}' cannot be used: {ex.Message}");
        }
    }

    internal static ExecutionProviderAvailability Unavailable(string detail) =>
        new(ExecutionProviderKind.Vulkan, false, detail, EngineFamilies);
}
