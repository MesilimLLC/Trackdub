using Trackdub.Domain;
using Trackdub.Inference.Ggml.AudioCpp;
using Trackdub.Inference.Ggml.Vulkan;
using Trackdub.Inference.Onnx.AudioCpp;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.Tests.AudioCpp;

public sealed class AudioCppVulkanReadinessProbeTests : IDisposable
{
    private static readonly VulkanDevice Card = new("Radeon RX 7800 XT", VulkanDeviceType.DiscreteGpu);

    private readonly string directory = Directory.CreateDirectory(Path.Join(Path.GetTempPath(), Guid.NewGuid().ToString("N"))).FullName;

    public void Dispose() => Directory.Delete(directory, recursive: true);

    [Fact]
    public void A_library_and_a_gpu_make_vulkan_available_to_sam_audio_only()
    {
        InstallLibrary("audio-lib", "libs");

        ExecutionProviderAvailability result = Probe([Card], static _ => "0.9.9");

        Assert.True(result.IsAvailable);
        Assert.Equal(ExecutionProviderKind.Vulkan, result.Provider);
        Assert.Equal(["sam-audio-vulkan"], result.EngineFamilies);
        Assert.Contains(Card.Name, result.Detail, StringComparison.Ordinal);
    }

    [Fact]
    public void A_missing_library_says_where_to_put_it()
    {
        ExecutionProviderAvailability result = Probe([Card], static _ => throw new InvalidOperationException("must not load"));

        Assert.False(result.IsAvailable);
        Assert.Contains(directory, result.Detail, StringComparison.Ordinal);
        Assert.Contains(AudioCppLibraryLocator.DirectoryVariable, result.Detail, StringComparison.Ordinal);
    }

    [Fact]
    public void No_gpu_makes_it_unavailable()
    {
        InstallLibrary();

        Assert.False(Probe([], static _ => "0.9.9").IsAvailable);
    }

    [Fact]
    public void A_file_that_is_not_the_library_makes_it_unavailable()
    {
        InstallLibrary();

        ExecutionProviderAvailability result = Probe([Card], static path => AudioCppNative.Load(path).BuildVersion);

        Assert.False(result.IsAvailable);
        Assert.Contains("cannot be used", result.Detail, StringComparison.Ordinal);
    }

    [Fact]
    public void A_rejected_library_is_unloaded_so_it_can_be_replaced()
    {
        // Only Windows locks a loaded library's file.
        Assert.SkipUnless(OperatingSystem.IsWindows(), "Windows only.");
        string library = Path.Join(directory, AudioCppLibraryLocator.LibraryFileName);
        File.Copy(Path.Join(Environment.SystemDirectory, "version.dll"), library);

        ExecutionProviderAvailability result = Probe([Card], static path => AudioCppNative.Load(path).BuildVersion);

        Assert.False(result.IsAvailable);
        File.Delete(library);
    }

    [Fact]
    public void The_override_directory_replaces_the_managed_one()
    {
        InstallLibrary();
        string empty = Directory.CreateDirectory(Path.Join(directory, "override")).FullName;

        AudioCppLibraryLocator locator = new(directory, empty);

        Assert.Null(locator.Find());
        Assert.Contains($"'{empty}'", locator.DescribeMissing(), StringComparison.Ordinal);
    }

    private void InstallLibrary(params string[] subdirectories)
    {
        string target = Directory.CreateDirectory(Path.Join([directory, .. subdirectories])).FullName;
        File.WriteAllText(Path.Join(target, AudioCppLibraryLocator.LibraryFileName), "not a library");
    }

    private ExecutionProviderAvailability Probe(IReadOnlyList<VulkanDevice> devices, Func<string, string> loadVersion) =>
        new AudioCppVulkanReadinessProbe(new AudioCppLibraryLocator(directory, null), () => VulkanDevices.Choose(devices, null, null, VulkanDeviceRouting.Automatic), loadVersion).Probe();
}
