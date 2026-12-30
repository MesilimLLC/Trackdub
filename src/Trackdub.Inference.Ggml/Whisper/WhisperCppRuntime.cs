using Trackdub.Domain;
using Trackdub.Inference.Ggml.Vulkan;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Ggml.Whisper;

/// <summary>
/// Opens whisper.cpp on the Vulkan GPU the plan names. Exclusions are read when the model is opened, not taken from
/// the plan, because a GPU can fail in an earlier stage after the plan was made.
/// </summary>
public sealed class WhisperCppRuntime : IWhisperCppRuntime
{
    /// <summary>Manual ggml device-number override for the whisper.cpp lane.</summary>
    public const string DeviceOverrideVariable = "TRACKDUB_WHISPERCPP_DEVICE";

    private readonly WhisperCppLibraryLocator locator;
    private readonly IDeviceEnumerator? deviceEnumerator;
    private readonly IPipelineDeviceExclusionProvider? exclusionProvider;

    public WhisperCppRuntime(
        string? managedDirectory,
        IDeviceEnumerator? deviceEnumerator = null,
        IPipelineDeviceExclusionProvider? exclusionProvider = null)
        : this(WhisperCppLibraryLocator.FromEnvironment(managedDirectory), deviceEnumerator, exclusionProvider)
    {
    }

    internal WhisperCppRuntime(
        WhisperCppLibraryLocator locator,
        IDeviceEnumerator? deviceEnumerator = null,
        IPipelineDeviceExclusionProvider? exclusionProvider = null)
    {
        this.locator = locator;
        this.deviceEnumerator = deviceEnumerator;
        this.exclusionProvider = exclusionProvider;
    }


    internal static VulkanDeviceChoice? ChooseDevice(VulkanDeviceRouting routing) =>
        VulkanDevices.Choose(
            VulkanDevices.Enumerate(),
            Environment.GetEnvironmentVariable(DeviceOverrideVariable),
            Environment.GetEnvironmentVariable(VulkanDevices.VisibleDevicesVariable),
            routing);

    public async Task<IWhisperCppSession> OpenAsync(
        string modelPath,
        int? plannedDeviceIndex,
        bool strictAdmission,
        CancellationToken cancellationToken = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);

        IReadOnlyList<DeviceEntry> entries = deviceEnumerator is null
            ? []
            : await deviceEnumerator.GetDevicesAsync(cancellationToken).ConfigureAwait(false);
        DeviceExclusionSet? exclusions = exclusionProvider?.CurrentExclusions;
        VulkanDeviceRouting routing = new(
            entries.FirstOrDefault(entry => entry.DeviceIndex == plannedDeviceIndex),
            [.. entries.Where(entry =>
                exclusions?.IsExcluded(entry.DeviceIndex) == true && entry.Kind is DeviceKind.DiscreteGpu or DeviceKind.IntegratedGpu)],
            StrictAdmission: strictAdmission);

        VulkanDeviceChoice device = ChooseDevice(routing)
            ?? throw new InvalidOperationException(
                ChooseDevice(VulkanDeviceRouting.Automatic) is null
                    ? "No Vulkan GPU was found."
                    : "Every Vulkan GPU is excluded for this run after a failure, or cannot be told apart from one that is.");
        cancellationToken.ThrowIfCancellationRequested();

        string libraryPath = locator.Find() ?? throw new InvalidOperationException(locator.DescribeMissing());
        WhisperCppNative native = WhisperCppNative.Load(libraryPath);
        return WhisperCppNativeSession.Open(native, modelPath, device);
    }
}
