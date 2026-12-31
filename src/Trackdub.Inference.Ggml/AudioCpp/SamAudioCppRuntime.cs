using Trackdub.Domain;
using Trackdub.Inference.Ggml.Vulkan;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Ggml.AudioCpp;

/// <summary>
/// Opens SAM-Audio on the GPU the plan names. Exclusions are read when the model is opened, not taken from the plan, because
/// a GPU can fail in an earlier stage after the plan was made.
/// </summary>
internal sealed class SamAudioCppRuntime(
    IAudioCppVulkanHost host,
    IDeviceEnumerator? deviceEnumerator = null,
    IPipelineDeviceExclusionProvider? exclusionProvider = null) : ISamAudioCppRuntime
{
    public async Task<ISamAudioCppSession> OpenAsync(string modelPath, int? plannedDeviceIndex, bool strictAdmission, CancellationToken cancellationToken)
    {
        IReadOnlyList<DeviceEntry> entries = deviceEnumerator is null
            ? []
            : await deviceEnumerator.GetDevicesAsync(cancellationToken).ConfigureAwait(false);
        DeviceExclusionSet? exclusions = exclusionProvider?.CurrentExclusions;
        VulkanDeviceRouting routing = new(
            entries.FirstOrDefault(entry => entry.DeviceIndex == plannedDeviceIndex),
            [.. entries.Where(entry =>
                exclusions?.IsExcluded(entry.DeviceIndex) == true && entry.Kind is DeviceKind.DiscreteGpu or DeviceKind.IntegratedGpu)],
            StrictAdmission: strictAdmission);

        IReadOnlyList<VulkanDevice> devices = host.Devices();
        VulkanDeviceChoice device = VulkanDevices.Choose(devices, routing)
            ?? throw new InvalidOperationException(
                VulkanDevices.Choose(devices, VulkanDeviceRouting.Automatic) is null
                    ? "No Vulkan GPU was found."
                    : "Every Vulkan GPU is excluded for this run after a failure, or cannot be told apart from one that is.");
        cancellationToken.ThrowIfCancellationRequested();
        return host.Open(modelPath, device);
    }
}
