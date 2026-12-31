using Trackdub.Contracts;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Ggml.Runtime;

/// <summary>Builds the backend-aware persisted smoke identity shared by the GGML Vulkan lanes.</summary>
public static class GgmlVulkanSmokeVerdicts
{
    /// <summary>
    /// Returns null when the hardware profile has no GPU architecture and driver identity to key the
    /// verdict on. Restoring a matching key would otherwise mark an unverified driver as Verified.
    /// </summary>
    public static SmokeVerdictKey? TryCreateKey(
        string modelRevisionHash,
        HardwareProfile hardwareProfile,
        string backendVersion)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelRevisionHash);
        ArgumentNullException.ThrowIfNull(hardwareProfile);
        ArgumentException.ThrowIfNullOrWhiteSpace(backendVersion);

        if (hardwareProfile.NvidiaGpuArchitecture == NvidiaGpuArchitectureBucket.Unknown ||
            string.IsNullOrWhiteSpace(hardwareProfile.GpuDriverVersion))
        {
            return null;
        }

        return new SmokeVerdictKey(
            modelRevisionHash,
            ExecutionProviderKind.Vulkan,
            hardwareProfile.NvidiaGpuArchitecture,
            hardwareProfile.GpuDriverVersion,
            TrtRtxEpVersion: null,
            OrtRuntimeVersion: null,
            BackendId: RuntimeBackendIds.Ggml,
            BackendVersion: backendVersion,
            VerifiedAcceleration: null,
            ExecutionVerificationLevel: RuntimeExecutionVerificationLevels.SelectedProviderOnly);
    }
}
