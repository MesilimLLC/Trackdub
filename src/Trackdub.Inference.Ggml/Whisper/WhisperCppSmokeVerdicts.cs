using Trackdub.Contracts;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Ggml.Whisper;

/// <summary>Builds the backend-aware persisted smoke identity for the whisper.cpp Vulkan lane.</summary>
public static class WhisperCppSmokeVerdicts
{
    public static SmokeVerdictKey CreateKey(
        string modelRevisionHash,
        HardwareProfile hardwareProfile,
        string backendVersion)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelRevisionHash);
        ArgumentNullException.ThrowIfNull(hardwareProfile);
        ArgumentException.ThrowIfNullOrWhiteSpace(backendVersion);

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
