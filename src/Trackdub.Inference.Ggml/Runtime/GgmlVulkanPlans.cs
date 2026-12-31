using Trackdub.Contracts;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Ggml.Runtime;

internal static class GgmlVulkanPlans
{
    /// <summary>Marks a manifest plan as GGML-native and restores only a verdict recorded for this native build.</summary>
    public static async Task<StageRuntimePlan> StampAsync(
        StageRuntimePlan plan,
        string? backendVersion,
        ISmokeVerdictStore? smokeVerdictStore,
        IHardwareProfileProvider? hardwareProfileProvider,
        CancellationToken cancellationToken)
    {
        StageRuntimePlan stamped = plan with
        {
            BackendId = RuntimeBackendIds.Ggml,
            BackendVersion = backendVersion,
            // RuntimePlanner's legacy ONNX-shaped Vulkan verdict is not evidence for this backend.
            Status = plan.Status is StageRuntimePlanStatus.Verified ? StageRuntimePlanStatus.Ready : plan.Status,
            RequestedAcceleration = RuntimeAccelerationKind.Gpu,
            PlannedAcceleration = plan.ExecutionProvider is ExecutionProviderKind.Vulkan
                ? RuntimeAccelerationKind.Gpu
                : plan.PlannedAcceleration,
            VerifiedAcceleration = null,
            ExecutionVerificationLevel = RuntimeExecutionVerificationLevels.SelectedProviderOnly,
        };
        if (!stamped.IsRunnable() ||
            smokeVerdictStore is null ||
            hardwareProfileProvider is null ||
            string.IsNullOrWhiteSpace(stamped.ModelRevisionHash) ||
            string.IsNullOrWhiteSpace(stamped.BackendVersion))
        {
            return stamped;
        }

        HardwareProfile hardwareProfile = await hardwareProfileProvider
            .GetCurrentAsync(cancellationToken)
            .ConfigureAwait(false);
        SmokeVerdictKey? key = GgmlVulkanSmokeVerdicts.TryCreateKey(
            stamped.ModelRevisionHash,
            hardwareProfile,
            stamped.BackendVersion);
        return key is not null && smokeVerdictStore.IsVerified(key)
            ? stamped with { Status = StageRuntimePlanStatus.Verified }
            : stamped;
    }
}
