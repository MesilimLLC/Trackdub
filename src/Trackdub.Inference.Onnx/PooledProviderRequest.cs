using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx;

/// <summary>
/// The provider a pooled session is requested on and how strictly that request binds. Value
/// equality lets a pinned session decide whether it still matches a new request.
/// </summary>
internal readonly record struct PooledProviderRequest(
    ExecutionProviderKind Provider,
    bool AllowTrtInitFallback = true,
    bool HasExplicitProviderPreference = false,
    string? ModelId = null,
    string? Variant = null,
    int? DeviceIndex = null,
    DeviceKind? PlannedDeviceKind = null,
    uint? HardwareVendorId = null,
    uint? HardwareDeviceId = null,
    string? HardwareBindingKey = null,
    long? AdapterLuid = null,
    bool RequirePreferredExecutionProvider = false)
{
    public static PooledProviderRequest ForPlan(StageRuntimePlan plan) => new(
        plan.ExecutionProvider ?? ExecutionProviderKind.Cpu,
        !plan.RequirePreferredExecutionProvider,
        plan.HasExplicitProviderPreference,
        plan.ModelId,
        plan.Variant,
        plan.DeviceIndex,
        plan.PlannedDeviceKind,
        plan.HardwareVendorId,
        plan.HardwareDeviceId,
        plan.HardwareBindingKey,
        plan.AdapterLuid,
        plan.RequirePreferredExecutionProvider);

    public static PooledProviderRequest ForPlan(ExecutionProviderSmokeTestRequest request) => new(
        request.ExecutionProvider,
        !request.RequirePreferredExecutionProvider,
        request.HasExplicitProviderPreference,
        request.ModelId,
        request.Variant,
        request.DeviceIndex,
        request.PlannedDeviceKind,
        request.HardwareVendorId,
        request.HardwareDeviceId,
        request.HardwareBindingKey,
        request.AdapterLuid,
        request.RequirePreferredExecutionProvider);

    public OnnxExecutionSessionFactory.PooledSessionRequest ToSessionRequest(
        string engineFamily,
        CancellationToken cancellationToken) =>
        new()
        {
            EngineFamily = engineFamily,
            Provider = Provider,
            CancellationToken = cancellationToken,
            AllowTrtInitFallback = AllowTrtInitFallback,
            HasExplicitProviderPreference = HasExplicitProviderPreference,
            ModelId = ModelId,
            Variant = Variant,
            DeviceIndex = DeviceIndex,
            PlannedDeviceKind = PlannedDeviceKind,
            HardwareVendorId = HardwareVendorId,
            HardwareDeviceId = HardwareDeviceId,
            HardwareBindingKey = HardwareBindingKey,
            AdapterLuid = AdapterLuid,
            RequirePreferredExecutionProvider = RequirePreferredExecutionProvider,
        };
}
