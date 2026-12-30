namespace Trackdub.Domain;

/// <summary>
/// Canonical software-backend identifiers. Backend identity is strictly orthogonal to hardware
/// acceleration: <see cref="AppleNative"/> never implies ANE, GPU, or CPU execution on its own.
/// </summary>
public static class RuntimeBackendIds
{
    public const string Onnx = "onnx";
    public const string AppleNative = "apple-native";
    public const string Ggml = "ggml";

    /// <summary>
    /// Normalizes a backend identifier, defaulting missing values to <see cref="Onnx"/> so
    /// legacy reports, plans, and verdicts retain their original identity.
    /// </summary>
    public static string Normalize(string? backendId) =>
        string.IsNullOrWhiteSpace(backendId)
            ? Onnx
            : backendId.Trim().ToLowerInvariant();

    public static bool IsOnnx(string? backendId) =>
        string.Equals(Normalize(backendId), Onnx, StringComparison.OrdinalIgnoreCase);

    public static bool IsAppleNative(string? backendId) =>
        string.Equals(Normalize(backendId), AppleNative, StringComparison.OrdinalIgnoreCase);

    public static bool IsGgml(string? backendId) =>
        string.Equals(Normalize(backendId), Ggml, StringComparison.OrdinalIgnoreCase);
}

/// <summary>
/// Hardware acceleration route vocabulary orthogonal to <see cref="ExecutionProviderKind"/>.
/// </summary>
public enum RuntimeAccelerationKind
{
    Automatic = 0,
    Cpu = 1,
    Gpu = 2,
    Ane = 3,
    Npu = 4,
    Other = 5,
}

/// <summary>
/// Distinguishes runtime-attested accelerator execution from provider-selection, asset-metadata,
/// and compile-plan signals. Asset inspection and <c>MLComputePlan</c> are planned-only signals
/// and must never be upgraded to runtime verification.
/// </summary>
public static class RuntimeExecutionVerificationLevels
{
    public const string SelectedProviderOnly = "SelectedProviderOnly";
    public const string PerOperatorPartitionVerified = "PerOperatorPartitionVerified";
    public const string AssetMetadataOnly = "AssetMetadataOnly";
    public const string CompilePlanOnly = "CompilePlanOnly";
    public const string RuntimeAttested = "RuntimeAttested";
    public const string Unverified = "Unverified";

    public static bool IsRuntimeVerified(string? verificationLevel) =>
        string.Equals(verificationLevel, PerOperatorPartitionVerified, StringComparison.OrdinalIgnoreCase) ||
        string.Equals(verificationLevel, RuntimeAttested, StringComparison.OrdinalIgnoreCase);

    public static bool IsPlanOnlyEvidence(string? verificationLevel) =>
        string.Equals(verificationLevel, AssetMetadataOnly, StringComparison.OrdinalIgnoreCase) ||
        string.Equals(verificationLevel, CompilePlanOnly, StringComparison.OrdinalIgnoreCase);
}

/// <summary>
/// Orthogonal acceleration evidence separating requested route, compile/asset plan, and
/// runtime-verified execution. Unavailable runtime proof remains <see langword="null"/>.
/// </summary>
public sealed record RuntimeAccelerationEvidence(
    RuntimeAccelerationKind? RequestedAcceleration = null,
    RuntimeAccelerationKind? PlannedAcceleration = null,
    RuntimeAccelerationKind? VerifiedAcceleration = null,
    string? VerificationLevel = null,
    string? Detail = null)
{
    /// <summary>
    /// Creates planned-only evidence from OS asset inspection or <c>MLComputePlan</c>.
    /// <see cref="VerifiedAcceleration"/> is always <see langword="null"/>.
    /// </summary>
    public static RuntimeAccelerationEvidence FromPlannedEvidence(
        RuntimeAccelerationKind? requestedAcceleration,
        RuntimeAccelerationKind? plannedAcceleration,
        string verificationLevel,
        string? detail = null)
    {
        if (!RuntimeExecutionVerificationLevels.IsPlanOnlyEvidence(verificationLevel))
        {
            throw new ArgumentException(
                $"Planned-only acceleration evidence requires '{RuntimeExecutionVerificationLevels.AssetMetadataOnly}' or '{RuntimeExecutionVerificationLevels.CompilePlanOnly}'.",
                nameof(verificationLevel));
        }

        return new RuntimeAccelerationEvidence(
            RequestedAcceleration: requestedAcceleration,
            PlannedAcceleration: plannedAcceleration,
            VerifiedAcceleration: null,
            VerificationLevel: verificationLevel,
            Detail: detail);
    }

    /// <summary>
    /// Creates unverified acceleration evidence from UMA capacity or memory-admission telemetry.
    /// Unified-memory capacity/admission never proves accelerator execution, so
    /// <see cref="VerifiedAcceleration"/> is always <see langword="null"/>.
    /// </summary>
    public static RuntimeAccelerationEvidence FromUmaTelemetryOnly(
        RuntimeAccelerationKind? requestedAcceleration,
        string? detail = null) =>
        new(
            RequestedAcceleration: requestedAcceleration,
            PlannedAcceleration: null,
            VerifiedAcceleration: null,
            VerificationLevel: RuntimeExecutionVerificationLevels.Unverified,
            Detail: detail);

    /// <summary>
    /// Returns <see langword="true"/> only when <see cref="VerifiedAcceleration"/> is consistent
    /// with <see cref="VerificationLevel"/> (non-null verified acceleration requires runtime verification).
    /// </summary>
    public bool HasConsistentVerification =>
        VerifiedAcceleration is null ||
        RuntimeExecutionVerificationLevels.IsRuntimeVerified(VerificationLevel);
}
