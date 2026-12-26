using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Runtime.Planning;

public sealed record RuntimeProviderGuardContext(
    string? EngineFamily,
    ExecutionProviderKind Provider,
    bool IsMacOs,
    bool IsAppleSilicon,
    int OsMajorVersion,
    bool RequirePreferredExecutionProvider,
    string? ComputeUnitsOverride = null);

public sealed record RuntimeProviderGuardDecision(
    ExecutionProviderKind SelectedProvider,
    string? RequestedProviderOverride,
    string? FallbackDetail,
    bool ThrowNotSupported = false,
    string? RefusalMessage = null);

public interface IRuntimeProviderPolicyContributor
{
    string BackendId { get; }

    int Priority { get; }

    IReadOnlyList<ExecutionProviderKind> DefaultProviderOrder { get; }

    IReadOnlyList<ExecutionProviderKind> SupportedProviders { get; }

    bool? IsAutomaticProviderForPlatform(ExecutionProviderKind provider, bool isWindows) => null;

    bool IsHostFatalPairing(string? engineFamily, ExecutionProviderKind provider, bool isWindows) => false;

    bool IsWindowsMlPolicyDependent(ExecutionProviderKind provider) => false;

    bool UsesLocalGraphForWindowsRtx(string? modelId, ExecutionProviderKind provider) => false;

    string? GetTensorRtRtxIdentity(ExecutionProviderKind provider) => null;

    string? GetRequiredVariantAliasForProvider(
        BundledModelManifestEntry entry,
        ExecutionProviderKind provider,
        HardwareProfile hardwareProfile) => null;

    RuntimePlanFallback? DescribeProviderExportSkip(
        BundledModelManifestEntry entry,
        ExecutionProviderKind provider,
        HardwareProfile hardwareProfile,
        string? requestedVariantAlias,
        RuntimePlanFallback? cacheFailure) => null;

    RuntimeProviderGuardDecision? EvaluateRuntimeProviderGuard(RuntimeProviderGuardContext context) => null;

    bool MatchesVariantProviderToken(string normalizedToken, ExecutionProviderKind provider) => false;

    bool IsExpectedRuntimeTokenCompatible(string normalizedToken, ExecutionProviderKind provider) => false;

    bool IsRecognizedExpectedRuntimeToken(string normalizedToken) => false;

    IReadOnlyList<ExecutionProviderKind> GetMacDeviceSupportedProviders(DeviceKind deviceKind) => [];
}
