using Trackdub.Domain;
using Trackdub.Inference.Runtime.TensorRtRtx;

namespace Trackdub.Inference.Runtime.Planning;

/// <summary>Provider classification used when persisted smoke verdicts lack Windows ML policy context.</summary>
public static class SmokeVerdictPolicy
{
    public static bool IsWindowsMlPolicyDependent(ExecutionProviderKind provider) =>
        provider is ExecutionProviderKind.Qnn
            or ExecutionProviderKind.VitisAi
            or ExecutionProviderKind.OpenVinoCatalog
            or ExecutionProviderKind.Migraphx
            or ExecutionProviderKind.AmdGpu;

    /// <summary>
    /// TensorRT-RTX identity for a verdict key, or null when no verdict may be stored or trusted. Only a
    /// TensorRT-RTX verdict depends on the loaded runtime; other providers keep the bundled identity.
    /// </summary>
    public static string? TensorRtRtxIdentityFor(ExecutionProviderKind provider) =>
        provider is ExecutionProviderKind.TensorRTRtx
            ? TensorRtRtxProviderConstants.ActiveFingerprintVersion
            : TensorRtRtxProviderConstants.BundledFingerprintVersion;
}
