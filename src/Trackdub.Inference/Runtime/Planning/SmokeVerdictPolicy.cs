using System.Runtime.InteropServices;
using Trackdub.Contracts.Diagnostics;
using Trackdub.Domain;

namespace Trackdub.Inference.Runtime.Planning;

/// <summary>Provider classification used when persisted smoke verdicts lack Windows ML policy context.</summary>
public static class SmokeVerdictPolicy
{
    public static string? CoreMlRuntimeIdentity(ExecutionProviderKind? provider, bool strict = false)
    {
        if (provider != ExecutionProviderKind.CoreMl)
        {
            return null;
        }

        string? units = Environment.GetEnvironmentVariable(TrackdubEnvironmentVariables.CoreMlComputeUnits);
        bool neuralEngineRequested = string.Equals(units, "ane", StringComparison.OrdinalIgnoreCase)
            || string.Equals(units, "ane-only", StringComparison.OrdinalIgnoreCase)
            || string.Equals(units, "cpu_and_neural_engine", StringComparison.OrdinalIgnoreCase);
        return $"coreml-v1:{RuntimeInformation.ProcessArchitecture}:{RuntimeInformation.OSDescription}:" +
            $"{(neuralEngineRequested ? "cpu-and-ane" : "default")}:strict={strict}";
    }

    public static bool IsWindowsMlPolicyDependent(ExecutionProviderKind provider) =>
        IsWindowsMlPolicyDependent(provider, RuntimePolicyRegistry.Default);

    public static bool IsWindowsMlPolicyDependent(
        ExecutionProviderKind provider,
        RuntimePolicyRegistry policyRegistry)
    {
        ArgumentNullException.ThrowIfNull(policyRegistry);
        return policyRegistry.IsWindowsMlPolicyDependent(provider);
    }

    /// <summary>These Windows RTX routes can load locally derived graphs outside the source hash.</summary>
    public static bool UsesLocalGraphForWindowsRtx(string? modelId, ExecutionProviderKind provider) =>
        UsesLocalGraphForWindowsRtx(modelId, provider, RuntimePolicyRegistry.Default);

    public static bool UsesLocalGraphForWindowsRtx(
        string? modelId,
        ExecutionProviderKind provider,
        RuntimePolicyRegistry policyRegistry)
    {
        ArgumentNullException.ThrowIfNull(policyRegistry);
        return policyRegistry.UsesLocalGraphForWindowsRtx(modelId, provider);
    }

    /// <summary>
    /// TensorRT-RTX identity for a verdict key, or null when no verdict may be stored or trusted. Only a
    /// TensorRT-RTX verdict depends on the loaded runtime; other providers keep the bundled identity.
    /// </summary>
    public static string? TensorRtRtxIdentityFor(ExecutionProviderKind provider) =>
        TensorRtRtxIdentityFor(provider, RuntimePolicyRegistry.Default);

    public static string? TensorRtRtxIdentityFor(
        ExecutionProviderKind provider,
        RuntimePolicyRegistry policyRegistry)
    {
        ArgumentNullException.ThrowIfNull(policyRegistry);
        return policyRegistry.GetTensorRtRtxIdentity(provider);
    }
}
