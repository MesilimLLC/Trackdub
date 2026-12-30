using Trackdub.Domain;

namespace Trackdub.Inference.Apple;

/// <summary>
/// Maps Apple worker acceleration evidence into portable provider tokens without conflating
/// software backend identity with hardware execution routes.
/// </summary>
public static class AppleNativeExecutionReporting
{
    public static string ResolveRequestedProvider(string provider, string requestedAcceleration)
    {
        if (!string.IsNullOrWhiteSpace(provider) &&
            !string.Equals(provider, "cpu", StringComparison.OrdinalIgnoreCase))
        {
            return provider.Trim();
        }

        return string.IsNullOrWhiteSpace(requestedAcceleration)
            ? "automatic"
            : requestedAcceleration.Trim();
    }

    public static string? ResolveActualProvider(
        bool inferenceSucceeded,
        string? requestedAcceleration,
        AppleWorkerAccelerationEvidence? accel)
    {
        if (!inferenceSucceeded)
        {
            return null;
        }

        if (accel is not null &&
            RuntimeExecutionVerificationLevels.IsRuntimeVerified(accel.VerificationLevel) &&
            !string.IsNullOrWhiteSpace(accel.Verified))
        {
            return PrimaryAccelerationToken(accel.Verified);
        }

        string? planned = accel?.Planned;
        if (string.IsNullOrWhiteSpace(planned))
        {
            return "cpu";
        }

        if (accel is not null &&
            RuntimeExecutionVerificationLevels.IsPlanOnlyEvidence(accel.VerificationLevel))
        {
            return ResolvePlanOnlyActualProvider(planned);
        }

        string? requested = NormalizeAccelerationToken(requestedAcceleration);
        if (requested is "gpu" or "ane" or "npu")
        {
            return ContainsAccelerationToken(planned, requested)
                ? requested
                : ContainsAccelerationToken(planned, "cpu")
                    ? "cpu"
                    : PrimaryAccelerationToken(planned);
        }

        return PrimaryAccelerationToken(planned);
    }

    /// <summary>
    /// Under compile-plan or asset-metadata verification, accelerator routes are not proof of execution.
    /// Prefer the planned CPU fallback when present; otherwise report CPU without implying GPU/ANE ran.
    /// </summary>
    public static string ResolvePlanOnlyActualProvider(string plannedAcceleration)
    {
        if (ContainsAccelerationToken(plannedAcceleration, "cpu"))
        {
            return "cpu";
        }

        return "cpu";
    }

    public static string? TryBuildUnavailableAccelerationCaveat(
        string? requestedAcceleration,
        string? plannedAcceleration)
    {
        string? requested = NormalizeAccelerationToken(requestedAcceleration);
        if (requested is not ("gpu" or "ane" or "npu"))
        {
            return null;
        }

        if (string.IsNullOrWhiteSpace(plannedAcceleration))
        {
            return $"Requested {requested} acceleration is unavailable on this host; compile-plan inspection returned no supported devices.";
        }

        if (ContainsAccelerationToken(plannedAcceleration, requested))
        {
            return null;
        }

        return $"Requested {requested} acceleration is unavailable on this host; MLComputePlan planned devices are '{plannedAcceleration}' (CompilePlanOnly, not runtime-verified).";
    }

    public static string? PrimaryAccelerationToken(string? plannedOrVerified)
    {
        if (string.IsNullOrWhiteSpace(plannedOrVerified))
        {
            return null;
        }

        if (ContainsAccelerationToken(plannedOrVerified, "ane"))
        {
            return "ane";
        }

        if (ContainsAccelerationToken(plannedOrVerified, "gpu"))
        {
            return "gpu";
        }

        if (ContainsAccelerationToken(plannedOrVerified, "cpu"))
        {
            return "cpu";
        }

        return plannedOrVerified.Trim().ToLowerInvariant();
    }

    private static string? NormalizeAccelerationToken(string? value)
    {
        if (string.IsNullOrWhiteSpace(value))
        {
            return null;
        }

        return value.Trim().ToLowerInvariant() switch
        {
            "automatic" => "automatic",
            "npu" => "ane",
            _ => value.Trim().ToLowerInvariant(),
        };
    }

    private static bool ContainsAccelerationToken(string haystack, string token)
    {
        foreach (string part in haystack.Split('+', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            if (string.Equals(part, token, StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }

        return false;
    }
}
