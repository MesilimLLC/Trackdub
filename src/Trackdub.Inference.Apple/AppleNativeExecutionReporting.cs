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
        AppleWorkerAccelerationEvidence? accel,
        bool cpuOnlyConfigurationEnforced = false)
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

        string? requested = NormalizeAccelerationToken(requestedAcceleration);
        if (cpuOnlyConfigurationEnforced && requested is "cpu")
        {
            return "cpu";
        }

        string? planned = accel?.Planned;
        if (accel is null ||
            string.IsNullOrWhiteSpace(planned) ||
            RuntimeExecutionVerificationLevels.IsPlanOnlyEvidence(accel.VerificationLevel))
        {
            return null;
        }

        if (requested is "gpu" or "ane")
        {
            return ContainsAccelerationToken(planned, requested)
                ? requested
                : ContainsAccelerationToken(planned, "cpu")
                    ? "cpu"
                    : PrimaryAccelerationToken(planned);
        }

        return PrimaryAccelerationToken(planned);
    }

    public static string? TryBuildUnavailableAccelerationCaveat(
        string? requestedAcceleration,
        string? plannedAcceleration,
        string? verificationLevel = null)
    {
        string? requested = NormalizeAccelerationToken(requestedAcceleration);
        if (requested is not ("gpu" or "ane"))
        {
            return null;
        }

        if (ContainsAccelerationToken(plannedAcceleration, requested))
        {
            return null;
        }

        if (string.IsNullOrWhiteSpace(plannedAcceleration))
        {
            return $"Requested {requested} acceleration could not be checked; acceleration evidence was unavailable.";
        }

        if (string.Equals(
                verificationLevel,
                RuntimeExecutionVerificationLevels.AssetMetadataOnly,
                StringComparison.OrdinalIgnoreCase))
        {
            return null;
        }

        string evidenceKind = string.IsNullOrWhiteSpace(verificationLevel)
            ? RuntimeExecutionVerificationLevels.CompilePlanOnly
            : verificationLevel.Trim();
        return $"Requested {requested} acceleration is unavailable on this host; planned devices are '{plannedAcceleration}' ({evidenceKind}, not runtime-verified).";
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

    private static bool ContainsAccelerationToken(string? haystack, string token)
    {
        if (string.IsNullOrWhiteSpace(haystack))
        {
            return false;
        }

        foreach (string part in haystack.Split(
                     ['+', '_'],
                     StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            if (string.Equals(part, token, StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }

        return false;
    }
}
