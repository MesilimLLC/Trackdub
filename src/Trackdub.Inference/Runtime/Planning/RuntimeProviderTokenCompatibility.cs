using Trackdub.Domain;

namespace Trackdub.Inference.Runtime.Planning;

/// <summary>
/// Manifest / Olive compatibility surface over <see cref="ExecutionProviderTokens"/>.
/// </summary>
public static class RuntimeProviderTokenCompatibility
{
    public static IReadOnlyList<string> AllowedVariantProviderTokens =>
        ExecutionProviderTokens.AcceptedProviderTokens;

    public static bool IsKnownProviderToken(string? token, bool allowAuto = false) =>
        ExecutionProviderTokens.IsKnownProviderToken(token, allowAuto);

    public static bool TryParseProviderToken(string? token, out ExecutionProviderKind provider) =>
        ExecutionProviderTokens.TryParse(token, out provider);

    public static string ToManifestToken(ExecutionProviderKind provider) =>
        ExecutionProviderTokens.ToManifestToken(provider);

    public static bool IsVariantSupportedForProvider(
        IReadOnlyList<string>? supportedProviders,
        ExecutionProviderKind provider) =>
        IsVariantSupportedForProvider(supportedProviders, provider, RuntimePolicyRegistry.Default);

    public static bool IsVariantSupportedForProvider(
        IReadOnlyList<string>? supportedProviders,
        ExecutionProviderKind provider,
        RuntimePolicyRegistry policyRegistry)
    {
        ArgumentNullException.ThrowIfNull(policyRegistry);
        if (supportedProviders is null || supportedProviders.Count == 0)
        {
            return true;
        }

        return supportedProviders.Any(token => TokenMatchesProvider(token, provider, policyRegistry));
    }

    public static bool IsExpectedRuntimeCompatible(string? expectedRuntime, ExecutionProviderKind provider) =>
        IsExpectedRuntimeCompatible(expectedRuntime, provider, RuntimePolicyRegistry.Default);

    public static bool IsExpectedRuntimeCompatible(
        string? expectedRuntime,
        ExecutionProviderKind provider,
        RuntimePolicyRegistry policyRegistry)
    {
        ArgumentNullException.ThrowIfNull(policyRegistry);
        if (string.IsNullOrWhiteSpace(expectedRuntime))
        {
            return true;
        }

        bool sawRecognizedProviderToken = false;
        foreach (string token in expectedRuntime.Split('|', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            if (ExpectedRuntimeTokenMatchesProvider(token, provider, policyRegistry))
            {
                return true;
            }

            sawRecognizedProviderToken |= IsRecognizedExpectedRuntimeProviderToken(token, policyRegistry);
        }

        return !sawRecognizedProviderToken;
    }

    private static bool TokenMatchesProvider(
        string token,
        ExecutionProviderKind provider,
        RuntimePolicyRegistry policyRegistry)
    {
        if (TryParseProviderToken(token, out ExecutionProviderKind parsedProvider) &&
            parsedProvider == provider)
        {
            return true;
        }

        return !string.IsNullOrWhiteSpace(token) &&
               policyRegistry.MatchesVariantProviderToken(token.Trim().ToLowerInvariant(), provider);
    }

    private static bool ExpectedRuntimeTokenMatchesProvider(
        string token,
        ExecutionProviderKind provider,
        RuntimePolicyRegistry policyRegistry)
    {
        if (string.IsNullOrWhiteSpace(token))
        {
            return false;
        }

        return policyRegistry.IsExpectedRuntimeTokenCompatible(token.Trim().ToLowerInvariant(), provider);
    }

    private static bool IsRecognizedExpectedRuntimeProviderToken(
        string token,
        RuntimePolicyRegistry policyRegistry)
    {
        if (string.IsNullOrWhiteSpace(token))
        {
            return false;
        }

        return policyRegistry.IsRecognizedExpectedRuntimeToken(token.Trim().ToLowerInvariant());
    }
}
