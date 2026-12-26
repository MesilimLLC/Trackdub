using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Runtime.Planning;

public sealed class RuntimePolicyRegistry
{
    private readonly object sync = new();
    private readonly List<IRuntimeProviderPolicyContributor> providerContributors = [];
    private readonly List<IRuntimeEngineFamilyPolicyContributor> engineFamilyContributors = [];
    private long revision;

    private IReadOnlyList<ExecutionProviderKind>? cachedDefaultProviderOrder;
    private IReadOnlyList<ExecutionProviderKind>? cachedSupportedProviders;
    private IReadOnlyDictionary<RuntimeStage, StageRuntimeRequirements>? cachedStageRequirements;

    public static RuntimePolicyRegistry Default { get; } = new();

    public RuntimePolicyRegistry()
    {
    }

    public RuntimePolicyRegistry(
        IEnumerable<IRuntimeProviderPolicyContributor> providerContributors,
        IEnumerable<IRuntimeEngineFamilyPolicyContributor> engineFamilyContributors)
    {
        ArgumentNullException.ThrowIfNull(providerContributors);
        ArgumentNullException.ThrowIfNull(engineFamilyContributors);

        lock (sync)
        {
            foreach (IRuntimeProviderPolicyContributor contributor in providerContributors)
            {
                AddProviderContributorCore(contributor, allowDuplicateIdempotent: false);
            }

            foreach (IRuntimeEngineFamilyPolicyContributor contributor in engineFamilyContributors)
            {
                AddEngineFamilyContributorCore(contributor, allowDuplicateIdempotent: false);
            }

            SortLocked();
            if (this.providerContributors.Count > 0 || this.engineFamilyContributors.Count > 0)
            {
                revision = 1;
            }
        }
    }

    public event Action? Changed;

    public long Revision
    {
        get
        {
            lock (sync)
            {
                return revision;
            }
        }
    }

    public IReadOnlyList<ExecutionProviderKind> DefaultProviderOrder
    {
        get
        {
            lock (sync)
            {
                return cachedDefaultProviderOrder ??= BuildProviderList(
                    providerContributors,
                    static c => c.DefaultProviderOrder);
            }
        }
    }

    public IReadOnlyList<ExecutionProviderKind> SupportedProviders
    {
        get
        {
            lock (sync)
            {
                return cachedSupportedProviders ??= BuildProviderList(
                    providerContributors,
                    static c => c.SupportedProviders);
            }
        }
    }

    public IReadOnlyDictionary<RuntimeStage, StageRuntimeRequirements> StageRequirements
    {
        get
        {
            lock (sync)
            {
                return cachedStageRequirements ??= BuildStageRequirements(
                    engineFamilyContributors,
                    DefaultProviderOrderLocked());
            }
        }
    }

    public static void RegisterDefaultProviderContributor(IRuntimeProviderPolicyContributor contributor) =>
        Default.RegisterProviderContributor(contributor, allowDuplicateIdempotent: true);

    public static void RegisterDefaultEngineFamilyContributor(IRuntimeEngineFamilyPolicyContributor contributor) =>
        Default.RegisterEngineFamilyContributor(contributor, allowDuplicateIdempotent: true);

    public void RegisterProviderContributor(
        IRuntimeProviderPolicyContributor contributor,
        bool allowDuplicateIdempotent = false)
    {
        Action? handler;
        lock (sync)
        {
            if (!AddProviderContributorCore(contributor, allowDuplicateIdempotent))
            {
                return;
            }

            SortLocked();
            InvalidateLocked();
            handler = Changed;
        }

        handler?.Invoke();
    }

    public void RegisterEngineFamilyContributor(
        IRuntimeEngineFamilyPolicyContributor contributor,
        bool allowDuplicateIdempotent = false)
    {
        Action? handler;
        lock (sync)
        {
            if (!AddEngineFamilyContributorCore(contributor, allowDuplicateIdempotent))
            {
                return;
            }

            SortLocked();
            InvalidateLocked();
            handler = Changed;
        }

        handler?.Invoke();
    }

    public void Invalidate()
    {
        Action? handler;
        lock (sync)
        {
            InvalidateLocked();
            handler = Changed;
        }

        handler?.Invoke();
    }

    public bool IsAutomaticProviderForPlatform(ExecutionProviderKind provider, bool isWindows)
    {
        foreach (IRuntimeProviderPolicyContributor contributor in SnapshotProviders())
        {
            if (contributor.IsAutomaticProviderForPlatform(provider, isWindows) is bool result)
            {
                return result;
            }
        }

        return true;
    }

    public bool IsHostFatalPairing(string? engineFamily, ExecutionProviderKind provider, bool isWindows) =>
        SnapshotProviders().Any(c => c.IsHostFatalPairing(engineFamily, provider, isWindows));

    public bool IsWindowsMlPolicyDependent(ExecutionProviderKind provider) =>
        SnapshotProviders().Any(c => c.IsWindowsMlPolicyDependent(provider));

    public bool UsesLocalGraphForWindowsRtx(string? modelId, ExecutionProviderKind provider) =>
        SnapshotProviders().Any(c => c.UsesLocalGraphForWindowsRtx(modelId, provider));

    public string? GetTensorRtRtxIdentity(ExecutionProviderKind provider)
    {
        foreach (IRuntimeProviderPolicyContributor contributor in SnapshotProviders())
        {
            if (contributor.GetTensorRtRtxIdentity(provider) is string identity)
            {
                return identity;
            }
        }

        return null;
    }

    public string? GetRequiredVariantAliasForProvider(
        BundledModelManifestEntry entry,
        ExecutionProviderKind provider,
        HardwareProfile hardwareProfile)
    {
        foreach (IRuntimeProviderPolicyContributor contributor in SnapshotProviders())
        {
            if (contributor.GetRequiredVariantAliasForProvider(entry, provider, hardwareProfile) is string alias)
            {
                return alias;
            }
        }

        return null;
    }

    public RuntimePlanFallback? DescribeProviderExportSkip(
        BundledModelManifestEntry entry,
        ExecutionProviderKind provider,
        HardwareProfile hardwareProfile,
        string? requestedVariantAlias,
        RuntimePlanFallback? cacheFailure)
    {
        foreach (IRuntimeProviderPolicyContributor contributor in SnapshotProviders())
        {
            if (contributor.DescribeProviderExportSkip(entry, provider, hardwareProfile, requestedVariantAlias, cacheFailure) is { } fallback)
            {
                return fallback;
            }
        }

        return null;
    }

    public RuntimeProviderGuardDecision? EvaluateRuntimeProviderGuard(RuntimeProviderGuardContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        foreach (IRuntimeProviderPolicyContributor contributor in SnapshotProviders())
        {
            if (contributor.EvaluateRuntimeProviderGuard(context) is { } decision)
            {
                return decision;
            }
        }

        return null;
    }

    public bool MatchesVariantProviderToken(string normalizedToken, ExecutionProviderKind provider) =>
        SnapshotProviders().Any(c => c.MatchesVariantProviderToken(normalizedToken, provider));

    public bool IsExpectedRuntimeTokenCompatible(string normalizedToken, ExecutionProviderKind provider) =>
        SnapshotProviders().Any(c => c.IsExpectedRuntimeTokenCompatible(normalizedToken, provider));

    public bool IsRecognizedExpectedRuntimeToken(string normalizedToken) =>
        SnapshotProviders().Any(c => c.IsRecognizedExpectedRuntimeToken(normalizedToken));

    public IReadOnlyList<ExecutionProviderKind> GetMacDeviceSupportedProviders(DeviceKind deviceKind)
    {
        var seen = new HashSet<ExecutionProviderKind>();
        var result = new List<ExecutionProviderKind>();
        foreach (IRuntimeProviderPolicyContributor contributor in SnapshotProviders())
        {
            foreach (ExecutionProviderKind provider in contributor.GetMacDeviceSupportedProviders(deviceKind))
            {
                if (seen.Add(provider))
                {
                    result.Add(provider);
                }
            }
        }

        return result;
    }

    public IReadOnlyList<ExecutionProviderKind> ApplyAllowedProviderAugmentations(
        BundledModelManifestEntry entry,
        HardwareProfile? hardwareProfile,
        ExecutionProviderKind? preferredExecutionProvider,
        IReadOnlyList<ExecutionProviderKind> allowed)
    {
        IReadOnlyList<ExecutionProviderKind> current = allowed;
        foreach (IRuntimeEngineFamilyPolicyContributor contributor in SnapshotEngineFamilies())
        {
            if (contributor.TryAugmentAllowedProviders(entry, hardwareProfile, preferredExecutionProvider, current) is { } augmented)
            {
                current = augmented;
            }
        }

        return current;
    }

    public bool ExcludeProviderForAutomaticSelection(
        BundledModelManifestEntry entry,
        ExecutionProviderKind provider,
        HardwareProfile hardwareProfile,
        ExecutionProviderKind? preferredExecutionProvider) =>
        SnapshotEngineFamilies().Any(c =>
            c.ExcludeProviderForAutomaticSelection(entry, provider, hardwareProfile, preferredExecutionProvider));

    public int GetProviderPriorityAdjustment(
        BundledModelManifestEntry entry,
        ExecutionProviderKind provider,
        HardwareProfile hardwareProfile)
    {
        int adjustment = 0;
        foreach (IRuntimeEngineFamilyPolicyContributor contributor in SnapshotEngineFamilies())
        {
            adjustment += contributor.GetProviderPriorityAdjustment(entry, provider, hardwareProfile);
        }

        return adjustment;
    }

    private IRuntimeProviderPolicyContributor[] SnapshotProviders()
    {
        lock (sync)
        {
            return [.. providerContributors];
        }
    }

    private IRuntimeEngineFamilyPolicyContributor[] SnapshotEngineFamilies()
    {
        lock (sync)
        {
            return [.. engineFamilyContributors];
        }
    }

    private bool AddProviderContributorCore(
        IRuntimeProviderPolicyContributor contributor,
        bool allowDuplicateIdempotent)
    {
        ArgumentNullException.ThrowIfNull(contributor);
        if (string.IsNullOrWhiteSpace(contributor.BackendId))
        {
            throw new ArgumentException("Provider policy contributor BackendId must not be empty or whitespace.", nameof(contributor));
        }

        string normalized = contributor.BackendId.Trim();
        if (providerContributors.Any(existing =>
                string.Equals(existing.BackendId, normalized, StringComparison.OrdinalIgnoreCase)))
        {
            if (allowDuplicateIdempotent)
            {
                return false;
            }

            throw new ArgumentException(
                $"Duplicate provider policy contributor BackendId '{contributor.BackendId}'.",
                nameof(contributor));
        }

        providerContributors.Add(contributor);
        return true;
    }

    private bool AddEngineFamilyContributorCore(
        IRuntimeEngineFamilyPolicyContributor contributor,
        bool allowDuplicateIdempotent)
    {
        ArgumentNullException.ThrowIfNull(contributor);
        if (string.IsNullOrWhiteSpace(contributor.BackendId))
        {
            throw new ArgumentException("Engine-family policy contributor BackendId must not be empty or whitespace.", nameof(contributor));
        }

        string normalized = contributor.BackendId.Trim();
        if (engineFamilyContributors.Any(existing =>
                string.Equals(existing.BackendId, normalized, StringComparison.OrdinalIgnoreCase)))
        {
            if (allowDuplicateIdempotent)
            {
                return false;
            }

            throw new ArgumentException(
                $"Duplicate engine-family policy contributor BackendId '{contributor.BackendId}'.",
                nameof(contributor));
        }

        engineFamilyContributors.Add(contributor);
        return true;
    }

    private void SortLocked()
    {
        providerContributors.Sort(static (a, b) =>
        {
            int cmp = a.Priority.CompareTo(b.Priority);
            return cmp != 0 ? cmp : StringComparer.OrdinalIgnoreCase.Compare(a.BackendId, b.BackendId);
        });
        engineFamilyContributors.Sort(static (a, b) =>
        {
            int cmp = a.Priority.CompareTo(b.Priority);
            return cmp != 0 ? cmp : StringComparer.OrdinalIgnoreCase.Compare(a.BackendId, b.BackendId);
        });
    }

    private void InvalidateLocked()
    {
        revision++;
        cachedDefaultProviderOrder = null;
        cachedSupportedProviders = null;
        cachedStageRequirements = null;
    }

    private IReadOnlyList<ExecutionProviderKind> DefaultProviderOrderLocked() =>
        cachedDefaultProviderOrder ??= BuildProviderList(
            providerContributors,
            static c => c.DefaultProviderOrder);

    private static IReadOnlyList<ExecutionProviderKind> BuildProviderList(
        IReadOnlyList<IRuntimeProviderPolicyContributor> contributors,
        Func<IRuntimeProviderPolicyContributor, IReadOnlyList<ExecutionProviderKind>> selector)
    {
        var seen = new HashSet<ExecutionProviderKind>();
        var result = new List<ExecutionProviderKind>();
        foreach (IRuntimeProviderPolicyContributor contributor in contributors)
        {
            foreach (ExecutionProviderKind provider in selector(contributor))
            {
                if (seen.Add(provider))
                {
                    result.Add(provider);
                }
            }
        }

        return result;
    }

    private static IReadOnlyDictionary<RuntimeStage, StageRuntimeRequirements> BuildStageRequirements(
        IReadOnlyList<IRuntimeEngineFamilyPolicyContributor> contributors,
        IReadOnlyList<ExecutionProviderKind> defaultProviderOrder)
    {
        var merged = new Dictionary<RuntimeStage, StageRuntimeRequirements>();
        var seenFamilies = new Dictionary<RuntimeStage, Dictionary<string, string>>();

        foreach (IRuntimeEngineFamilyPolicyContributor contributor in contributors)
        {
            foreach ((RuntimeStage stage, StageRuntimeRequirements req) in contributor.GetStageRequirements(defaultProviderOrder))
            {
                if (!seenFamilies.TryGetValue(stage, out Dictionary<string, string>? familiesForStage))
                {
                    familiesForStage = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
                    seenFamilies[stage] = familiesForStage;
                }

                if (req.AllowedProvidersByEngineFamily is not null)
                {
                    foreach (string family in req.AllowedProvidersByEngineFamily.Keys)
                    {
                        if (familiesForStage.TryGetValue(family, out string? existingBackend))
                        {
                            throw new ArgumentException(
                                $"Duplicate engine family '{family}' for stage '{stage}' contributed by '{existingBackend}' and '{contributor.BackendId}'.");
                        }

                        familiesForStage[family] = contributor.BackendId;
                    }
                }

                if (!merged.TryGetValue(stage, out StageRuntimeRequirements? existing))
                {
                    merged[stage] = req;
                }
                else
                {
                    Dictionary<string, IReadOnlyList<ExecutionProviderKind>>? byFamily =
                        MergeByFamily(existing.AllowedProvidersByEngineFamily, req.AllowedProvidersByEngineFamily);
                    merged[stage] = existing with
                    {
                        PreferredModelAliases = MergeStrings(existing.PreferredModelAliases, req.PreferredModelAliases),
                        AllowedProvidersThisMilestone = MergeProviders(existing.AllowedProvidersThisMilestone, req.AllowedProvidersThisMilestone),
                        AllowedProvidersByEngineFamily = byFamily,
                        AllowedEngineFamilies = MergeOptionalStrings(existing.AllowedEngineFamilies, req.AllowedEngineFamilies),
                        NvidiaOnlyAutomaticEngineFamilies = MergeOptionalStrings(existing.NvidiaOnlyAutomaticEngineFamilies, req.NvidiaOnlyAutomaticEngineFamilies),
                        AmdOnlyAutomaticEngineFamilies = MergeOptionalStrings(existing.AmdOnlyAutomaticEngineFamilies, req.AmdOnlyAutomaticEngineFamilies),
                    };
                }
            }
        }

        return merged;
    }

    private static Dictionary<string, IReadOnlyList<ExecutionProviderKind>>? MergeByFamily(
        IReadOnlyDictionary<string, IReadOnlyList<ExecutionProviderKind>>? left,
        IReadOnlyDictionary<string, IReadOnlyList<ExecutionProviderKind>>? right)
    {
        if (left is null && right is null)
        {
            return null;
        }

        var result = new Dictionary<string, IReadOnlyList<ExecutionProviderKind>>(StringComparer.OrdinalIgnoreCase);
        if (left is not null)
        {
            foreach ((string k, IReadOnlyList<ExecutionProviderKind> v) in left)
            {
                result[k] = v;
            }
        }

        if (right is not null)
        {
            foreach ((string k, IReadOnlyList<ExecutionProviderKind> v) in right)
            {
                result[k] = v;
            }
        }

        return result;
    }

    private static IReadOnlyList<string> MergeStrings(IReadOnlyList<string> left, IReadOnlyList<string> right) =>
        [.. left.Concat(right).Distinct(StringComparer.OrdinalIgnoreCase)];

    private static IReadOnlyList<string>? MergeOptionalStrings(IReadOnlyList<string>? left, IReadOnlyList<string>? right) =>
        left is null && right is null
            ? null
            : [.. (left ?? []).Concat(right ?? []).Distinct(StringComparer.OrdinalIgnoreCase)];

    private static IReadOnlyList<ExecutionProviderKind> MergeProviders(
        IReadOnlyList<ExecutionProviderKind> left,
        IReadOnlyList<ExecutionProviderKind> right) =>
        [.. left.Concat(right).Distinct()];
}
