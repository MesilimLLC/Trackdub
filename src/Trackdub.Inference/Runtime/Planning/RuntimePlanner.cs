using Trackdub.Contracts;
using Trackdub.Contracts.Benchmarking;
using Trackdub.Contracts.Diagnostics;
using Trackdub.Contracts.Hardware;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Migraphx;
using Trackdub.Inference.Runtime.ModelManifest;
using System.Collections.Concurrent;
using System.Globalization;

namespace Trackdub.Inference.Runtime.Planning;

public sealed partial class RuntimePlanner : IRuntimePlanner
{
    private readonly IHardwareProfileProvider hardwareProfileProvider;
    private readonly IExecutionProviderDiscovery executionProviderDiscovery;
    private readonly RuntimePlannerRankingStrategy rankingStrategy;
    private readonly RuntimePlannerCacheIndexBuilder cacheIndexBuilder;
    private readonly RuntimePlanFactory planFactory;
    private readonly IReadOnlyDictionary<RuntimeStage, StageRuntimeRequirements>? explicitStageRequirements;
    private readonly RuntimePolicyRegistry policyRegistry;
    private readonly IPipelineDeviceExclusionProvider? deviceExclusionProvider;
    private readonly IDeviceEnumerator? deviceEnumerator;
    private readonly IHardwareSnapshotProvider? hardwareSnapshotProvider;
    private readonly IHardwareMatrix hardwareMatrix;
    private readonly BalancedHardwareMatrix balancedHardwareMatrix = new();

    // --- Hardware / provider cache (process-lifetime; no TTL) ---
    private HardwareProfile? _cachedHardwareProfile;
    private IReadOnlyList<ExecutionProviderAvailability>? _cachedProviderAvailabilities;
    private readonly SemaphoreSlim _hardwareCacheLock = new(1, 1);

    // --- Plan result cache ---
    private readonly ConcurrentDictionary<PlanCacheKey, StageRuntimePlan> _planCache = new();
    private static int unsupportedHardwareSchedulerModeLogged;

    public RuntimePlanner(
        BundledModelManifestRegistry manifestRegistry,
        IHardwareProfileProvider hardwareProfileProvider,
        IExecutionProviderDiscovery executionProviderDiscovery,
        IExecutionProviderSmokeTester executionProviderSmokeTester,
        IModelCacheInventory modelCacheInventory,
        IReadOnlyDictionary<RuntimeStage, StageRuntimeRequirements>? stageRequirements = null,
        IPipelineDeviceExclusionProvider? deviceExclusionProvider = null,
        IDeviceEnumerator? deviceEnumerator = null,
        ISmokeVerdictStore? smokeVerdictStore = null,
        IHardwareMatrix? hardwareMatrix = null,
        IHardwareSnapshotProvider? hardwareSnapshotProvider = null,
        RuntimePolicyRegistry? policyRegistry = null)
    {
        ArgumentNullException.ThrowIfNull(manifestRegistry);
        this.hardwareProfileProvider = hardwareProfileProvider ?? throw new ArgumentNullException(nameof(hardwareProfileProvider));
        this.executionProviderDiscovery = executionProviderDiscovery ?? throw new ArgumentNullException(nameof(executionProviderDiscovery));
        ArgumentNullException.ThrowIfNull(executionProviderSmokeTester);
        ArgumentNullException.ThrowIfNull(modelCacheInventory);
        this.policyRegistry = policyRegistry ?? RuntimePolicyRegistry.Default;
        rankingStrategy = new RuntimePlannerRankingStrategy(manifestRegistry);
        cacheIndexBuilder = new RuntimePlannerCacheIndexBuilder(modelCacheInventory);
        this.hardwareMatrix = hardwareMatrix ?? new HardwareMatrix(this.policyRegistry);
        planFactory = new RuntimePlanFactory(executionProviderSmokeTester, smokeVerdictStore, this.hardwareMatrix, this.policyRegistry);
        explicitStageRequirements = stageRequirements;
        this.deviceExclusionProvider = deviceExclusionProvider;
        this.deviceEnumerator = deviceEnumerator;
        this.hardwareSnapshotProvider = hardwareSnapshotProvider;
    }

    public async Task<StageRuntimePlan> PlanAsync(
        StageRuntimePlanningRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        StageRuntimePlan plan = await PlanCoreAsync(request, cancellationToken).ConfigureAwait(false);
        plan = plan with { HasExplicitProviderPreference = request.PreferredExecutionProvider.HasValue };
        await RecordHardwareShadowDecisionAsync(request, plan, cancellationToken).ConfigureAwait(false);
        return plan;
    }

    private async Task<StageRuntimePlan> PlanCoreAsync(
        StageRuntimePlanningRequest request,
        CancellationToken cancellationToken)
    {
        // Cold-start attribution: planning runs per stage (often with plan-cache hits) and is
        // a named phase of the pipeline-start overhead this run evidence exists to explain.
        using IDisposable planPhase = BenchmarkPhaseCapture.Start("runtime-plan");

        IReadOnlyDictionary<RuntimeStage, StageRuntimeRequirements> activeStageRequirements =
            explicitStageRequirements ?? policyRegistry.StageRequirements;
        if (!activeStageRequirements.TryGetValue(request.Stage, out StageRuntimeRequirements? requirements))
        {
            throw new InvalidOperationException($"Runtime stage '{request.Stage}' is not configured for runtime planning.");
        }

        PlanningSnapshot snapshot = await CaptureSnapshotAsync(request, cancellationToken).ConfigureAwait(false);

        // Check the plan cache before performing the expensive ranking/resolution work.
        if (_planCache.TryGetValue(snapshot.CacheKey, out StageRuntimePlan? cachedPlan))
        {
            return StampRequirePreferred(cachedPlan, request.RequirePreferredExecutionProvider);
        }

        IReadOnlyDictionary<string, IReadOnlyList<LocalModelCacheRecord>> cacheIndex = await cacheIndexBuilder.BuildAsync(cancellationToken).ConfigureAwait(false);
        (RankedManifestEntry[] planEntries, StageRuntimePlan? blockedPlan) = SelectPlanEntries(request, requirements, snapshot);
        if (blockedPlan is not null)
        {
            return blockedPlan;
        }

        var context = new PlanningContext(
            request,
            requirements,
            snapshot.HardwareProfile,
            snapshot.ProviderAvailabilities,
            cacheIndex,
            // File existence cache scoped to this planning call: avoids redundant File.Exists calls
            // across the two TryResolvePlanFromEntriesAsync passes, but stays fresh across calls.
            new ConcurrentDictionary<string, bool>(StringComparer.OrdinalIgnoreCase),
            // MIGraphX ordering is the Linux automatic AMD route; on Windows MIGraphX is an
            // explicit legacy pin and AMDGPU is the promoted automatic route.
            snapshot.HardwareProfile.OperatingSystem.Equals("linux", StringComparison.OrdinalIgnoreCase) &&
                MigraphxProviderOrdering.ShouldPreferMigraphxOnAmdGpu(snapshot.HardwareProfile),
            snapshot.Devices,
            snapshot.EffectiveExclusions,
            planEntries);

        StageRuntimePlan? resolvedPlan = await TryResolvePlanFromEntriesAsync(context, cancellationToken).ConfigureAwait(false);
        if (resolvedPlan is not null)
        {
            if (resolvedPlan.Status == StageRuntimePlanStatus.Blocked &&
                resolvedPlan.Fallback?.Code == RuntimePlanFallbackCode.ProviderUnavailable &&
                planEntries is [{ Entry: var blockedEntry }] &&
                planFactory.FindUnavailableOnlyProvider(requirements, blockedEntry, snapshot.ProviderAvailabilities) is { } blockedUnavailable)
            {
                ExecutionProviderAvailability rechecked = await RecheckUnavailableOnlyProviderAsync(
                    snapshot, planEntries, blockedUnavailable, cancellationToken).ConfigureAwait(false);
                if (rechecked.IsAvailable)
                {
                    return await PlanCoreAsync(request, cancellationToken).ConfigureAwait(false);
                }
            }

            // A blocked preferred-variant plan is replaced by a base-variant fallback, which
            // ResolveWithoutPreferredVariantAsync caches under its own key; the preferred-variant
            // key must keep resolving freshly once that variant becomes available.
            bool preferredVariantResolved = resolvedPlan.Status != StageRuntimePlanStatus.Blocked;
            resolvedPlan = await RuntimePlannerPreferredVariantFallback.ResolveAsync(
                new PreferredVariantFallbackRequest
                {
                    ResolvedPlan = resolvedPlan,
                    PreferredVariantAlias = context.Request.NormalizedPreferredModelVariantAlias,
                    RequirePreferredExecutionProvider = request.RequirePreferredExecutionProvider,
                    ResolveFallbackAsync = (alias, token) => ResolveWithoutPreferredVariantAsync(
                        context, snapshot.CacheKey, alias, token)
                },
                cancellationToken).ConfigureAwait(false);
            if (preferredVariantResolved)
            {
                TryCachePlan(snapshot.CacheKey, resolvedPlan);
            }

            return resolvedPlan;
        }

        // A model whose engine family has a single provider fails for that provider's reason, for example a runtime that is
        // not installed. "No compatible variant" would send the user to import a model they already have.
        if (planEntries is [{ Entry: var onlyEntry }] &&
            planFactory.FindUnavailableOnlyProvider(requirements, onlyEntry, snapshot.ProviderAvailabilities) is { } unavailable)
        {
            ExecutionProviderAvailability current = await RecheckUnavailableOnlyProviderAsync(
                snapshot, planEntries, unavailable, cancellationToken).ConfigureAwait(false);
            return current.IsAvailable
                ? await PlanCoreAsync(request, cancellationToken).ConfigureAwait(false)
                : BlockedByProvider(request, current);
        }

        return request.NormalizedPreferredModelVariantAlias is string preferredVariantAlias
            ? await ResolveWithoutPreferredVariantAsync(context, snapshot.CacheKey, preferredVariantAlias, cancellationToken).ConfigureAwait(false)
            : BlockedNoCompatibleVariant(request, DescribeNoCompatibleVariant(request, requirements));
    }

    /// <summary>
    /// Rechecks a single-provider model's provider when discovery found that provider unavailable on this machine or
    /// available only for other engine families. A provider that is available but excluded for this run stays blocked.
    /// </summary>
    private async Task<ExecutionProviderAvailability> RecheckUnavailableOnlyProviderAsync(
        PlanningSnapshot snapshot,
        RankedManifestEntry[] planEntries,
        ExecutionProviderAvailability unavailable,
        CancellationToken cancellationToken)
    {
        if (planEntries is not [{ Entry: var entry }])
        {
            return unavailable;
        }

        bool missingFromMachine = snapshot.BaseProviderAvailabilities.Any(
            candidate => candidate.Provider == unavailable.Provider &&
                (!candidate.IsAvailable ||
                 !RuntimePlanFactory.SupportsEngineFamily(candidate, entry.EngineFamily)));
        if (!missingFromMachine)
        {
            return unavailable;
        }

        ExecutionProviderAvailability current = await RecheckProviderAsync(
            unavailable, entry.EngineFamily, cancellationToken).ConfigureAwait(false);
        return RuntimePlanFactory.RestrictToEngineFamily(current, entry.EngineFamily);
    }

    private StageRuntimePlan BlockedByProvider(StageRuntimePlanningRequest request, ExecutionProviderAvailability unavailable) =>
        StampRequirePreferred(
            planFactory.CreateBlockedPlan(
                request.Stage,
                new RuntimePlanFallback(
                    RuntimePlanFallbackCode.ProviderUnavailable,
                    unavailable.Detail ?? $"{unavailable.Provider} is not available on this machine.")),
            request.RequirePreferredExecutionProvider);

    /// <summary>
    /// Asks discovery about one unavailable provider again and keeps the answer. When another request has already found
    /// it available, returns that answer.
    /// </summary>
    private async Task<ExecutionProviderAvailability> RecheckProviderAsync(
        ExecutionProviderAvailability unavailable,
        string engineFamily,
        CancellationToken cancellationToken)
    {
        await _hardwareCacheLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            if (_cachedProviderAvailabilities is not { } cached ||
                cached.FirstOrDefault(candidate => candidate.Provider == unavailable.Provider) is not { } latest)
            {
                return unavailable;
            }

            if (latest.IsAvailable && RuntimePlanFactory.SupportsEngineFamily(latest, engineFamily))
            {
                return latest;
            }

            if (await executionProviderDiscovery.RecheckAsync(unavailable.Provider, cancellationToken).ConfigureAwait(false) is not { } current)
            {
                return unavailable;
            }

            ExecutionProviderAvailability merged = MergeRecheckedAvailability(latest, current);
            _cachedProviderAvailabilities = [.. cached.Select(candidate => candidate.Provider == merged.Provider ? merged : candidate)];
            return merged;
        }
        finally
        {
            _hardwareCacheLock.Release();
        }
    }

    private static ExecutionProviderAvailability MergeRecheckedAvailability(
        ExecutionProviderAvailability cached,
        ExecutionProviderAvailability rechecked)
    {
        if (!cached.IsAvailable)
        {
            return rechecked;
        }

        if (!rechecked.IsAvailable)
        {
            // Keep the families proven ready earlier while surfacing the new probe reason for the missing family.
            return cached with { Detail = rechecked.Detail ?? cached.Detail };
        }

        IReadOnlyList<string>? families = cached.EngineFamilies is null || rechecked.EngineFamilies is null
            ? null
            : [.. cached.EngineFamilies.Concat(rechecked.EngineFamilies).Distinct(StringComparer.OrdinalIgnoreCase)];
        return rechecked with
        {
            Detail = rechecked.Detail ?? cached.Detail,
            EngineFamilies = families,
        };
    }

    private async Task<PlanningSnapshot> CaptureSnapshotAsync(
        StageRuntimePlanningRequest request,
        CancellationToken cancellationToken)
    {
        // Resolve the effective device exclusion set: explicit request parameter takes
        // precedence, otherwise fall back to the provider's current run exclusions.
        DeviceExclusionSet? effectiveExclusions = request.DeviceExclusions
            ?? deviceExclusionProvider?.CurrentExclusions;

        // Load hardware profile and base provider availabilities from cache (or populate on first call).
        (HardwareProfile hardwareProfile, IReadOnlyList<ExecutionProviderAvailability> baseProviderAvailabilities) =
            await GetOrLoadHardwareAsync(cancellationToken).ConfigureAwait(false);

        // Fetch the device list whenever an enumerator is available (internally cached by
        // IDeviceEnumerator) so plans carry DeviceIndex even when no exclusions exist.
        // Preflight (EnsureModelsAvailableAsync) plans before BeginRun, when CurrentExclusions
        // is still null; without the device list that plan is cached with DeviceIndex = null
        // and the run's empty-exclusion lookup hits the same key, leaving the
        // DeviceFallbackSessionCreator catch filter unreachable. Exclusion filtering and the
        // snapshot below stay gated on effectiveExclusions.
        IReadOnlyList<DeviceEntry>? devices = null;
        if (deviceEnumerator is not null)
        {
            devices = await deviceEnumerator.GetDevicesAsync(cancellationToken).ConfigureAwait(false);
        }

        // Apply device exclusions freshly each call against the cached base provider list.
        IReadOnlyList<ExecutionProviderAvailability> providerAvailabilities =
            effectiveExclusions is not null && devices is not null
                ? ApplyDeviceExclusions(baseProviderAvailabilities, devices, effectiveExclusions)
                : baseProviderAvailabilities;

        // Build the exclusion snapshot for use in the plan cache key.
        string exclusionSnapshot = BuildExclusionSnapshot(effectiveExclusions, devices);
        string deviceInventorySnapshot = BuildDeviceInventorySnapshot(devices);

        PlanCacheKey cacheKey = new(
            Stage: request.Stage,
            ModelAlias: request.NormalizedPreferredModelAlias, RequireModelAlias: request.RequirePreferredModelAlias,
            VariantAlias: request.NormalizedPreferredModelVariantAlias,
            PreferredEp: request.PreferredExecutionProvider,
            RequireEp: request.RequirePreferredExecutionProvider,
            SourceLanguage: request.SourceLanguage,
            TargetLanguage: request.TargetLanguage,
            ModelTier: request.PreferredModelTier,
            PreferredEngineFamily: request.PreferredEngineFamily,
            ExclusionSetSnapshot: exclusionSnapshot,
            DeviceInventorySnapshot: deviceInventorySnapshot,
            NvidiaGpuArchitecture: hardwareProfile.NvidiaGpuArchitecture,
            SkipProviderSmokeTest: request.SkipProviderSmokeTest,
            PolicyRevision: policyRegistry.Revision,
            CoreMlRuntime: policyRegistry.SupportedProviders.Contains(ExecutionProviderKind.CoreMl)
                && OperatingSystem.IsMacOS()
                ? SmokeVerdictPolicy.CoreMlRuntimeIdentity(ExecutionProviderKind.CoreMl, request.RequirePreferredExecutionProvider)
                : null);
        return new PlanningSnapshot(
            hardwareProfile, baseProviderAvailabilities, providerAvailabilities, devices, effectiveExclusions, cacheKey);
    }

    private async Task RecordHardwareShadowDecisionAsync(
        StageRuntimePlanningRequest request,
        StageRuntimePlan plannedRoute,
        CancellationToken cancellationToken)
    {
        string? configuredMode = Environment.GetEnvironmentVariable(TrackdubEnvironmentVariables.HardwareScheduler);
        if (string.IsNullOrWhiteSpace(configuredMode) || string.Equals(configuredMode, "legacy", StringComparison.OrdinalIgnoreCase))
        {
            return;
        }

        if (!string.Equals(configuredMode, "shadow", StringComparison.OrdinalIgnoreCase))
        {
            if (Interlocked.Exchange(ref unsupportedHardwareSchedulerModeLogged, 1) == 0)
            {
                string supportedMode = string.Equals(configuredMode, "balanced", StringComparison.OrdinalIgnoreCase)
                    ? "Balanced execution is unavailable until scheduler admission and release qualification are implemented."
                    : $"Unknown hardware scheduler mode '{configuredMode}'.";
                string message = $"{supportedMode} Continuing with legacy routing.";
                ColdStartCapture.Current?.Logger?.LogWarning(message);
                if (ColdStartCapture.Current?.Logger is null)
                {
                    System.Diagnostics.Trace.TraceWarning(message);
                }
            }

            return;
        }

        if (hardwareSnapshotProvider is null)
        {
            return;
        }

        try
        {
            HardwareSnapshot snapshot = await hardwareSnapshotProvider.CaptureAsync(cancellationToken).ConfigureAwait(false);
            IReadOnlyList<ScoredDevice> legacy = hardwareMatrix.RankDevices(
                request.Stage,
                snapshot.Devices,
                exclusions: request.DeviceExclusions ?? deviceExclusionProvider?.CurrentExclusions);
            IReadOnlyList<ScoredDevice> balanced = balancedHardwareMatrix.Rank(
                request.Stage,
                legacy,
                snapshot,
                DateTimeOffset.UtcNow);
            DeviceEntry? balancedDevice = balanced.Count > 0 ? balanced[0].Device : null;
            DeviceEntry? plannedDevice = plannedRoute.HardwareBindingKey is string plannedBindingKey
                ? snapshot.Devices.FirstOrDefault(device => string.Equals(
                    device.HardwareBindingKey,
                    plannedBindingKey,
                    StringComparison.Ordinal))
                : plannedRoute.DeviceIndex is int deviceIndex
                    ? snapshot.Devices.FirstOrDefault(device =>
                        device.DeviceIndex == deviceIndex
                        && (plannedRoute.PlannedDeviceKind is null || device.Kind == plannedRoute.PlannedDeviceKind))
                    : null;
            bool hasComparablePlannedDevice = plannedRoute.ExecutionProvider is not null
                && (plannedRoute.DeviceIndex is not null || plannedRoute.HardwareBindingKey is not null);
            bool diverged = balancedDevice is not null
                && hasComparablePlannedDevice
                && !IsSamePhysicalDevice(plannedRoute, plannedDevice, balancedDevice);
            bool providerMismatch = balancedDevice is not null
                && plannedRoute.ExecutionProvider is ExecutionProviderKind provider
                && !balancedDevice.SupportedProviders.Contains(provider);
            string plannedRouteDescription = plannedRoute.ExecutionProvider is ExecutionProviderKind plannedProvider
                ? $"{plannedProvider}/{plannedDevice?.Kind.ToString() ?? "unknown"}:{plannedRoute.DeviceIndex?.ToString(CultureInfo.InvariantCulture) ?? "none"}"
                : $"none/{plannedRoute.Status}";
            string balancedRouteDescription = balancedDevice is null
                ? "none"
                : $"{balancedDevice.Kind}:{balancedDevice.DeviceIndex.ToString(CultureInfo.InvariantCulture)}";
            string message =
                $"Hardware routing shadow: stage={request.Stage}, plannedRoute={plannedRouteDescription}, "
                + $"balancedCandidate={balancedRouteDescription}, diverged={diverged}, "
                + $"providerMismatchAtMatrixBoundary={providerMismatch}, inventoryGeneration={snapshot.InventoryGeneration}, "
                + $"snapshotAgeMs={(DateTimeOffset.UtcNow - snapshot.CapturedAtUtc).TotalMilliseconds:F0}. "
                + "The legacy route remains authoritative in shadow mode.";
            ColdStartCapture.Current?.Logger?.LogInformation(message);
            if (ColdStartCapture.Current?.Logger is null)
            {
                System.Diagnostics.Trace.TraceInformation(message);
            }
        }
        catch (Exception exception) when (exception is not OperationCanceledException)
        {
            ColdStartCapture.Current?.Logger?.LogWarning(
                "Hardware routing shadow snapshot failed; legacy planning continues.",
                exception);
        }
    }

    private static bool IsSamePhysicalDevice(
        StageRuntimePlan plannedRoute,
        DeviceEntry? plannedDevice,
        DeviceEntry balancedDevice)
    {
        if (plannedRoute.HardwareBindingKey is string plannedBinding
            && balancedDevice.HardwareBindingKey is string balancedBinding)
        {
            return string.Equals(plannedBinding, balancedBinding, StringComparison.Ordinal);
        }

        return plannedDevice is not null
            && plannedDevice.DeviceIndex == balancedDevice.DeviceIndex
            && plannedDevice.Kind == balancedDevice.Kind;
    }

    /// <summary>
    /// Ranks the manifest entries that may be planned for the request. A non-null blocked plan means
    /// no entry can be planned and the plan is final.
    /// </summary>
    private (RankedManifestEntry[] PlanEntries, StageRuntimePlan? BlockedPlan) SelectPlanEntries(
        StageRuntimePlanningRequest request,
        StageRuntimeRequirements requirements,
        PlanningSnapshot snapshot)
    {
        RankedManifestEntry[] rankedEntries = rankingStrategy.RankEntries(request, requirements);
        if (rankedEntries.Length == 0)
        {
            return ([], BlockedNoCompatibleVariant(
                request,
                $"No {requirements.RequiredTask.ToManifestValue()} model is registered in the bundled model manifest."));
        }

        if (request.RequirePreferredModelAlias && request.NormalizedPreferredModelAlias is null)
        {
            return ([], BlockedNoCompatibleVariant(
                request,
                "Model override requires a model alias, but no alias was provided."));
        }

        if (request.RequirePreferredModelAlias)
        {
            rankedEntries = RuntimePlannerRankingStrategy.FilterPreferredModelAliasEntries(request, rankedEntries);
            if (rankedEntries.Length == 0)
            {
                return ([], BlockedNoCompatibleVariant(
                    request,
                    $"Model override requires model alias '{request.NormalizedPreferredModelAlias}', but no {requirements.RequiredTask.ToManifestValue()} model with that alias is registered."));
            }
        }

        rankedEntries = RuntimePlannerRankingStrategy.FilterEntriesTheHardwareCanRun(
            request,
            requirements,
            snapshot.HardwareProfile with { Devices = snapshot.Devices ?? snapshot.HardwareProfile.Devices },
            snapshot.ProviderAvailabilities,
            rankedEntries);
        return (RuntimePlannerRankingStrategy.FilterTopRankedEntriesIfRequired(requirements, rankedEntries), null);
    }

    private async Task<StageRuntimePlan> ResolveWithoutPreferredVariantAsync(
        PlanningContext context,
        PlanCacheKey cacheKey,
        string preferredVariantAlias,
        CancellationToken cancellationToken)
    {
        StageRuntimePlanningRequest request = context.Request;

        // Build a new cache key for the fallback request (no variant alias).
        PlanCacheKey fallbackCacheKey = cacheKey with { VariantAlias = null };

        if (_planCache.TryGetValue(fallbackCacheKey, out StageRuntimePlan? cachedFallbackPlan))
        {
            return StampRequirePreferred(
                AppendPreferredVariantFallbackWarning(cachedFallbackPlan, preferredVariantAlias),
                request.RequirePreferredExecutionProvider);
        }

        StageRuntimePlan? fallbackPlan = await TryResolvePlanFromEntriesAsync(
            context with { Request = request with { PreferredModelVariantAlias = null } },
            cancellationToken).ConfigureAwait(false);
        if (fallbackPlan is null)
        {
            return BlockedNoCompatibleVariant(
                request,
                $"Selected optimized variant '{preferredVariantAlias}' is not available for the requested model and provider. Re-optimize the model or clear the variant selection.");
        }

        fallbackPlan = StampRequirePreferred(fallbackPlan, request.RequirePreferredExecutionProvider);
        TryCachePlan(fallbackCacheKey, fallbackPlan);
        return AppendPreferredVariantFallbackWarning(fallbackPlan, preferredVariantAlias);
    }

    private static string DescribeNoCompatibleVariant(
        StageRuntimePlanningRequest request,
        StageRuntimeRequirements requirements) =>
        request.RequirePreferredExecutionProvider && request.PreferredExecutionProvider is ExecutionProviderKind requiredProvider
            ? $"No compatible {requirements.RequiredTask.ToManifestValue()} variant could be planned for required execution provider {requiredProvider}."
            : $"No compatible {requirements.RequiredTask.ToManifestValue()} variant could be planned for the current provider policy.";

    private StageRuntimePlan BlockedNoCompatibleVariant(StageRuntimePlanningRequest request, string message) =>
        StampRequirePreferred(
            planFactory.CreateBlockedPlan(
                request.Stage,
                new RuntimePlanFallback(RuntimePlanFallbackCode.NoCompatibleVariant, message)),
            request.RequirePreferredExecutionProvider);

    internal static StageRuntimePlan StampRequirePreferred(StageRuntimePlan plan, bool requirePreferredExecutionProvider) =>
        plan.RequirePreferredExecutionProvider == requirePreferredExecutionProvider
            ? plan
            : plan with { RequirePreferredExecutionProvider = requirePreferredExecutionProvider };

    /// <inheritdoc />
    public void InvalidatePlanCache()
    {
        _planCache.Clear();
        _cachedHardwareProfile = null;
        _cachedProviderAvailabilities = null;
        cacheIndexBuilder.Invalidate();
    }

    /// <summary>
    /// Returns cached hardware profile and base provider availabilities, loading them on the first call.
    /// Thread-safe: only one concurrent load is allowed; subsequent callers wait for the first to complete.
    /// </summary>
    private async Task<(HardwareProfile HardwareProfile, IReadOnlyList<ExecutionProviderAvailability> ProviderAvailabilities)>
        GetOrLoadHardwareAsync(CancellationToken cancellationToken)
    {
        // Fast path: both values are already cached.
        if (_cachedHardwareProfile is HardwareProfile cachedProfile &&
            _cachedProviderAvailabilities is IReadOnlyList<ExecutionProviderAvailability> cachedAvailabilities)
        {
            return (cachedProfile, cachedAvailabilities);
        }

        await _hardwareCacheLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            // Double-check inside the lock in case another thread just populated the cache.
            if (_cachedHardwareProfile is HardwareProfile lockedProfile &&
                _cachedProviderAvailabilities is IReadOnlyList<ExecutionProviderAvailability> lockedAvailabilities)
            {
                return (lockedProfile, lockedAvailabilities);
            }

            HardwareProfile profile = await hardwareProfileProvider.GetCurrentAsync(cancellationToken).ConfigureAwait(false);
            IReadOnlyList<ExecutionProviderAvailability> availabilities = await executionProviderDiscovery.DiscoverAsync(
                profile,
                cancellationToken).ConfigureAwait(false);

            _cachedHardwareProfile = profile;
            _cachedProviderAvailabilities = availabilities;

            return (profile, availabilities);
        }
        finally
        {
            _hardwareCacheLock.Release();
        }
    }

    /// <summary>
    /// Builds a stable, sorted string snapshot of the currently excluded device indices,
    /// suitable for use as a plan cache key component.
    /// Returns an empty string when there are no exclusions or no device list is available.
    /// </summary>
    private static string BuildExclusionSnapshot(
        DeviceExclusionSet? exclusions,
        IReadOnlyList<DeviceEntry>? devices)
    {
        if (exclusions is null || devices is null)
        {
            return string.Empty;
        }

        // Collect indices of excluded devices in ascending order for a stable key.
        var excludedIndices = new List<int>();
        foreach (DeviceEntry device in devices)
        {
            if (exclusions.IsExcluded(device.DeviceIndex))
            {
                excludedIndices.Add(device.DeviceIndex);
            }
        }

        if (excludedIndices.Count == 0)
        {
            return string.Empty;
        }

        excludedIndices.Sort();
        return string.Join(',', excludedIndices);
    }

    private static string BuildDeviceInventorySnapshot(IReadOnlyList<DeviceEntry>? devices)
    {
        if (devices is null || devices.Count == 0)
        {
            return string.Empty;
        }

        return string.Join(
            ';',
            devices.OrderBy(static device => device.DeviceIndex).Select(static device =>
                string.Join(
                    ',',
                    device.DeviceIndex.ToString(CultureInfo.InvariantCulture),
                    ((int)device.Kind).ToString(CultureInfo.InvariantCulture),
                    device.HardwareVendorId?.ToString("X4", CultureInfo.InvariantCulture) ?? "-",
                    device.HardwareDeviceId?.ToString("X4", CultureInfo.InvariantCulture) ?? "-",
                    device.HardwareBindingKey ?? "-",
                    device.RuntimeBindingToken ?? "-",
                    device.DedicatedVramMb.ToString(CultureInfo.InvariantCulture),
                    device.SharedMemoryMb.ToString(CultureInfo.InvariantCulture),
                    string.Join('+', device.SupportedProviders.OrderBy(static provider => provider)))));
    }

    /// <summary>
    /// Stores a plan in the cache only if it is in a runnable (Ready or Verified) status.
    /// DownloadRequired and Blocked plans are intentionally not cached.
    /// </summary>
    private void TryCachePlan(PlanCacheKey key, StageRuntimePlan plan)
    {
        if (plan.Status.IsRunnable())
        {
            _planCache.TryAdd(key, plan);
        }
    }

    private sealed record PlanningSnapshot(
        HardwareProfile HardwareProfile,
        IReadOnlyList<ExecutionProviderAvailability> BaseProviderAvailabilities,
        IReadOnlyList<ExecutionProviderAvailability> ProviderAvailabilities,
        IReadOnlyList<DeviceEntry>? Devices,
        DeviceExclusionSet? EffectiveExclusions,
        PlanCacheKey CacheKey);

    private sealed record PlanningContext(
        StageRuntimePlanningRequest Request,
        StageRuntimeRequirements Requirements,
        HardwareProfile HardwareProfile,
        IReadOnlyList<ExecutionProviderAvailability> ProviderAvailabilities,
        IReadOnlyDictionary<string, IReadOnlyList<LocalModelCacheRecord>> CacheIndex,
        ConcurrentDictionary<string, bool> FileExistenceCache,
        bool PreferMigraphxOnAmdGpu,
        IReadOnlyList<DeviceEntry>? Devices,
        DeviceExclusionSet? EffectiveExclusions,
        RankedManifestEntry[] PlanEntries);

    /// <summary>
    /// Remembers the first blocked candidate plan without ending the search: a later candidate
    /// may still be runnable, and the blocked plan is only the answer when none is.
    /// </summary>
    private sealed class PlanSearch
    {
        public StageRuntimePlan? BlockedPlan { get; private set; }

        /// <summary>True when the candidate ends the search.</summary>
        public bool TryAccept(StageRuntimePlan? candidate)
        {
            if (candidate?.Status == StageRuntimePlanStatus.Blocked)
            {
                BlockedPlan ??= candidate;
                return false;
            }

            return candidate is not null;
        }
    }

    private async Task<StageRuntimePlan?> TryResolvePlanFromEntriesAsync(
        PlanningContext context,
        CancellationToken cancellationToken)
    {
        StageRuntimePlanningRequest request = context.Request;
        var search = new PlanSearch();
        foreach (RankedManifestEntry candidate in context.PlanEntries)
        {
            StageRuntimePlan? readyPlan = await planFactory.TryCreateReadyPlanAsync(
                request.Stage,
                context.Requirements,
                candidate,
                context.HardwareProfile,
                context.ProviderAvailabilities,
                context.CacheIndex,
                context.FileExistenceCache,
                request.PreferredExecutionProvider,
                request.RequirePreferredExecutionProvider,
                context.PreferMigraphxOnAmdGpu,
                request.NormalizedPreferredModelVariantAlias,
                request.SkipProviderSmokeTest,
                cancellationToken,
                context.Devices,
                context.EffectiveExclusions).ConfigureAwait(false);

            if (search.TryAccept(readyPlan))
            {
                return readyPlan;
            }
        }

        foreach (RankedManifestEntry candidate in context.PlanEntries)
        {
            StageRuntimePlan? downloadPlan = planFactory.TryCreateDownloadRequiredPlan(
                request.Stage,
                context.Requirements,
                candidate,
                context.HardwareProfile,
                context.ProviderAvailabilities,
                context.CacheIndex,
                context.FileExistenceCache,
                request.PreferredExecutionProvider,
                request.RequirePreferredExecutionProvider,
                context.PreferMigraphxOnAmdGpu,
                request.NormalizedPreferredModelVariantAlias,
                context.Devices,
                context.EffectiveExclusions);

            if (search.TryAccept(downloadPlan))
            {
                return downloadPlan;
            }
        }

        return search.BlockedPlan;
    }

    private static StageRuntimePlan AppendPreferredVariantFallbackWarning(
        StageRuntimePlan plan,
        string unavailableVariantAlias) =>
        plan with
        {
            Warnings =
            [
                ..plan.Warnings,
                new RuntimePlanWarning(
                    RuntimePlanWarningCode.PreferredOptimizedVariantUnavailable,
                    $"Selected optimized variant '{unavailableVariantAlias}' is not available for the requested model and provider. Using the base model instead.")
            ]
        };

    internal static IReadOnlyList<ExecutionProviderAvailability> ApplyDeviceExclusions(
        IReadOnlyList<ExecutionProviderAvailability> availabilities,
        IReadOnlyList<DeviceEntry> devices,
        DeviceExclusionSet exclusions)
    {
        // Build a HashSet of excluded device indices for O(1) lookups.
        var excludedIndices = new HashSet<int>();
        foreach (DeviceEntry device in devices)
        {
            if (exclusions.IsExcluded(device.DeviceIndex))
            {
                excludedIndices.Add(device.DeviceIndex);
            }
        }

        // Pre-group devices by provider so we can check eligibility without scanning all devices per provider.
        // Store concrete List values so Adds do not need a brittle abstract-to-concrete cast.
        var devicesByProvider = new Dictionary<ExecutionProviderKind, List<DeviceEntry>>();
        foreach (DeviceEntry device in devices)
        {
            foreach (ExecutionProviderKind provider in device.SupportedProviders)
            {
                if (!devicesByProvider.TryGetValue(provider, out var list))
                {
                    list = [];
                    devicesByProvider[provider] = list;
                }

                list.Add(device);
            }
        }

        var filtered = new List<ExecutionProviderAvailability>(availabilities.Count);

        foreach (ExecutionProviderAvailability availability in availabilities)
        {
            // CPU-only providers must land on the CPU entry (ResolvePlanDevice skips accelerator
            // entries that also advertise Cpu, as Linux AMD GPUs do), so an unexcluded GPU that
            // advertises Cpu cannot keep the CPU route eligible after the real CPU device is
            // excluded.
            bool hasEligibleDevice = devicesByProvider.TryGetValue(availability.Provider, out var providerDevices)
                && providerDevices.Any(device =>
                    !excludedIndices.Contains(device.DeviceIndex) &&
                    (availability.Provider is not (ExecutionProviderKind.Cpu or ExecutionProviderKind.Dnnl) ||
                     device.Kind == DeviceKind.Cpu));

            // The Linux OpenVINO catalog append chooses a device by type (NPU, GPU, CPU), not by
            // the planner's device index, so it could still land on an excluded device. Suppress
            // the route while any OpenVINO device is excluded.
            if (hasEligibleDevice
                && availability.Provider is ExecutionProviderKind.OpenVino
                && providerDevices!.Any(device => excludedIndices.Contains(device.DeviceIndex)))
            {
                filtered.Add(new ExecutionProviderAvailability(
                    availability.Provider,
                    false,
                    "OpenVino cannot be pinned to a device; unavailable while one of its devices is excluded for this run."));
                continue;
            }

            if (hasEligibleDevice)
            {
                filtered.Add(availability);
                continue;
            }

            filtered.Add(new ExecutionProviderAvailability(
                availability.Provider,
                false,
                $"{availability.Provider} has no eligible devices after applying current run exclusions."));
        }

        return filtered;
    }
}

/// <summary>
/// Immutable cache key for <see cref="StageRuntimePlan"/> results.
/// <para>
/// The <see cref="ExclusionSetSnapshot"/> encodes the active device exclusion state.
/// <see cref="DeviceInventorySnapshot"/> ensures a plan is not reused after the enumerated
/// inventory or its provider capabilities change.
/// </para>
/// <para>
/// Call <see cref="InvalidatePlanCache"/> after hardware or driver changes that the inventory
/// snapshot does not represent, such as a GPU architecture or provider runtime change.
/// </para>
/// </summary>
// RequireModelAlias is part of the key: a soft-alias request may fall through to a different
// model, and that plan must never be served to a request that requires the alias.
internal sealed record PlanCacheKey(
    RuntimeStage Stage,
    string? ModelAlias,
    bool RequireModelAlias,
    string? VariantAlias,
    ExecutionProviderKind? PreferredEp,
    bool RequireEp,
    string? SourceLanguage,
    string? TargetLanguage,
    string? ModelTier,
    string? PreferredEngineFamily,
    string ExclusionSetSnapshot,
    string DeviceInventorySnapshot,
    NvidiaGpuArchitectureBucket NvidiaGpuArchitecture,
    bool SkipProviderSmokeTest,
    long PolicyRevision,
    string? CoreMlRuntime);
