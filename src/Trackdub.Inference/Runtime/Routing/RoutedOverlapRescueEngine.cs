using System.Security.Cryptography;
using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Domain;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Runtime.Routing;

public sealed class RoutedOverlapRescueEngine(
    IRuntimePlanner runtimePlanner,
    IEnumerable<IOverlapRescueEngineAdapter> adapters,
    IRuntimePlanningPreferences? runtimePlanningPreferences = null,
    BundledModelManifestRegistry? manifestRegistry = null)
    : IOverlapRescueEngine, IStageRuntimeExecutionReporter
{
    private readonly IRuntimePlanner runtimePlanner = runtimePlanner ?? throw new ArgumentNullException(nameof(runtimePlanner));
    private readonly IReadOnlyList<IOverlapRescueEngineAdapter> adapters = (adapters ?? throw new ArgumentNullException(nameof(adapters))).ToArray();

    public StageRuntimeExecutionSummary? LastExecutionSummary { get; private set; }

    public async Task<OverlapRescueResult> RescueAsync(
        OverlapRescueRequest request,
        IProgress<OverlapRescueProgress>? progress,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        LastExecutionSummary = null;
        (IOverlapRescueEngineAdapter adapter, StageRuntimePlan plan) = await SelectAdapterAsync(request, cancellationToken)
            .ConfigureAwait(false);

        if (request.RequiredModelId is { } required &&
            (!string.Equals(plan.ModelId, required, StringComparison.OrdinalIgnoreCase) ||
             plan.ModelIntegrityStatus != RuntimeModelIntegrityStatus.Verified ||
             plan.ModelRevisionHash is not { Length: 64 } digest || !digest.All(char.IsAsciiHexDigit) ||
             (request.PreferredModelVariantAlias is { Length: > 0 } variant && !string.Equals(plan.Variant, variant, StringComparison.OrdinalIgnoreCase)) ||
             (request.RequirePreferredExecutionProvider && ExecutionProviderRequest.ParsePreferredExecutionProvider(request.PreferredExecutionProvider, true) != plan.ExecutionProvider)))
            throw new InvalidOperationException("Explicit overlap rescue requires the selected model and variant with verified integrity.");

        if (request.RequiredModelId is not null)
            await VerifySelectedPackageAsync(request, plan, cancellationToken).ConfigureAwait(false);

        OverlapRescueResult result = await adapter.RescueAsync(request, plan, progress, cancellationToken).ConfigureAwait(false);
        LastExecutionSummary = adapter is IStageRuntimeExecutionReporter reporter
            ? reporter.LastExecutionSummary
            : null;
        if (request.RequiredModelId is null) return result;
        if (LastExecutionSummary is not { } actual ||
            !string.Equals(actual.ModelId, plan.ModelId, StringComparison.OrdinalIgnoreCase) ||
            !string.Equals(actual.ModelVariant, plan.Variant, StringComparison.OrdinalIgnoreCase) ||
            string.IsNullOrWhiteSpace(actual.SelectedProvider) ||
            (request.RequirePreferredExecutionProvider && (!plan.ExecutionProvider.HasValue ||
                ExecutionProviderRequest.ParsePreferredExecutionProvider(actual.SelectedProvider, true) != plan.ExecutionProvider)))
            throw new InvalidDataException("Explicit overlap execution did not attest the selected model, variant and required provider.");
        await VerifySelectedPackageAsync(request, plan, cancellationToken).ConfigureAwait(false);
        var metadata = new Dictionary<string, string>(result.Metadata ?? new Dictionary<string, string>(), StringComparer.Ordinal)
        {
            ["model_sha256"] = plan.ModelRevisionHash!,
            ["model_integrity"] = plan.ModelIntegrityStatus.ToString(),
        };
        return result with { Metadata = metadata };
    }

    private async Task VerifySelectedPackageAsync(OverlapRescueRequest request, StageRuntimePlan plan, CancellationToken token)
    {
        if (manifestRegistry is null || !manifestRegistry.TryResolve(request.RequiredModelId!, out var resolution) || resolution is null ||
            !resolution.Entry.CommercialAllowed || !resolution.Entry.CommercialSafeMode || resolution.Entry.Deprecated ||
            resolution.Entry.RequiresUserConsent || resolution.Entry.Task != "overlap-rescue" ||
            !string.Equals(resolution.Entry.EngineFamily, plan.EngineFamily, StringComparison.OrdinalIgnoreCase) ||
            string.IsNullOrWhiteSpace(plan.ModelRootPath) || string.IsNullOrWhiteSpace(plan.ModelEntryPath) || plan.IsLocalOptimizedVariant)
            throw new InvalidDataException("Explicit overlap requires a pinned commercially eligible package and exact native graph.");
        var entry = resolution.Entry;
        var variant = entry.Variants.FirstOrDefault(v => string.Equals(v.Alias, plan.Variant, StringComparison.OrdinalIgnoreCase));
        if (variant is null && entry.Variants.Count != 0)
            throw new InvalidDataException("Explicit overlap model variant is not pinned in the manifest.");
        string relativeGraph = Path.GetRelativePath(entry.RootDirectory, variant?.EntryPath ?? entry.DefaultBenchmarkEntryPath).Replace('\\', '/');
        string root = Path.GetFullPath(plan.ModelRootPath);
        StringComparison pathComparison = OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;
        if (!string.Equals(Path.GetFullPath(Path.Join(root, relativeGraph)), Path.GetFullPath(plan.ModelEntryPath), pathComparison))
            throw new InvalidDataException("Explicit overlap plan graph does not correspond to the pinned variant path.");
        var paths = entry.DownloadFiles.Concat(variant?.DownloadFiles ?? []).Append(relativeGraph).Distinct(StringComparer.OrdinalIgnoreCase);
        foreach (string relative in paths)
        {
            token.ThrowIfCancellationRequested();
            string key = relative.Replace('\\', '/');
            string path = Path.GetFullPath(Path.Join(root, key));
            string underRoot = Path.GetRelativePath(root, path);
            if (Path.IsPathRooted(key) || Path.IsPathRooted(underRoot) || underRoot == ".." || underRoot.StartsWith(".." + Path.DirectorySeparatorChar, StringComparison.Ordinal))
                throw new InvalidDataException("Explicit overlap model package path escaped its cache root.");
            bool graph = key.Equals(relativeGraph, StringComparison.OrdinalIgnoreCase);
            string expected = entry.DownloadFileHashes.TryGetValue(key, out string? pinned) ? pinned : graph ? entry.Sha256 : string.Empty;
            if (expected.Length != 64 || !expected.All(char.IsAsciiHexDigit) ||
                (graph && !string.Equals(plan.ModelRevisionHash, expected, StringComparison.OrdinalIgnoreCase)))
                throw new InvalidDataException("Explicit overlap model package lacks a matching digest pin.");
            await using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1024 * 1024, FileOptions.Asynchronous);
            string actual = Convert.ToHexString(await SHA256.HashDataAsync(file, token).ConfigureAwait(false));
            if (!string.Equals(actual, expected, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException("Explicit overlap model package digest does not match the manifest.");
        }
    }

    private async Task<(IOverlapRescueEngineAdapter Adapter, StageRuntimePlan Plan)> SelectAdapterAsync(
        OverlapRescueRequest request,
        CancellationToken cancellationToken)
    {
        StageRuntimePlanningRequest planningRequest = await StageRuntimePlanningRequestFactory.ApplyPreferredModelTierAsync(
            new StageRuntimePlanningRequest(
                RuntimeStage.OverlapRescue,
                request.PreferredModelAlias,
                PreferredExecutionProvider: ExecutionProviderRequest.ParsePreferredExecutionProvider(
                    request.PreferredExecutionProvider,
                    request.RequirePreferredExecutionProvider),
                RequirePreferredExecutionProvider: request.RequirePreferredExecutionProvider,
                PreferredModelVariantAlias: request.PreferredModelVariantAlias),
            runtimePlanningPreferences,
            cancellationToken).ConfigureAwait(false);

        StageRuntimePlan plan = await runtimePlanner.PlanAsync(planningRequest, cancellationToken).ConfigureAwait(false);
        IOverlapRescueEngineAdapter adapter = InferenceEngineAdapterSelector.SelectForPlan(RuntimeStage.OverlapRescue, plan, adapters);
        return (adapter, plan);
    }
}
