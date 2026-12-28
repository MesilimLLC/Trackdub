using System.Text.Json;

using Trackdub.Contracts;
using Trackdub.Contracts.Licensing;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Sdk;

namespace Trackdub.Cli.Handlers;

/// <summary>
/// Extended model inventory operations for the CLI.
/// </summary>
internal static class ModelsHandler
{
    public static async Task<IReadOnlyList<ModelInventoryEntry>> GetInventoryAsync(
        TrackdubSessionFactory factory,
        CancellationToken cancellationToken)
    {
        IModelInventoryService inventory = factory.GetRequiredService<IModelInventoryService>();
        return await inventory.GetAllAsync(cancellationToken).ConfigureAwait(false);
    }

    public static async Task<ModelDownloadResult> DownloadModelAsync(
        TrackdubSessionFactory factory,
        string modelId,
        IProgress<ModelDownloadProgress>? progress,
        CancellationToken cancellationToken) =>
        await DownloadModelAsync(factory, modelId, variantAlias: null, progress, cancellationToken)
            .ConfigureAwait(false);

    public static async Task<ModelDownloadResult> DownloadModelAsync(
        TrackdubSessionFactory factory,
        string modelId,
        string? variantAlias,
        IProgress<ModelDownloadProgress>? progress,
        CancellationToken cancellationToken,
        bool acceptLicense = false)
    {
        if (acceptLicense)
        {
            await AcceptCatalogLicenseAsync(factory, modelId, cancellationToken).ConfigureAwait(false);
        }

        IModelDownloadOrchestrator orchestrator = factory.GetRequiredService<IModelDownloadOrchestrator>();
        try
        {
            return await orchestrator
                .DownloadAsync(modelId, variantAlias, progress, cancellationToken)
                .ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
            return new ModelDownloadResult(
                modelId,
                Success: false,
                NewState: ModelCacheState.Missing,
                FailureReason: "Download cancelled.",
                Cancelled: true);
        }
    }

    /// <summary>
    /// Persists the license flag named by a component-package entry before its download. Entries
    /// without a license flag, and unknown model ids, are left to the orchestrator to report.
    /// </summary>
    private static async Task AcceptCatalogLicenseAsync(
        TrackdubSessionFactory factory,
        string modelId,
        CancellationToken cancellationToken)
    {
        IReadOnlyList<ModelInventoryEntry> entries = await GetInventoryAsync(factory, cancellationToken).ConfigureAwait(false);
        ModelInventoryEntry? entry = entries.FirstOrDefault(candidate =>
            candidate.ModelId.Equals(modelId, StringComparison.OrdinalIgnoreCase)
            || candidate.Aliases.Contains(modelId, StringComparer.OrdinalIgnoreCase));
        string? flag = entry?.LicenseAcceptanceSetting;
        if (!string.IsNullOrWhiteSpace(flag))
        {
            IStudioSettingsService settingsService = factory.GetRequiredService<IStudioSettingsService>();
            StudioSettings settings = await settingsService.LoadAsync(cancellationToken).ConfigureAwait(false);
            if (settings.TryAcceptLicense(flag, out StudioSettings accepted))
            {
                await settingsService.SaveAsync(accepted, cancellationToken).ConfigureAwait(false);
                await factory.PersistCatalogLicenseAsync(flag, cancellationToken).ConfigureAwait(false);
                Console.Error.WriteLine($"Accepted license flag {flag} for {entry!.ModelId}.");
            }
        }
    }

    public static async Task<int> VerifyAsync(
        TrackdubSessionFactory factory,
        string? modelId,
        TextWriter output,
        CancellationToken cancellationToken)
    {
        IModelCacheVerifier verifier = factory.GetRequiredService<IModelCacheVerifier>();

        if (modelId is not null)
        {
            ModelVerificationResult result = await verifier
                .VerifyAsync(modelId, cancellationToken)
                .ConfigureAwait(false);

            var payload = new ModelVerifyRow
            {
                ModelId = result.ModelId,
                PreviousState = result.PreviousState,
                NewState = result.NewState,
                HashMatch = result.HashMatch,
                FailureReason = result.FailureReason,
                Skipped = result.Skipped,
            };

            string json = JsonSerializer.Serialize(payload, CliJsonOptions.Default);
            await output.WriteLineAsync(json).ConfigureAwait(false);
            // A targeted verification must never masquerade as a pass when no checksum ran.
            return result.Skipped || !result.HashMatch ? Program.ExitPipelineFailure : Program.ExitSuccess;
        }

        IReadOnlyList<ModelVerificationResult> results = await verifier
            .VerifyAllAsync(cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        var rows = results
            .Select(result => new ModelVerifyRow
            {
                ModelId = result.ModelId,
                PreviousState = result.PreviousState,
                NewState = result.NewState,
                HashMatch = result.HashMatch,
                FailureReason = result.FailureReason,
                Skipped = result.Skipped,
            })
            .ToList();

        await output.WriteLineAsync(JsonSerializer.Serialize(rows, CliJsonOptions.Default)).ConfigureAwait(false);
        // Managed (OS/worker) assets are verified by their owning worker, so they are excluded
        // from the exit-status computation instead of passing or failing the checksum gate.
        return AllVerified(rows) ? Program.ExitSuccess : Program.ExitPipelineFailure;
    }

    public static async Task<int> BundleNeededAsync(
        TrackdubSessionFactory factory,
        TextWriter output,
        CancellationToken cancellationToken)
    {
        var checker = new TrackdubPipelineReadinessChecker(factory);
        PipelineReadinessReport report = await checker
            .EvaluateDefaultPipelineAsync(cancellationToken: cancellationToken)
            .ConfigureAwait(false);

        IModelInventoryService inventory = factory.GetRequiredService<IModelInventoryService>();
        IReadOnlyList<ModelInventoryEntry> entries = await inventory
            .GetAllAsync(cancellationToken)
            .ConfigureAwait(false);

        var needed = report.Stages
            .Where(stage => stage.Status.IsBlocking())
            .Select(stage => new BundleNeededRow
            {
                Stage = stage.StageName,
                ReadinessState = stage.Status,
                ModelId = stage.ModelId,
                ModelAlias = stage.ModelAlias,
                Detail = stage.Detail,
                DownloadCommand = stage.ModelId is not null
                    ? $"trackdub models download {stage.ModelId}"
                    : null,
                InventoryState = entries.FirstOrDefault(entry =>
                        string.Equals(entry.ModelId, stage.ModelId, StringComparison.OrdinalIgnoreCase))
                    ?.State,
            })
            .ToList();

        var payload = new BundleNeededOutput
        {
            Ready = report.IsRunReady,
            Models = needed,
        };

        string json = JsonSerializer.Serialize(payload, CliJsonOptions.Default);
        await output.WriteLineAsync(json).ConfigureAwait(false);
        return report.IsRunReady ? Program.ExitSuccess : Program.ExitPipelineFailure;
    }

    public static IReadOnlyList<ModelInventoryEntry> FilterStatusEntries(
        IReadOnlyList<ModelInventoryEntry> entries,
        string? filter,
        bool missingOnly)
    {
        IEnumerable<ModelInventoryEntry> query = entries;

        if (!string.IsNullOrWhiteSpace(filter))
        {
            if (filter.StartsWith("stage:", StringComparison.OrdinalIgnoreCase))
            {
                string stageName = filter["stage:".Length..].Trim();
                string taskName = MapStageToTask(stageName);
                query = query.Where(entry =>
                    string.Equals(entry.Task, taskName, StringComparison.OrdinalIgnoreCase));
            }
            else
            {
                query = query.Where(entry =>
                    entry.ModelId.Contains(filter, StringComparison.OrdinalIgnoreCase)
                    || entry.DisplayName.Contains(filter, StringComparison.OrdinalIgnoreCase)
                    || (entry.Aliases?.Any(alias =>
                        alias.Contains(filter, StringComparison.OrdinalIgnoreCase)) ?? false));
            }
        }

        if (missingOnly)
        {
            query = query.Where(entry =>
                entry.State is not ModelCacheState.Ready and not ModelCacheState.Installed);
        }

        return query.ToList();
    }

    /// <summary>
    /// Entries <c>--all-missing</c> downloads. Component packages are excluded: they are multi-GB native
    /// bundles that need explicit license consent, so they are only installed by id.
    /// </summary>
    internal static IReadOnlyList<ModelInventoryEntry> SelectAllMissingTargets(IReadOnlyList<ModelInventoryEntry> entries) =>
        [.. entries
            .Where(entry => entry.CommercialAllowed)
            .Where(entry => !entry.IsComponentPackage)
            .Where(entry => entry.CanAutoDownload)
            .Where(entry => entry.State is not ModelCacheState.Ready and not ModelCacheState.Installed)];

    internal static IReadOnlyList<ModelInventoryEntry> SelectSkippedComponentPackages(IReadOnlyList<ModelInventoryEntry> entries) =>
        [.. entries.Where(static entry =>
            entry.IsComponentPackage && entry.State is not ModelCacheState.Ready and not ModelCacheState.Installed)];

    public static async Task<int> DownloadAllMissingAsync(
        TrackdubSessionFactory factory,
        CancellationToken cancellationToken)
    {
        IModelInventoryService inventory = factory.GetRequiredService<IModelInventoryService>();
        IReadOnlyList<ModelInventoryEntry> entries = await inventory
            .GetAllAsync(cancellationToken)
            .ConfigureAwait(false);

        IModelDownloadOrchestrator orchestrator = factory.GetRequiredService<IModelDownloadOrchestrator>();
        IReadOnlyList<ModelInventoryEntry> missing = SelectAllMissingTargets(entries);

        foreach (ModelInventoryEntry component in SelectSkippedComponentPackages(entries))
        {
            string alias = component.Aliases.Count > 0 ? component.Aliases[0] : component.ModelId;
            Console.WriteLine(
                $"Skipped component package {component.ModelId}; install it explicitly with 'trackdub models download {alias} --accept-license'.");
        }

        if (missing.Count == 0)
        {
            Console.WriteLine("No missing commercial bundled models to download.");
            return Program.ExitSuccess;
        }

        bool allSucceeded = true;
        foreach (ModelInventoryEntry entry in missing)
        {
            ModelDownloadResult result = await orchestrator
                .DownloadAsync(entry.ModelId, cancellationToken: cancellationToken)
                .ConfigureAwait(false);

            if (result.Cancelled)
            {
                Console.WriteLine($"Download cancelled for {entry.ModelId}.");
                return Program.ExitCancelled;
            }

            if (!result.Success)
            {
                allSucceeded = false;
                CliErrorReporter.ReportError(
                    ErrorCode.ModelNotAvailable,
                    result.FailureReason ?? $"Download failed for '{entry.ModelId}'.");
            }
            else
            {
                Console.WriteLine($"Downloaded {entry.ModelId} ({result.NewState}).");
            }
        }

        return allSucceeded ? Program.ExitSuccess : Program.ExitPipelineFailure;
    }

    private static string MapStageToTask(string stageName) =>
        stageName.ToLowerInvariant() switch
        {
            "separation" => "separation",
            "vad" => "vad",
            "diarization" => "diarization",
            "asr" => "asr",
            "translation" => "translation",
            "tts" => "tts",
            _ => stageName,
        };

    internal static bool AllVerified(IEnumerable<ModelVerifyRow> rows) =>
        rows.Where(row => !row.Skipped).All(row => row.HashMatch);

    internal sealed class ModelVerifyRow
    {
        public string? ModelId { get; init; }
        public ModelCacheState PreviousState { get; init; }
        public ModelCacheState NewState { get; init; }
        public bool HashMatch { get; init; }
        public string? FailureReason { get; init; }
        public bool Skipped { get; init; }
    }

    private sealed class BundleNeededOutput
    {
        public bool Ready { get; init; }
        public List<BundleNeededRow>? Models { get; init; }
    }

    private sealed class BundleNeededRow
    {
        public string? Stage { get; init; }
        public ReadinessState ReadinessState { get; init; }
        public string? ModelId { get; init; }
        public string? ModelAlias { get; init; }
        public string? Detail { get; init; }
        public ModelCacheState? InventoryState { get; init; }
        public string? DownloadCommand { get; init; }
    }
}
