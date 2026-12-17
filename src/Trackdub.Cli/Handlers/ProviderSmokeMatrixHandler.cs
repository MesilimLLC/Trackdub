using System.Text.Json;
using System.Text.Json.Serialization;

using Trackdub.Composition.StarterPacks;
using Trackdub.Contracts;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Sdk;

namespace Trackdub.Cli.Handlers;

/// <summary>
/// Runs cached-model smoke targets across one or more execution providers and emits one JSON document.
/// Unlike the legacy provider smoke commands, target enumeration is cache/manifest-driven rather than
/// a hard-coded starter-pack catalog.
/// </summary>
internal static class ProviderSmokeMatrixHandler
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        Converters = { new JsonStringEnumConverter(JsonNamingPolicy.CamelCase) },
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
    };

    public static async Task<int> MatrixAsync(
        TrackdubSessionFactory factory,
        IReadOnlyList<ExecutionProviderKind> providers,
        IReadOnlyList<string>? modelFilter,
        IReadOnlyList<string>? variantFilter,
        bool listTargets,
        TextWriter output,
        TextWriter progressOutput,
        CancellationToken cancellationToken)
    {
        IAppStoragePaths storagePaths = factory.GetRequiredService<IAppStoragePaths>();

        if (!BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? manifestError))
        {
            var loadFailure = new MatrixOutput
            {
                Ready = false,
                Detail = manifestError ?? "Bundled model manifest was not found.",
            };
            await output.WriteLineAsync(JsonSerializer.Serialize(loadFailure, JsonOptions)).ConfigureAwait(false);
            return Program.ExitPipelineFailure;
        }

        IReadOnlyList<TrtRtxSmokeCatalog.Target> targets = CachedModelSmokeCatalog.Discover(
            registry!,
            storagePaths.ModelCacheDirectory,
            modelFilter,
            variantFilter);

        if (listTargets)
        {
            var listing = new MatrixOutput
            {
                Targets = targets
                    .Select(target => new TargetInfoOutput
                    {
                        Label = target.Label,
                        ModelReference = target.ModelReference,
                        Variant = target.Variant ?? "default",
                    })
                    .ToArray(),
            };
            await output.WriteLineAsync(JsonSerializer.Serialize(listing, JsonOptions)).ConfigureAwait(false);
            return Program.ExitSuccess;
        }

        IHardwareProfileProvider hardwareProfileProvider =
            factory.GetRequiredService<IHardwareProfileProvider>();
        IExecutionProviderDiscovery discovery =
            factory.GetRequiredService<IExecutionProviderDiscovery>();
        IExecutionProviderSmokeTester smokeTester =
            factory.GetRequiredService<IExecutionProviderSmokeTester>();
        IInferenceSessionPoolEvictor evictor =
            factory.GetRequiredService<IInferenceSessionPoolEvictor>();

        HardwareProfile hardwareProfile = await hardwareProfileProvider
            .GetCurrentAsync(cancellationToken)
            .ConfigureAwait(false);
        IReadOnlyList<ExecutionProviderAvailability> availabilities = await discovery
            .DiscoverAsync(hardwareProfile, cancellationToken)
            .ConfigureAwait(false);

        var providerResults = new List<ProviderMatrixOutput>();
        int totalAttempted = 0;
        int totalPassed = 0;
        int totalFailed = 0;
        int totalSkipped = 0;

        foreach (ExecutionProviderKind provider in providers.Distinct())
        {
            cancellationToken.ThrowIfCancellationRequested();

            string providerTag = ExecutionProviderTokens.ToCanonicalTag(provider);
            ExecutionProviderAvailability? availability = availabilities
                .FirstOrDefault(candidate => candidate.Provider == provider);
            bool isAvailable = provider is ExecutionProviderKind.Cpu
                || (availability?.IsAvailable ?? false);

            if (!isAvailable)
            {
                providerResults.Add(new ProviderMatrixOutput
                {
                    Provider = providerTag,
                    Ready = false,
                    Detail = availability?.Detail,
                    Skipped = targets.Count,
                });
                totalSkipped += targets.Count;
                continue;
            }

            if (targets.Count == 0)
            {
                providerResults.Add(new ProviderMatrixOutput
                {
                    Provider = providerTag,
                    Ready = true,
                    Detail = "No cached models matched the matrix filters.",
                });
                continue;
            }

            IReadOnlyList<CachedSmokeProviderTarget> providerTargets =
                CachedModelSmokeCatalog.DiscoverForProvider(
                    registry!,
                    storagePaths.ModelCacheDirectory,
                    provider,
                    modelFilter,
                    variantFilter);

            var runnableTargets = new List<TrtRtxSmokeCatalog.Target>();
            var targetOutputs = new List<TargetResultOutput>();
            int providerSkipped = 0;
            foreach (CachedSmokeProviderTarget providerTarget in providerTargets)
            {
                if (providerTarget.SkipReason is not null)
                {
                    providerSkipped++;
                    targetOutputs.Add(new TargetResultOutput
                    {
                        Label = providerTarget.Target.Label,
                        ModelReference = providerTarget.Target.ModelReference,
                        Variant = providerTarget.Target.Variant ?? "default",
                        Status = "skipped",
                        Detail = providerTarget.SkipReason,
                    });
                    continue;
                }

                runnableTargets.Add(providerTarget.Target);
            }

            var progress = new MatrixTargetProgress(progressOutput, providerTag);
            TrtRtxStarterPackSmokeReport report;

            try
            {
                report = await TrtRtxStarterPackSmokeRunner
                    .RunAsync(
                        storagePaths.ModelCacheDirectory,
                        smokeTester,
                        runnableTargets,
                        progress,
                        cancellationToken,
                        provider)
                    .ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
                throw;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException
                or InvalidOperationException or NotSupportedException)
            {
                providerResults.Add(new ProviderMatrixOutput
                {
                    Provider = providerTag,
                    Ready = true,
                    Detail = ex.Message,
                    Failed = 1,
                    Skipped = providerSkipped,
                    Targets = targetOutputs.ToArray(),
                });
                totalFailed++;
                totalSkipped += providerSkipped;
                continue;
            }
            finally
            {
                try
                {
                    await evictor.EvictAllIdleAsync(CancellationToken.None).ConfigureAwait(false);
                }
                catch (Exception ex)
                {
                    await progressOutput.WriteLineAsync(
                            $"[{providerTag}] Failed to evict idle inference sessions: {ex.Message}")
                        .ConfigureAwait(false);
                }
            }

            Dictionary<string, string> variantsByLabel = providerTargets.ToDictionary(
                target => target.Target.Label,
                target => target.Target.Variant ?? "default",
                StringComparer.OrdinalIgnoreCase);

            targetOutputs.AddRange(report.Targets.Select(target => new TargetResultOutput
            {
                Label = target.Label,
                ModelReference = target.ModelReference,
                Variant = variantsByLabel.TryGetValue(target.Label, out string? variant)
                    ? variant
                    : "default",
                Status = target.Status.ToString().ToLowerInvariant(),
                Detail = target.Detail,
            }));

            providerResults.Add(new ProviderMatrixOutput
            {
                Provider = providerTag,
                Ready = true,
                Attempted = report.Attempted,
                Passed = report.Passed,
                Failed = report.Failed,
                Skipped = report.Skipped + providerSkipped,
                Targets = targetOutputs.ToArray(),
            });

            totalAttempted += report.Attempted;
            totalPassed += report.Passed;
            totalFailed += report.Failed;
            totalSkipped += report.Skipped + providerSkipped;
        }

        var payload = new MatrixOutput
        {
            Ready = providerResults.All(result => result.Ready),
            Attempted = totalAttempted,
            Passed = totalPassed,
            Failed = totalFailed,
            Skipped = totalSkipped,
            Providers = providerResults.ToArray(),
        };

        await output.WriteLineAsync(JsonSerializer.Serialize(payload, JsonOptions)).ConfigureAwait(false);

        bool anyFailed = providerResults.Any(result => result.Failed > 0);
        bool anyNotReady = providerResults.Any(result => !result.Ready);
        bool anyAttempted = providerResults.Any(result => result.Attempted > 0);
        bool anyTargets = targets.Count > 0;
        return anyFailed || anyNotReady || (anyTargets && !anyAttempted)
            ? Program.ExitPipelineFailure
            : Program.ExitSuccess;
    }

    private sealed class MatrixTargetProgress(TextWriter progressOutput, string providerTag)
        : IProgress<TrtRtxStarterPackSmokeTargetResult>
    {
        public void Report(TrtRtxStarterPackSmokeTargetResult target)
        {
            string line = target.Status switch
            {
                TrtRtxStarterPackSmokeTargetStatus.Passed =>
                    $"PASS {target.Label} ({target.ModelReference})",
                TrtRtxStarterPackSmokeTargetStatus.Skipped =>
                    $"SKIP {target.Label}: {target.Detail ?? "model not cached locally"}",
                TrtRtxStarterPackSmokeTargetStatus.Failed =>
                    $"FAIL {target.Label}: {target.Detail ?? "smoke test failed"}",
                _ => $"{target.Label}: {target.Status}",
            };

            progressOutput.WriteLine($"[{providerTag}] {line}");
            progressOutput.Flush();
        }
    }

    private sealed class MatrixOutput
    {
        public string Scope { get; init; } = "provider-smoke-matrix";
        public bool Ready { get; init; } = true;
        public string? Detail { get; init; }
        public int Attempted { get; init; }
        public int Passed { get; init; }
        public int Failed { get; init; }
        public int Skipped { get; init; }
        public ProviderMatrixOutput[] Providers { get; init; } = [];
        public TargetInfoOutput[] Targets { get; init; } = [];
    }

    private sealed class ProviderMatrixOutput
    {
        public string Provider { get; init; } = string.Empty;
        public bool Ready { get; init; }
        public string? Detail { get; init; }
        public int Attempted { get; init; }
        public int Passed { get; init; }
        public int Failed { get; init; }
        public int Skipped { get; init; }
        public TargetResultOutput[] Targets { get; init; } = [];
    }

    private sealed class TargetInfoOutput
    {
        public string Label { get; init; } = string.Empty;
        public string ModelReference { get; init; } = string.Empty;
        public string Variant { get; init; } = "default";
    }

    private sealed class TargetResultOutput
    {
        public string Label { get; init; } = string.Empty;
        public string ModelReference { get; init; } = string.Empty;
        public string Variant { get; init; } = "default";
        public string Status { get; init; } = string.Empty;
        public string? Detail { get; init; }
    }
}
