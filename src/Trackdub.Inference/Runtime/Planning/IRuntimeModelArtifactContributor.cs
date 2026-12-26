using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Runtime.Planning;

public enum RuntimeModelArtifactKind
{
    FileBacked = 0,
    OsProvidedAsset = 1
}

public sealed record RuntimeModelArtifactDescriptor(
    string BackendId,
    string ModelId,
    string EngineFamily,
    RuntimeStage Stage,
    RuntimeModelArtifactKind Kind,
    string? Version,
    string? Sha256,
    bool IsReady,
    string? ReadinessDetail,
    IReadOnlyList<string>? RelativeFiles = null);

public interface IRuntimeModelArtifactContributor
{
    string BackendId { get; }

    int Priority { get; }

    Task<IReadOnlyList<RuntimeModelArtifactDescriptor>> GetArtifactsAsync(
        CancellationToken cancellationToken = default);
}

public sealed class ManifestFileModelArtifactContributor(
    BundledModelManifestRegistry manifestRegistry,
    IModelCacheInventory modelCacheInventory,
    string backendId = "onnx",
    int priority = 100) : IRuntimeModelArtifactContributor
{
    private readonly BundledModelManifestRegistry manifestRegistry =
        manifestRegistry ?? throw new ArgumentNullException(nameof(manifestRegistry));
    private readonly IModelCacheInventory modelCacheInventory =
        modelCacheInventory ?? throw new ArgumentNullException(nameof(modelCacheInventory));

    public string BackendId { get; } = ValidateBackendId(backendId);

    public int Priority { get; } = priority;

    public async Task<IReadOnlyList<RuntimeModelArtifactDescriptor>> GetArtifactsAsync(
        CancellationToken cancellationToken = default)
    {
        IReadOnlyList<LocalModelCacheRecord> cacheRecords =
            await modelCacheInventory.LoadAsync(cancellationToken).ConfigureAwait(false);
        var cachedByModelId = cacheRecords
            .GroupBy(static record => record.ModelId, StringComparer.OrdinalIgnoreCase)
            .ToDictionary(static group => group.Key, static group => group.ToArray(), StringComparer.OrdinalIgnoreCase);

        var artifacts = new List<RuntimeModelArtifactDescriptor>(manifestRegistry.Entries.Count);
        foreach (BundledModelManifestEntry entry in manifestRegistry.Entries)
        {
            if (!TryMapTaskToStage(entry.Task, out RuntimeStage stage))
            {
                continue;
            }

            bool hasCache = cachedByModelId.TryGetValue(entry.ModelId, out LocalModelCacheRecord[]? records) &&
                records.Length > 0;
            IReadOnlyList<string> relativeFiles = entry.Variants.Count > 0
                ? entry.Variants
                    .SelectMany(static variant => variant.DownloadFiles.Count > 0
                        ? variant.DownloadFiles
                        : [variant.EntryPath])
                    .Where(static path => !string.IsNullOrWhiteSpace(path))
                    .Distinct(StringComparer.OrdinalIgnoreCase)
                    .ToArray()
                : string.IsNullOrWhiteSpace(entry.DefaultBenchmarkEntryPath)
                    ? []
                    : [entry.DefaultBenchmarkEntryPath];

            artifacts.Add(new RuntimeModelArtifactDescriptor(
                BackendId: BackendId,
                ModelId: entry.ModelId,
                EngineFamily: entry.EngineFamily,
                Stage: stage,
                Kind: RuntimeModelArtifactKind.FileBacked,
                Version: entry.Revision,
                Sha256: string.IsNullOrWhiteSpace(entry.Sha256) ? null : entry.Sha256,
                IsReady: hasCache,
                ReadinessDetail: hasCache ? "Present in local model cache." : "Not present in local model cache.",
                RelativeFiles: relativeFiles));
        }

        return artifacts;
    }

    private static bool TryMapTaskToStage(string task, out RuntimeStage stage)
    {
        stage = task.ToLowerInvariant() switch
        {
            "vad" => RuntimeStage.Vad,
            "asr" => RuntimeStage.Asr,
            "translation" => RuntimeStage.Translation,
            "diarization" => RuntimeStage.Diarization,
            "separation" => RuntimeStage.Separation,
            "overlap-rescue" => RuntimeStage.OverlapRescue,
            "speech-enhancement" => RuntimeStage.SpeechEnhancement,
            "tts" => RuntimeStage.Tts,
            "forced-alignment" => RuntimeStage.LipSync,
            "text-refinement" => RuntimeStage.TextRefinement,
            "lip-synthesis" => RuntimeStage.LipSynthesis,
            _ => (RuntimeStage)(-1)
        };
        return (int)stage >= 0;
    }

    private static string ValidateBackendId(string value)
    {
        if (string.IsNullOrWhiteSpace(value))
        {
            throw new ArgumentException("BackendId must not be empty or whitespace.", nameof(value));
        }

        return value.Trim();
    }
}

public sealed class CompositeRuntimeModelArtifactCatalog
{
    private readonly IReadOnlyList<IRuntimeModelArtifactContributor> contributors;
    private readonly SemaphoreSlim cacheLock = new(1, 1);
    private IReadOnlyList<RuntimeModelArtifactDescriptor>? cachedArtifacts;

    public CompositeRuntimeModelArtifactCatalog(IEnumerable<IRuntimeModelArtifactContributor> contributors)
    {
        ArgumentNullException.ThrowIfNull(contributors);
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var ordered = new List<IRuntimeModelArtifactContributor>();
        foreach (IRuntimeModelArtifactContributor contributor in contributors)
        {
            ArgumentNullException.ThrowIfNull(contributor);
            if (string.IsNullOrWhiteSpace(contributor.BackendId))
            {
                throw new ArgumentException("Artifact contributor BackendId must not be empty or whitespace.", nameof(contributors));
            }

            if (!seen.Add(contributor.BackendId.Trim()))
            {
                throw new ArgumentException(
                    $"Duplicate model artifact contributor BackendId '{contributor.BackendId}'.",
                    nameof(contributors));
            }

            ordered.Add(contributor);
        }

        this.contributors = ordered
            .OrderBy(static c => c.Priority)
            .ThenBy(static c => c.BackendId, StringComparer.OrdinalIgnoreCase)
            .ToArray();
    }

    public async Task<IReadOnlyList<RuntimeModelArtifactDescriptor>> GetArtifactsAsync(
        CancellationToken cancellationToken = default)
    {
        if (cachedArtifacts is { } cached)
        {
            return cached;
        }

        await cacheLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            if (cachedArtifacts is { } alreadyLoaded)
            {
                return alreadyLoaded;
            }

            var seenKeys = new HashSet<(string BackendId, string ModelId, string EngineFamily)>();
            var results = new List<RuntimeModelArtifactDescriptor>();
            foreach (IRuntimeModelArtifactContributor contributor in contributors)
            {
                IReadOnlyList<RuntimeModelArtifactDescriptor> items =
                    await contributor.GetArtifactsAsync(cancellationToken).ConfigureAwait(false);
                foreach (RuntimeModelArtifactDescriptor item in items)
                {
                    var key = (
                        item.BackendId.ToLowerInvariant(),
                        item.ModelId.ToLowerInvariant(),
                        item.EngineFamily.ToLowerInvariant());
                    if (!seenKeys.Add(key))
                    {
                        throw new InvalidOperationException(
                            $"Duplicate model artifact '{item.ModelId}' for backend '{item.BackendId}' and engine family '{item.EngineFamily}'.");
                    }

                    results.Add(item);
                }
            }

            cachedArtifacts = results;
            return results;
        }
        finally
        {
            cacheLock.Release();
        }
    }

    public void Invalidate()
    {
        cacheLock.Wait();
        try
        {
            cachedArtifacts = null;
        }
        finally
        {
            cacheLock.Release();
        }
    }
}
