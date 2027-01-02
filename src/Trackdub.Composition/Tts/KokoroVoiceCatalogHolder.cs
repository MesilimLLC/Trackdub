using Trackdub.Contracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Apple;
using Trackdub.Inference.Onnx;
using Trackdub.Inference.Onnx.Kokoro;
using Trackdub.Infrastructure.Logging;

namespace Trackdub.Composition.Tts;

/// <summary>
/// Holds the process-wide Kokoro catalog, initialized asynchronously during host startup.
/// Scope resolution reads the current snapshot and never performs filesystem enumeration.
/// </summary>
public sealed class KokoroVoiceCatalogHolder
{
    private readonly BenchmarkModelPathResolver modelPathResolver;
    private readonly IApplicationLogger logger;
    private readonly string? fluidAudioKokoroModelsDirectory;
    private readonly SemaphoreSlim initializeGate = new(1, 1);
    private IVoiceCatalog catalog = KokoroVoiceCatalog.KnownAvailable();
    private volatile bool initialized;

    public KokoroVoiceCatalogHolder(
        BenchmarkModelPathResolver modelPathResolver,
        IApplicationLogger logger)
        : this(modelPathResolver, logger, fluidAudioKokoroModelsDirectory: null)
    {
    }

    internal KokoroVoiceCatalogHolder(
        BenchmarkModelPathResolver modelPathResolver,
        IApplicationLogger logger,
        string? fluidAudioKokoroModelsDirectory)
    {
        this.modelPathResolver = modelPathResolver ?? throw new ArgumentNullException(nameof(modelPathResolver));
        this.logger = logger ?? throw new ArgumentNullException(nameof(logger));
        this.fluidAudioKokoroModelsDirectory = fluidAudioKokoroModelsDirectory;
    }

    public IVoiceCatalog Current => Volatile.Read(ref catalog);

    public async Task InitializeAsync(CancellationToken cancellationToken)
    {
        if (initialized)
        {
            return;
        }

        await initializeGate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            if (initialized)
            {
                return;
            }

            await LoadCatalogCoreAsync().ConfigureAwait(false);

            initialized = true;
        }
        finally
        {
            initializeGate.Release();
        }
    }

    /// <summary>
    /// Re-reads the voice catalog from disk, replacing the snapshot even when already
    /// initialized. Called after a model install/uninstall that may have added or removed
    /// voice packs (e.g. a delta install): without this the singleton would serve
    /// pre-install state until the next process restart.
    /// </summary>
    public async Task RefreshAsync(CancellationToken cancellationToken)
    {
        await initializeGate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await LoadCatalogCoreAsync().ConfigureAwait(false);

            initialized = true;
        }
        finally
        {
            initializeGate.Release();
        }
    }

    /// <summary>
    /// Drops the initialized flag so the next <see cref="InitializeAsync"/> reloads from
    /// disk. A cheap synchronous alternative to <see cref="RefreshAsync"/> for callers
    /// that cannot await; the catalog itself is replaced on the next initialization.
    /// </summary>
    public void Invalidate() => initialized = false;

    private async Task LoadCatalogCoreAsync()
    {
        IVoiceCatalog onnxCatalog = await LoadOnnxCatalogAsync().ConfigureAwait(false);
        IReadOnlyList<string> appleVoiceIds = FluidAudioKokoroVoiceLocator.DiscoverVoiceIds(fluidAudioKokoroModelsDirectory);
        if (appleVoiceIds.Count == 0)
        {
            Volatile.Write(ref catalog, onnxCatalog);
            return;
        }

        HashSet<string> mergedIds = new(StringComparer.Ordinal);
        foreach (VoiceCatalogEntry voice in onnxCatalog.GetVoices())
        {
            mergedIds.Add(voice.VoiceId);
        }

        foreach (string voiceId in appleVoiceIds)
        {
            mergedIds.Add(voiceId);
        }

        Volatile.Write(ref catalog, KokoroVoiceCatalog.FromVoiceIds(mergedIds));
    }

    private async Task<IVoiceCatalog> LoadOnnxCatalogAsync()
    {
        try
        {
            BenchmarkModelCandidate candidate = modelPathResolver.ResolveSingle("kokoro-onnx");
            string? modelRootPath = candidate.RootDirectory ?? Path.GetDirectoryName(candidate.ModelPath);
            if (!string.IsNullOrWhiteSpace(modelRootPath))
            {
                modelRootPath = KokoroVoiceCatalog.ResolveRootContainingVoices(modelRootPath);
                if (!string.IsNullOrWhiteSpace(modelRootPath))
                {
                    return await KokoroVoiceCatalog.LoadAsync(modelRootPath).ConfigureAwait(false);
                }
            }

            return KokoroVoiceCatalog.Empty();
        }
        catch (Exception ex) when (ex is FileNotFoundException or DirectoryNotFoundException)
        {
            // The ONNX model root is absent (not installed, or removed by an uninstall).
            // Apple FluidAudio Kokoro voices may still be present and are merged by the caller.
            logger.LogWarning("Kokoro ONNX model root is absent; checking Apple Kokoro voice packs.", ex);
            return KokoroVoiceCatalog.Empty();
        }
        catch (Exception ex)
        {
            logger.LogWarning("Kokoro model path could not be resolved or catalog loaded; using known-available voices.", ex);
            return KokoroVoiceCatalog.KnownAvailable();
        }
    }
}
