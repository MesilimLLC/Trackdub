using System.Linq;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Pool;
using Trackdub.Inference.Onnx.Qwen3Tts.Models;

namespace Trackdub.Inference.Onnx.Qwen3Tts;

/// <summary>
/// Residency pins for the Qwen3-TTS graphs, created through
/// <see cref="OnnxExecutionSessionFactory"/> pooling instead of direct
/// <c>new InferenceSession</c> calls. Ownership of each holder transfers to the model
/// wrapper that runs that graph (language model, vocoder, speaker encoder); disposing a
/// holder returns its lease to the pool rather than disposing the shared session.
/// </summary>
internal sealed class Qwen3TtsPooledSessions : IDisposable
{
    private Qwen3TtsPooledSessions(
        QwenPooledSession prefill,
        QwenPooledSession decode,
        QwenPooledSession codePredictor,
        QwenPooledSession vocoder,
        QwenPooledSession? speakerEncoder,
        QwenPooledSession? speechTokenizer)
    {
        Prefill = prefill;
        Decode = decode;
        CodePredictor = codePredictor;
        Vocoder = vocoder;
        SpeakerEncoder = speakerEncoder;
        SpeechTokenizer = speechTokenizer;
    }

    public QwenPooledSession Prefill { get; }

    public QwenPooledSession Decode { get; }

    public QwenPooledSession CodePredictor { get; }

    public QwenPooledSession Vocoder { get; }

    public QwenPooledSession? SpeakerEncoder { get; }

    public QwenPooledSession? SpeechTokenizer { get; }

    /// <summary>
    /// The speech tokenizer (<c>tokenizer12hz_encode.onnx</c>) is only needed to encode the
    /// reference audio for ICL mode, i.e. when a Base request carries a reference transcript.
    /// CustomVoice does not pay its residency pin or admission estimate.
    /// This selector also supports lower-level embedding-only requests, but
    /// <see cref="Qwen3TtsEngine"/> requires transcripts for Base cloning, so all accepted
    /// Base engine requests remain subject to speech-tokenizer admission and pinning.
    /// </summary>
    internal static bool RequiresSpeechTokenizerPin(
        bool isBaseModel,
        bool requestCarriesRefText,
        bool speechTokenizerFileExists) =>
        isBaseModel && requestCarriesRefText && speechTokenizerFileExists;

    /// <summary>
    /// Fails before any residency pin when the graphs <see cref="CreateAsync"/> pins cannot all
    /// fit their buckets' budgets. Pins are held until the engine is disposed and are never
    /// evictable, so an unfittable set would pin the first graphs and then wait forever for the
    /// rest. The talker prefill, decode and code predictor graphs are also leased together for
    /// each synthesis; the vocoder and speaker encoder run on their own providers.
    /// </summary>
    internal static void ValidateAdmission(
        Qwen3TtsModelFiles modelFiles,
        PooledProviderRequest providerRequest,
        ExecutionProviderKind selectedProvider,
        ExecutionProviderKind vocoderProvider,
        bool requestRequiresSpeechTokenizer = false,
        ExecutionProviderKind speechTokenizerProvider = ExecutionProviderKind.Cpu)
    {
        string modelDir = modelFiles.RootDirectory;
        bool talkerMayFallBack = providerRequest.AllowTrtInitFallback
            && selectedProvider is ExecutionProviderKind.TensorRTRtx;
        bool vocoderMayFallBack = providerRequest.AllowTrtInitFallback
            && vocoderProvider is ExecutionProviderKind.TensorRTRtx;
        bool speechTokenizerMayFallBack = providerRequest.AllowTrtInitFallback
            && speechTokenizerProvider is ExecutionProviderKind.TensorRTRtx;

        var graphs = new List<(string FileName, ExecutionProviderKind Provider, bool MayFallBack)>
        {
            ("talker_prefill.onnx", selectedProvider, talkerMayFallBack),
            ("talker_decode.onnx", selectedProvider, talkerMayFallBack),
            ("code_predictor.onnx", selectedProvider, talkerMayFallBack),
            ("vocoder.onnx", vocoderProvider, vocoderMayFallBack),
        };
        if (modelFiles.IsBaseModel)
        {
            graphs.Add(("speaker_encoder.onnx", selectedProvider, talkerMayFallBack));
            if (RequiresSpeechTokenizerPin(
                    modelFiles.IsBaseModel,
                    requestRequiresSpeechTokenizer,
                    File.Exists(modelFiles.SpeechTokenizerPath)))
            {
                graphs.Add(("tokenizer12hz_encode.onnx", speechTokenizerProvider, speechTokenizerMayFallBack));
            }
        }

        // Pinned keys take their OpenVINO residency from the factory (WithOpenVinoResidency), so
        // the preflight must place them in the same bucket: host RAM under the CPU proxy.
        bool openVinoCpuProxy = OnnxExecutionSessionFactory.UseOpenVinoCpuProxy;
        InferenceSessionPool.Shared.ValidateConcurrentLeaseAdmission(
            graphs
                .Select(graph => new InferenceSessionPool.ConcurrentLeaseGraph(
                    graph.Provider,
                    providerRequest.DeviceIndex,
                    SessionPoolKey.EstimateVramMb(Path.Join(modelDir, graph.FileName), graph.Provider, graph.MayFallBack),
                    openVinoCpuProxy,
                    providerRequest.HardwareBindingKey))
                .ToArray());
    }

    public static async Task<Qwen3TtsPooledSessions> CreateAsync(
        Qwen3TtsModelFiles modelFiles,
        PooledProviderRequest providerRequest,
        ExecutionProviderKind vocoderProvider,
        CancellationToken cancellationToken,
        ExecutionProviderKind speechTokenizerProvider = ExecutionProviderKind.Cpu,
        bool requestRequiresSpeechTokenizer = false)
    {
        string modelDir = modelFiles.RootDirectory;

        // The graphs are separate multi-GB files and ValidateAdmission has already shown they fit
        // together, so load them concurrently. Creating them one after another took about 70 s on a
        // 4-vCPU L4, nearly all of it weight loading and graph optimization.
        var acquirers = new List<Func<Task<QwenPooledSession>>>
        {
            () => PinAsync(modelDir, "talker_prefill.onnx", providerRequest, cancellationToken),
            () => PinAsync(modelDir, "talker_decode.onnx", providerRequest, cancellationToken),
            () => PinAsync(modelDir, "code_predictor.onnx", providerRequest, cancellationToken),
            () => PinAsync(modelDir, "vocoder.onnx", providerRequest with { Provider = vocoderProvider }, cancellationToken),
        };
        if (modelFiles.IsBaseModel)
        {
            acquirers.Add(() => PinAsync(modelDir, "speaker_encoder.onnx", providerRequest, cancellationToken));
            if (RequiresSpeechTokenizerPin(
                    modelFiles.IsBaseModel,
                    requestRequiresSpeechTokenizer,
                    File.Exists(modelFiles.SpeechTokenizerPath)))
            {
                acquirers.Add(() => PinAsync(modelDir, "tokenizer12hz_encode.onnx", providerRequest with { Provider = speechTokenizerProvider }, cancellationToken));
            }
        }

        QwenPooledSession[] pins = await AcquireAllAsync(acquirers, static pin => pin.Dispose()).ConfigureAwait(false);
        return new Qwen3TtsPooledSessions(
            pins[0],
            pins[1],
            pins[2],
            pins[3],
            pins.Length > 4 ? pins[4] : null,
            pins.Length > 5 ? pins[5] : null);
    }

    /// <summary>
    /// Runs every acquirer concurrently and returns the results in acquirer order. If any acquirer
    /// fails, waits for the rest to finish, releases every result that did succeed, and rethrows,
    /// so a partial set is never left pinned.
    /// </summary>
    internal static async Task<T[]> AcquireAllAsync<T>(IReadOnlyList<Func<Task<T>>> acquirers, Action<T> release)
    {
        ArgumentNullException.ThrowIfNull(acquirers);
        ArgumentNullException.ThrowIfNull(release);

        // Task.Run guarantees the acquirers overlap even if one does synchronous work before its
        // first await.
        Task<T>[] tasks = [.. acquirers.Select(acquirer => Task.Run(acquirer))];
        try
        {
            return await Task.WhenAll(tasks).ConfigureAwait(false);
        }
        catch
        {
            // WhenAll completes only after every task has finished, so successes can be released.
            foreach (Task<T> task in tasks)
            {
                if (task.IsCompletedSuccessfully)
                {
                    release(task.Result);
                }
            }

            throw;
        }
    }

    private static async Task<QwenPooledSession> PinAsync(
        string modelDir,
        string fileName,
        PooledProviderRequest providerRequest,
        CancellationToken cancellationToken)
    {
        string modelPath = Path.Join(modelDir, fileName);
        // SEC-3: file size pre-check before the pool opens the model, mirroring the
        // direct-session guard this replaces (1.7B models are ~5.4 GB).
        var fileInfo = new FileInfo(modelPath);
        if (!fileInfo.Exists)
        {
            throw new FileNotFoundException($"Qwen3-TTS ONNX model not found: {modelPath}", modelPath);
        }

        const long maxOnnxSize = 8_000_000_000;
        if (fileInfo.Length > maxOnnxSize)
        {
            throw new InvalidOperationException(
                $"ONNX file too large ({fileInfo.Length / 1e9:F2} GB). Maximum allowed: {maxOnnxSize / 1e9:F2} GB.");
        }

        OnnxExecutionSessionFactory.PooledSingleSessionPin pin =
            await OnnxExecutionSessionFactory.PinPooledSingleAsync(providerRequest.ToSessionRequest(Qwen3TtsEngine.EngineFamilyName, cancellationToken), modelPath).ConfigureAwait(false);
        return new QwenPooledSession(pin);
    }

    /// <summary>
    /// Disposes every holder. Holders are idempotent, so calling this after ownership
    /// transferred to model wrappers (which dispose their own holder) is harmless; it
    /// exists for construction-failure cleanup before that transfer completes.
    /// </summary>
    public void Dispose()
    {
        Prefill.Dispose();
        Decode.Dispose();
        CodePredictor.Dispose();
        Vocoder.Dispose();
        SpeakerEncoder?.Dispose();
        SpeechTokenizer?.Dispose();
    }
}
