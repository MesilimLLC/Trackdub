using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Contracts.Benchmarking;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Audio;
using Trackdub.Inference.Onnx.Audio;
using Trackdub.Inference.Onnx.Pool;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Inference.Runtime.Routing;

namespace Trackdub.Inference.Onnx.Whisper;

/// <summary>
/// Explicit opt-in transcription adapter for NVIDIA DIN Deploy's FP16 Whisper ONNX export
/// (<c>mel.onnx</c> + <c>encoder.onnx</c> + <c>decoder.onnx</c>, opset 22/23 with standard
/// <c>ai.onnx::Attention</c>), using <see cref="WhisperDinKvDecoder"/> for device-resident
/// cross-KV sharing and ping-pong self-KV aliasing via <see cref="OrtIoBinding"/>.
/// </summary>
public sealed class WhisperDinTranscriptionEngine : IAudioTranscriptionEngineAdapter, IStageRuntimeExecutionReporter
{
    public const string EngineFamilyName = "whisper-din-onnx";
    public const string DefaultModelId = "whisper-large-v3-turbo-fp16-din-onnx";

    private const int SampleRate = 16_000;
    private const int WindowSamples = 480_000; // 30 s @ 16 kHz
    private const int MaxNewTokensPerWindow = 224;

    private static readonly string[] RequiredFiles =
    [
        "mel.onnx",
        "mel.onnx.data",
        "encoder.onnx",
        "encoder.onnx.data",
        "decoder.onnx",
        "decoder.onnx.data",
        "vocab.json",
    ];

    private readonly IRuntimePlanner runtimePlanner;
    private readonly BenchmarkModelPathResolver modelPathResolver;
    private readonly IRuntimePlanningPreferences? runtimePlanningPreferences;
    private readonly SidecarCache<WhisperTokenizerDecoder> tokenizerCache;

    public WhisperDinTranscriptionEngine(
        IRuntimePlanner runtimePlanner,
        BenchmarkModelPathResolver modelPathResolver,
        IRuntimePlanningPreferences? runtimePlanningPreferences = null)
        : this(runtimePlanner, modelPathResolver, runtimePlanningPreferences, null)
    {
    }

    internal WhisperDinTranscriptionEngine(
        IRuntimePlanner runtimePlanner,
        BenchmarkModelPathResolver modelPathResolver,
        IRuntimePlanningPreferences? runtimePlanningPreferences,
        SidecarCache<WhisperTokenizerDecoder>? tokenizerCache)
    {
        this.runtimePlanner = runtimePlanner ?? throw new ArgumentNullException(nameof(runtimePlanner));
        this.modelPathResolver = modelPathResolver ?? throw new ArgumentNullException(nameof(modelPathResolver));
        this.runtimePlanningPreferences = runtimePlanningPreferences;
        this.tokenizerCache = tokenizerCache ?? WhisperSidecarCaches.Tokenizers;
    }

    public string EngineFamily => EngineFamilyName;

    public StageRuntimeExecutionSummary? LastExecutionSummary { get; private set; }

    internal static bool IsBundleComplete(string modelRootPath) =>
        !string.IsNullOrWhiteSpace(modelRootPath) &&
        RequiredFiles.All(rel => File.Exists(Path.Join(modelRootPath, rel)));

    public async Task<IReadOnlyList<RecognizedTranscriptSegment>> TranscribeAsync(
        string normalizedAudioPath,
        IReadOnlyList<SpeechRegion> regions,
        CancellationToken cancellationToken) =>
        await TranscribeAsync(new AudioTranscriptionRequest(normalizedAudioPath, regions), cancellationToken)
            .ConfigureAwait(false);

    public async Task<IReadOnlyList<RecognizedTranscriptSegment>> TranscribeAsync(
        AudioTranscriptionRequest request,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        InferenceRequestOptions options = request.Options ?? InferenceRequestOptions.Default;
        StageRuntimePlan plan = await runtimePlanner.PlanAsync(
            await StageRuntimePlanningRequestFactory.ApplyPreferredModelTierAsync(new StageRuntimePlanningRequest(
                RuntimeStage.Asr,
                options.NormalizedPreferredModelAlias,
                SourceLanguage: request.SourceLanguage,
                RequirePreferredModelAlias: options.RequirePreferredModelAlias,
                PreferredExecutionProvider: ExecutionProviderRequest.ParsePreferredExecutionProvider(
                    options.PreferredExecutionProvider,
                    options.RequirePreferredExecutionProvider),
                RequirePreferredExecutionProvider: options.RequirePreferredExecutionProvider,
                PreferredModelVariantAlias: options.NormalizedPreferredModelVariantAlias),
            runtimePlanningPreferences,
            cancellationToken).ConfigureAwait(false),
            cancellationToken).ConfigureAwait(false);
        return await TranscribeAsync(request, plan, cancellationToken).ConfigureAwait(false);
    }

    public async Task<IReadOnlyList<RecognizedTranscriptSegment>> TranscribeAsync(
        AudioTranscriptionRequest request,
        StageRuntimePlan plan,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(request.Regions);

        if (!plan.IsRunnable() || plan.Stage != RuntimeStage.Asr || plan.ExecutionProvider is null)
        {
            throw new InvalidOperationException(
                $"WhisperDinTranscriptionEngine requires a runnable ASR runtime plan (got stage={plan.Stage}, status={plan.Status}).");
        }

        string entryPath = ResolveEntryPath(plan);
        string modelRootPath = Path.GetDirectoryName(entryPath)
            ?? throw new InvalidOperationException($"Cannot resolve model root from '{entryPath}'.");
        if (!IsBundleComplete(modelRootPath))
        {
            throw new FileNotFoundException(
                $"DIN Deploy Whisper FP16 bundle in '{modelRootPath}' is missing required files.");
        }

        using IAudioSamples rawAudio = await WaveAudioReader
            .ReadMonoPcm16Async(request.NormalizedAudioPath, cancellationToken)
            .ConfigureAwait(false);
        using IAudioSamples audio = AudioResampler.CreateResampledStream(rawAudio, SampleRate);
        double durationSeconds = audio.SampleFrameCount / (double)SampleRate;

        IReadOnlyList<SpeechRegion> effectiveRegions = request.Regions;
        if (effectiveRegions.Count == 0)
        {
            if (durationSeconds >= 30.0)
            {
                LastExecutionSummary = new StageRuntimeExecutionSummary(
                    ProviderNames.FormatProviderLabel(plan.ExecutionProvider.Value),
                    "none",
                    plan.ModelId,
                    plan.ModelAlias,
                    plan.Variant,
                    $"ASR skipped: VAD detected no speech regions in {durationSeconds:F1}s audio.");
                return [];
            }

            effectiveRegions = [new SpeechRegion(0, 0.0, durationSeconds)];
        }

        ExecutionProviderKind provider = plan.ExecutionProvider.Value;
        string requestedProvider = ProviderNames.FormatProviderLabel(provider);

        var melRequest = new OnnxExecutionSessionFactory.PooledSessionRequest
        {
            EngineFamily = EngineFamilyName,
            ModelId = plan.ModelId,
            Variant = plan.Variant,
            Provider = ExecutionProviderKind.Cpu,
            CancellationToken = cancellationToken,
            AllowTrtInitFallback = false,
        };
        var encoderRequest = new OnnxExecutionSessionFactory.PooledSessionRequest
        {
            EngineFamily = EngineFamilyName,
            ModelId = plan.ModelId,
            Variant = plan.Variant,
            Provider = provider,
            DeviceIndex = plan.DeviceIndex,
            AdapterLuid = plan.AdapterLuid,
            PlannedDeviceKind = plan.PlannedDeviceKind,
            HardwareVendorId = plan.HardwareVendorId,
            HardwareDeviceId = plan.HardwareDeviceId,
            HardwareBindingKey = plan.HardwareBindingKey,
            RequirePreferredExecutionProvider = plan.RequirePreferredExecutionProvider,
            CancellationToken = cancellationToken,
            AllowTrtInitFallback = !plan.RequirePreferredExecutionProvider,
            AdditionalTrtOptions = provider == ExecutionProviderKind.TensorRTRtx
                ? new Dictionary<string, string>
                {
                    ["enable_cuda_graph"] = "0",
                    ["nv_profile_min_shapes"] = "audio_features:1x128x3000",
                    ["nv_profile_opt_shapes"] = "audio_features:1x128x3000",
                    ["nv_profile_max_shapes"] = "audio_features:1x128x3000",
                }
                : null,
        };
        var decoderRequest = encoderRequest with
        {
            AdditionalTrtOptions = provider == ExecutionProviderKind.TensorRTRtx
                ? new Dictionary<string, string>
                {
                    // Prefill uses dynamic s16 (promptLen) while decode steps use s16 = 1.
                    ["enable_cuda_graph"] = "0",
                }
                : null,
        };

        using OnnxExecutionSessionFactory.SingleSessionLease melLease = await OnnxExecutionSessionFactory
            .CreatePooledSingleAsync(melRequest, Path.Join(modelRootPath, "mel.onnx"))
            .ConfigureAwait(false);
        using OnnxExecutionSessionFactory.SingleSessionLease encoderLease = await OnnxExecutionSessionFactory
            .CreatePooledSingleAsync(encoderRequest, Path.Join(modelRootPath, "encoder.onnx"))
            .ConfigureAwait(false);
        using OnnxExecutionSessionFactory.SingleSessionLease decoderLease = await OnnxExecutionSessionFactory
            .CreatePooledSingleAsync(decoderRequest, Path.Join(modelRootPath, "decoder.onnx"))
            .ConfigureAwait(false);

        WhisperTokenizerDecoder tokenizer = await tokenizerCache
            .GetOrAddAsync(modelRootPath, WhisperTokenizerDecoder.LoadAsync)
            .ConfigureAwait(false);

        float[] allSamples = new float[checked((int)audio.SampleFrameCount)];
        audio.ReadMonoSamples(0, allSamples);

        using var kvDecoder = new WhisperDinKvDecoder(encoderLease.Session, decoderLease.Session);
        IReadOnlyList<SpeechRegion> orderedRegions = effectiveRegions
            .Where(static r => r.EndSeconds > r.StartSeconds)
            .OrderBy(static r => r.Index)
            .ToArray();

        string? detectedLanguage = NormalizeLanguageCode(request.SourceLanguage);
        if (detectedLanguage is not null && tokenizer.TryGetLanguageTokenId(detectedLanguage) is null)
        {
            detectedLanguage = null;
        }

        var segments = new List<RecognizedTranscriptSegment>(orderedRegions.Count);
        foreach (SpeechRegion region in orderedRegions)
        {
            cancellationToken.ThrowIfCancellationRequested();
            (string text, string? regionLanguage) = TranscribeRegion(
                melLease.Session,
                kvDecoder,
                tokenizer,
                allSamples,
                region,
                detectedLanguage,
                cancellationToken);
            detectedLanguage ??= regionLanguage;
            segments.Add(new RecognizedTranscriptSegment(
                region.Index,
                region.StartSeconds,
                region.EndSeconds,
                text,
                regionLanguage ?? detectedLanguage));
        }

        string selectedProvider = decoderLease.SelectedProvider;
        LastExecutionSummary = new StageRuntimeExecutionSummary(
            requestedProvider,
            selectedProvider,
            plan.ModelId,
            plan.ModelAlias,
            plan.Variant,
            $"kv_cache_device={kvDecoder.UsesDeviceKvCache},zero_copy_cross_kv={kvDecoder.UsesZeroCopyCrossKv}");
        return segments;
    }

    internal static Float16[] RunMel(InferenceSession melSession, float[] windowSamples)
    {
        if (windowSamples.Length != WindowSamples)
        {
            throw new ArgumentException(
                $"Expected exactly {WindowSamples} samples for mel inference, got {windowSamples.Length}.",
                nameof(windowSamples));
        }

        var input = new DenseTensor<float>(windowSamples, [1, WindowSamples]);
        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> outputs = melSession.Run(
            [NamedOnnxValue.CreateFromTensor("samples", input)]);
        return outputs.First().AsTensor<Float16>().ToArray();
    }

    internal static float[] BuildAudioWindow(ReadOnlySpan<float> samples, int startSample, int endSample)
    {
        var window = new float[WindowSamples];
        int clampedStart = Math.Clamp(startSample, 0, samples.Length);
        int clampedEnd = Math.Clamp(endSample, clampedStart, samples.Length);
        int copyLength = Math.Min(clampedEnd - clampedStart, WindowSamples);
        if (copyLength > 0)
        {
            samples.Slice(clampedStart, copyLength).CopyTo(window);
        }

        return window;
    }

    private static (string Text, string? Language) TranscribeRegion(
        InferenceSession melSession,
        WhisperDinKvDecoder kvDecoder,
        WhisperTokenizerDecoder tokenizer,
        ReadOnlySpan<float> allSamples,
        SpeechRegion region,
        string? knownLanguage,
        CancellationToken cancellationToken)
    {
        int regionStart = Math.Max(0, (int)Math.Floor(region.StartSeconds * SampleRate));
        int regionEnd = Math.Min(allSamples.Length, (int)Math.Ceiling(region.EndSeconds * SampleRate));
        if (regionEnd <= regionStart)
        {
            return (string.Empty, knownLanguage);
        }

        var parts = new List<string>();
        string? resolvedLanguage = knownLanguage;
        for (int pos = regionStart; pos < regionEnd; pos += WindowSamples)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int windowEnd = Math.Min(regionEnd, pos + WindowSamples);
            float[] window = BuildAudioWindow(allSamples, pos, windowEnd);
            Float16[] mel = RunMel(melSession, window);
            kvDecoder.RunEncoder(mel, cancellationToken);

            int? languageTokenId = resolvedLanguage is not null
                ? tokenizer.TryGetLanguageTokenId(resolvedLanguage)
                : null;
            if (languageTokenId is null)
            {
                languageTokenId = kvDecoder.DetectLanguageToken(
                    tokenizer.DecoderStartToken,
                    tokenizer.LanguageTokenIds,
                    cancellationToken,
                    out bool langNonFinite);
                if (langNonFinite)
                {
                    throw new InvalidOperationException("DIN Deploy Whisper produced non-finite logits during language detection.");
                }

                resolvedLanguage = tokenizer.TryGetLanguageCode(languageTokenId) ?? resolvedLanguage;
            }

            IReadOnlyList<int> prompt = tokenizer.BuildTranscriptionPrompt(languageTokenId);
            (int[] tokens, bool hasNonFinite) = kvDecoder.DecodeGreedy(
                prompt,
                tokenizer.EndOfTranscriptToken,
                tokenizer.TimestampBeginToken,
                MaxNewTokensPerWindow,
                tokenizer.GetSuppressedTokens,
                cancellationToken);
            if (hasNonFinite)
            {
                throw new InvalidOperationException("DIN Deploy Whisper produced non-finite decoder logits.");
            }

            string decoded = tokenizer.DecodeText(tokens).Trim();
            if (decoded.Length > 0)
            {
                parts.Add(decoded);
            }
        }

        return (string.Join(' ', parts), resolvedLanguage);
    }

    private string ResolveEntryPath(StageRuntimePlan plan) =>
        PlannedRuntimeModelResolver.ResolveModelPath(plan, modelPathResolver);

    private static string? NormalizeLanguageCode(string? language)
    {
        if (string.IsNullOrWhiteSpace(language))
        {
            return null;
        }

        string normalized = language.Trim().ToLowerInvariant();
        int dash = normalized.IndexOf('-', StringComparison.Ordinal);
        return dash > 0 ? normalized[..dash] : normalized;
    }
}
