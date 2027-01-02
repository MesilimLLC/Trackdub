using System.Security.Cryptography;
using System.Text.Json;
using Microsoft.Extensions.Logging;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Audio;
using Trackdub.Inference.Onnx.Audio;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Onnx.ForcedAlignment;

/// <summary>
/// Forced-alignment adapter for NVIDIA DIN Deploy's 3-graph FP16
/// <c>Qwen3-ForcedAligner-0.6B</c> ONNX export (<c>encoder.onnx</c> + <c>aligner.onnx</c>,
/// opset 24 with standard <c>ai.onnx::Attention</c>).
/// Explicit opt-in only (<see cref="SupportsAutomaticSelection"/> is <see langword="false"/>).
/// </summary>
public sealed class QwenDinForcedAligner : IForcedAlignerAdapter, IDisposable
{
    public const string DefaultProviderId = "onnx-qwen-din-forced-aligner";
    public const string DefaultModelId = "tonythethompson/qwen3-forced-aligner-0.6b-fp16-din-onnx";
    public const string EngineFamilyName = "qwen3-din-forced-aligner";

    private const int TargetSampleRate = 16_000;
    private const int TokensPerAudioChunk = 13;
    private const float MaskValue = -10_000f;

    private static readonly IReadOnlyDictionary<string, string> SupportedLanguages =
        new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
        {
            ["en"] = "English",
            ["zh"] = "Chinese",
            ["yue"] = "Cantonese",
            ["fr"] = "French",
            ["de"] = "German",
            ["it"] = "Italian",
            ["ja"] = "Japanese",
            ["ko"] = "Korean",
            ["pt"] = "Portuguese",
            ["ru"] = "Russian",
            ["es"] = "Spanish",
        };

    private static readonly string SupportedCodesDisplay =
        string.Join(", ", SupportedLanguages.Keys.OrderBy(static k => k, StringComparer.Ordinal));

    private static readonly string[] RequiredFiles =
    [
        "encoder.onnx",
        "encoder.onnx.data",
        "aligner.onnx",
        "aligner.onnx.data",
        "metadata.json",
        "native.json",
        "processor/tokenizer.json",
    ];

    internal sealed record DinAlignerMetadata(
        long AudioStartTokenId,
        long AudioTokenId,
        long AudioEndTokenId,
        long TimestampTokenId,
        int MelBins,
        int NWindow,
        int NWindowInfer,
        int HiddenSize,
        int NumLabels,
        double SecondsPerClass)
    {
        public int ChunkSizeFrames => NWindow * 2;
        public int MaxChunksPerWindow => NWindowInfer / ChunkSizeFrames;
        public int MaxTokensPerWindow => MaxChunksPerWindow * TokensPerAudioChunk;
    }

    internal readonly record struct EncoderWindowBatch(
        Float16[] MelChunks,
        long[] ValidIndices,
        Float16[] AttentionBias,
        int ValidTokens);

    private readonly string modelRootPath;
    private readonly ILogger? logger;
    private readonly ExecutionProviderKind provider;
    private readonly IReadOnlyDictionary<string, string>? expectedFileHashes;
    private readonly QwenAudioFeatureExtractor featureExtractor = new();
    private readonly SemaphoreSlim loadLock = new(1, 1);

    private DinAlignerMetadata? metadata;
    private IReadOnlyDictionary<string, long>? vocab;
    private IReadOnlyDictionary<(string, string), int>? mergePriority;
    private bool hashesVerified;
    private int disposed;

    public QwenDinForcedAligner(
        string modelRootPath,
        ILogger? logger = null,
        ExecutionProviderKind provider = ExecutionProviderKind.TensorRTRtx,
        IReadOnlyDictionary<string, string>? expectedFileHashes = null)
    {
        ArgumentNullException.ThrowIfNull(modelRootPath);
        this.modelRootPath = string.IsNullOrWhiteSpace(modelRootPath)
            ? string.Empty
            : Path.GetFullPath(modelRootPath);
        this.logger = logger;
        this.provider = provider;
        this.expectedFileHashes = expectedFileHashes;
    }

    public string ProviderId => DefaultProviderId;

    public string ModelId => DefaultModelId;

    public bool SupportsAutomaticSelection => false;

    public bool SupportsPhonemeTimings => false;

    public bool IsAvailable =>
        modelRootPath.Length > 0 &&
        RequiredFiles.All(rel => File.Exists(Path.Join(modelRootPath, rel))) &&
        (expectedFileHashes is null ||
         RequiredFiles.All(rel => expectedFileHashes.TryGetValue(rel, out string? h) && !string.IsNullOrWhiteSpace(h)));

    public async Task<ForcedAlignmentResult> AlignAsync(
        ForcedAlignmentRequest request,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ObjectDisposedException.ThrowIf(disposed != 0, this);

        string? language = request.LanguageCode?.Trim().ToLowerInvariant();
        if (!string.IsNullOrEmpty(language) && !SupportedLanguages.ContainsKey(language))
        {
            return SkippedResult(
                request.SegmentId,
                $"Language '{language}' is not supported by Qwen3-ForcedAligner. Supported: {SupportedCodesDisplay}.");
        }

        if (string.IsNullOrWhiteSpace(request.NormalizedTranscript))
        {
            return SkippedResult(request.SegmentId, "Empty transcript — nothing to align.");
        }

        if (!IsAvailable)
        {
            return SkippedResult(request.SegmentId, "DIN Deploy FP16 Qwen3-ForcedAligner bundle is incomplete or missing.");
        }

        try
        {
            await EnsureMetadataAndTokenizerLoadedAsync(cancellationToken).ConfigureAwait(false);
            DinAlignerMetadata meta = metadata!;

            using IAudioSamples rawAudio = await WaveAudioReader
                .ReadMonoPcm16Async(request.AudioPath, cancellationToken)
                .ConfigureAwait(false);
            using IAudioSamples audio = AudioResampler.CreateResampledStream(rawAudio, TargetSampleRate);
            float[] samples = new float[checked((int)audio.SampleFrameCount)];
            if (samples.Length == 0)
            {
                return SkippedResult(request.SegmentId, "Audio contains no samples.");
            }

            audio.ReadMonoSamples(0, samples);

            (float[] melData, int validMelFrames) = featureExtractor.ExtractValidFrames(samples);
            if (validMelFrames <= 0)
            {
                return SkippedResult(request.SegmentId, "Audio contains no valid mel frames.");
            }

            List<Float16> audioEmbeddings;
            using (OnnxExecutionSessionFactory.SingleSessionLease encoderLease =
                await AcquireEncoderLeaseAsync(meta, cancellationToken).ConfigureAwait(false))
            {
                ObjectDisposedException.ThrowIf(Volatile.Read(ref disposed) != 0, this);
                audioEmbeddings = RunEncoderWindows(encoderLease.Session, melData, validMelFrames, validMelFrames, meta, cancellationToken);
            }

            int audioTokenCount = audioEmbeddings.Count / meta.HiddenSize;

            string[] words = request.NormalizedTranscript
                .Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
            (long[] inputIds, int[] timestampPositions, bool[] audioMask) = QwenTimestampProcessor.PrepareDinTokens(
                request.NormalizedTranscript,
                meta.AudioStartTokenId,
                meta.AudioTokenId,
                meta.AudioEndTokenId,
                audioTokenCount,
                meta.TimestampTokenId,
                vocab!,
                mergePriority!);

            int seqLen = inputIds.Length;
            Float16[] paddedEmbeddings = PackAudioEmbeddings(audioEmbeddings, audioMask, seqLen, meta.HiddenSize);
            long[] positionIds = Enumerable.Range(0, seqLen).Select(static i => (long)i).ToArray();
            Float16[] alignerBias = BuildAlignerAttentionBias(seqLen);
            long[] timestampIndices = timestampPositions.Select(static i => (long)i).ToArray();

            var inputs = new List<NamedOnnxValue>(6)
            {
                NamedOnnxValue.CreateFromTensor("input_ids", new DenseTensor<long>(inputIds, [1, seqLen])),
                NamedOnnxValue.CreateFromTensor("audio_embeddings", new DenseTensor<Float16>(paddedEmbeddings, [1, seqLen, meta.HiddenSize])),
                NamedOnnxValue.CreateFromTensor("audio_mask", new DenseTensor<bool>(audioMask, [1, seqLen, 1])),
                NamedOnnxValue.CreateFromTensor("position_ids", new DenseTensor<long>(positionIds, [1, seqLen])),
                NamedOnnxValue.CreateFromTensor("attention_bias", new DenseTensor<Float16>(alignerBias, [1, 1, seqLen, seqLen])),
                NamedOnnxValue.CreateFromTensor("timestamp_indices", new DenseTensor<long>(timestampIndices, [timestampIndices.Length])),
            };

            cancellationToken.ThrowIfCancellationRequested();
            int slotCount;
            int classCount;
            Float16[] rawLogits;
            using (OnnxExecutionSessionFactory.SingleSessionLease alignerLease =
                await AcquireAlignerLeaseAsync(cancellationToken).ConfigureAwait(false))
            {
                ObjectDisposedException.ThrowIf(Volatile.Read(ref disposed) != 0, this);
                using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> outputs =
                    alignerLease.Session.RunWithRetry(inputs, maxAttempts: 1, cancellationToken: cancellationToken);

                Tensor<Float16> logitsTensor = outputs
                    .Single(static o => string.Equals(o.Name, "timestamp_logits", StringComparison.Ordinal))
                    .AsTensor<Float16>();
                slotCount = logitsTensor.Dimensions[1];
                classCount = logitsTensor.Dimensions[2];
                rawLogits = logitsTensor.ToArray();
            }

            if (!AreAllFinite(rawLogits))
            {
                return FailedResult(request.SegmentId, "DIN Deploy aligner produced non-finite timestamp logits.");
            }

            float[] floatLogits = new float[rawLogits.Length];
            for (int i = 0; i < rawLogits.Length; i++)
            {
                floatLogits[i] = (float)rawLogits[i];
            }

            (WordTiming[] wordTimings, double overallConf) = QwenTimestampProcessor.ExtractWordTimingsFromSlotLogits(
                floatLogits,
                slotCount,
                classCount,
                words,
                meta.SecondsPerClass);

            double wordMean = wordTimings.Length > 0
                ? wordTimings.Average(static w => w.Confidence)
                : 0.0;

            ForcedAlignmentStatus status = overallConf >= request.Options.MinOverallConfidence
                ? ForcedAlignmentStatus.Success
                : request.Options.AllowPartial
                    ? ForcedAlignmentStatus.Partial
                    : ForcedAlignmentStatus.Failed;

            return new ForcedAlignmentResult(
                SegmentId: request.SegmentId,
                Status: status,
                Words: wordTimings,
                Phonemes: [],
                Confidence: new AlignmentConfidence(overallConf, wordMean, PhonemeLevelMean: null),
                SkipReason: null,
                ProviderId: ProviderId,
                ModelId: ModelId,
                ModelVariant: "windows-rtx");
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (ObjectDisposedException)
        {
            throw;
        }
        catch (Exception ex)
        {
            logger?.LogError(ex, "QwenDinForcedAligner inference failed for segment {SegmentId}.", request.SegmentId);
            return FailedResult(request.SegmentId, ex.Message);
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref disposed, 1) != 0)
        {
            return;
        }

        // Session leases are scoped per AlignAsync call, so only metadata/tokenizer loadLock needs cleanup.
        bool acquired = loadLock.Wait(TimeSpan.FromSeconds(5));
        if (acquired)
        {
            loadLock.Release();
            loadLock.Dispose();
        }
    }

    internal static int CountAudioTokens(int validMelFrames, int nWindowInfer, int chunkSizeFrames)
    {
        if (validMelFrames <= 0)
        {
            return 0;
        }

        int total = 0;
        for (int start = 0; start < validMelFrames; start += nWindowInfer)
        {
            int end = Math.Min(validMelFrames, start + nWindowInfer);
            int span = end - start;
            int chunks = (span + chunkSizeFrames - 1) / chunkSizeFrames;
            for (int c = 0; c < chunks; c++)
            {
                int chunkLen = Math.Min(chunkSizeFrames, end - (start + (c * chunkSizeFrames)));
                total += (chunkLen + 7) / 8;
            }
        }

        return total;
    }

    internal static EncoderWindowBatch BuildEncoderWindow(
        DenseTensor<float> melFeatures,
        int validMelFrames,
        int startFrame,
        DinAlignerMetadata meta) =>
        BuildEncoderWindow(melFeatures.Buffer.Span, melFeatures.Dimensions[2], validMelFrames, startFrame, meta);

    internal static EncoderWindowBatch BuildEncoderWindow(
        ReadOnlySpan<float> melData,
        int melStride,
        int validMelFrames,
        int startFrame,
        DinAlignerMetadata meta)
    {
        int end = Math.Min(validMelFrames, startFrame + meta.NWindowInfer);
        int span = end - startFrame;
        int nChunks = (span + meta.ChunkSizeFrames - 1) / meta.ChunkSizeFrames;
        var packed = new Float16[meta.MaxChunksPerWindow * meta.MelBins * meta.ChunkSizeFrames];

        int validTokens = 0;
        for (int ch = 0; ch < nChunks; ch++)
        {
            int cs = startFrame + (ch * meta.ChunkSizeFrames);
            int chunkLen = Math.Min(meta.ChunkSizeFrames, end - cs);
            validTokens += (chunkLen + 7) / 8;
            for (int m = 0; m < meta.MelBins; m++)
            {
                int srcBase = m * melStride;
                int dstBase = ((ch * meta.MelBins) + m) * meta.ChunkSizeFrames;
                for (int t = 0; t < chunkLen && cs + t < melStride; t++)
                {
                    packed[dstBase + t] = (Float16)melData[srcBase + cs + t];
                }
            }
        }

        long[] validIndices = Enumerable.Range(0, meta.MaxTokensPerWindow).Select(static i => (long)i).ToArray();
        var bias = new Float16[meta.MaxTokensPerWindow * meta.MaxTokensPerWindow];
        var masked = (Float16)MaskValue;
        var zero = (Float16)0f;
        for (int r = 0; r < meta.MaxTokensPerWindow; r++)
        {
            int rowBase = r * meta.MaxTokensPerWindow;
            for (int c = 0; c < meta.MaxTokensPerWindow; c++)
            {
                bias[rowBase + c] = c < validTokens ? zero : masked;
            }
        }

        return new EncoderWindowBatch(packed, validIndices, bias, validTokens);
    }

    internal static Float16[] BuildAlignerAttentionBias(int seqLen)
    {
        var bias = new Float16[seqLen * seqLen];
        var masked = (Float16)MaskValue;
        var zero = (Float16)0f;
        for (int r = 0; r < seqLen; r++)
        {
            int rowBase = r * seqLen;
            for (int c = 0; c < seqLen; c++)
            {
                bias[rowBase + c] = c <= r ? zero : masked;
            }
        }

        return bias;
    }

    internal static Float16[] PackAudioEmbeddings(
        IReadOnlyList<Float16> audioEmbeddings,
        IReadOnlyList<bool> audioMask,
        int seqLen,
        int hiddenSize)
    {
        var padded = new Float16[seqLen * hiddenSize];
        int offset = 0;
        for (int s = 0; s < seqLen; s++)
        {
            if (audioMask[s] && offset + hiddenSize <= audioEmbeddings.Count)
            {
                int dstBase = s * hiddenSize;
                for (int h = 0; h < hiddenSize; h++)
                {
                    padded[dstBase + h] = audioEmbeddings[offset + h];
                }

                offset += hiddenSize;
            }
        }

        return padded;
    }

    internal static bool AreAllFinite(ReadOnlySpan<Float16> values)
    {
        for (int i = 0; i < values.Length; i++)
        {
            if (!float.IsFinite((float)values[i]))
            {
                return false;
            }
        }

        return true;
    }

    internal static async Task<(IReadOnlyDictionary<string, long> Vocab, IReadOnlyList<(string First, string Second)> Merges)>
        LoadTokenizerFromTokenizerJsonAsync(string tokenizerJsonPath, CancellationToken cancellationToken)
    {
        string json = await File.ReadAllTextAsync(tokenizerJsonPath, cancellationToken).ConfigureAwait(false);
        using JsonDocument doc = JsonDocument.Parse(json);
        JsonElement model = doc.RootElement.GetProperty("model");

        var vocabMap = new Dictionary<string, long>(StringComparer.Ordinal);
        foreach (JsonProperty prop in model.GetProperty("vocab").EnumerateObject())
        {
            vocabMap[prop.Name] = prop.Value.GetInt64();
        }

        JsonElement mergesEl = model.GetProperty("merges");
        var mergeList = new List<(string First, string Second)>(mergesEl.GetArrayLength());
        foreach (JsonElement item in mergesEl.EnumerateArray())
        {
            if (item.ValueKind == JsonValueKind.Array && item.GetArrayLength() == 2)
            {
                string? first = item[0].GetString();
                string? second = item[1].GetString();
                if (!string.IsNullOrEmpty(first) && !string.IsNullOrEmpty(second))
                {
                    mergeList.Add((first, second));
                }
            }
            else if (item.ValueKind == JsonValueKind.String)
            {
                string? line = item.GetString();
                if (string.IsNullOrWhiteSpace(line))
                {
                    continue;
                }

                int space = line.IndexOf(' ', StringComparison.Ordinal);
                if (space > 0 && space < line.Length - 1)
                {
                    mergeList.Add((line[..space], line[(space + 1)..]));
                }
            }
        }

        return (vocabMap, mergeList);
    }

    internal static DinAlignerMetadata LoadMetadata(string modelRootPath)
    {
        using JsonDocument metaDoc = JsonDocument.Parse(File.ReadAllText(Path.Join(modelRootPath, "metadata.json")));
        using JsonDocument nativeDoc = JsonDocument.Parse(File.ReadAllText(Path.Join(modelRootPath, "native.json")));

        JsonElement meta = metaDoc.RootElement;
        JsonElement audio = meta.GetProperty("audio_config");
        JsonElement text = meta.GetProperty("text_config");
        JsonElement native = nativeDoc.RootElement;

        return new DinAlignerMetadata(
            AudioStartTokenId: native.GetProperty("audio_start")[0].GetInt64(),
            AudioTokenId: meta.GetProperty("audio_token_id").GetInt64(),
            AudioEndTokenId: native.GetProperty("audio_end")[0].GetInt64(),
            TimestampTokenId: meta.GetProperty("timestamp_token_id").GetInt64(),
            MelBins: audio.GetProperty("num_mel_bins").GetInt32(),
            NWindow: audio.GetProperty("n_window").GetInt32(),
            NWindowInfer: audio.GetProperty("n_window_infer").GetInt32(),
            HiddenSize: text.GetProperty("hidden_size").GetInt32(),
            NumLabels: meta.GetProperty("num_labels").GetInt32(),
            SecondsPerClass: meta.GetProperty("timestamp_segment_time").GetDouble() / 1000.0);
    }

    private static List<Float16> RunEncoderWindows(
        InferenceSession encoderSession,
        ReadOnlySpan<float> melData,
        int melStride,
        int validMelFrames,
        DinAlignerMetadata meta,
        CancellationToken cancellationToken)
    {
        var embeddings = new List<Float16>();
        for (int start = 0; start < validMelFrames; start += meta.NWindowInfer)
        {
            cancellationToken.ThrowIfCancellationRequested();
            EncoderWindowBatch batch = BuildEncoderWindow(melData, melStride, validMelFrames, start, meta);
            var inputs = new List<NamedOnnxValue>(3)
            {
                NamedOnnxValue.CreateFromTensor("mel_chunks", new DenseTensor<Float16>(batch.MelChunks, [meta.MaxChunksPerWindow, meta.MelBins, meta.ChunkSizeFrames])),
                NamedOnnxValue.CreateFromTensor("valid_indices", new DenseTensor<long>(batch.ValidIndices, [meta.MaxTokensPerWindow])),
                NamedOnnxValue.CreateFromTensor("attention_bias", new DenseTensor<Float16>(batch.AttentionBias, [1, 1, meta.MaxTokensPerWindow, meta.MaxTokensPerWindow])),
            };

            using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> outputs =
                encoderSession.RunWithRetry(inputs, maxAttempts: 1, cancellationToken: cancellationToken);
            Float16[] chunkEmb = outputs.First().AsTensor<Float16>().ToArray();
            int takeCount = batch.ValidTokens * meta.HiddenSize;
            for (int i = 0; i < takeCount; i++)
            {
                embeddings.Add(chunkEmb[i]);
            }
        }

        return embeddings;
    }

    internal async Task VerifyPinnedFilesAsync(CancellationToken cancellationToken)
    {
        if (expectedFileHashes is null)
        {
            return;
        }

        foreach (string relativePath in RequiredFiles)
        {
            if (!expectedFileHashes.TryGetValue(relativePath, out string? expected) || string.IsNullOrWhiteSpace(expected))
            {
                throw new InvalidDataException($"No pinned SHA-256 for DIN forced-aligner file '{relativePath}'.");
            }

            await using var stream = new FileStream(
                Path.Join(modelRootPath, relativePath),
                FileMode.Open,
                FileAccess.Read,
                FileShare.Read,
                bufferSize: 128 * 1024,
                FileOptions.Asynchronous | FileOptions.SequentialScan);
            string actual = Convert.ToHexString(await SHA256.HashDataAsync(stream, cancellationToken).ConfigureAwait(false));
            if (!actual.Equals(expected, StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidDataException($"SHA-256 mismatch for DIN forced-aligner file '{relativePath}'.");
            }
        }
    }

    private async Task EnsureMetadataAndTokenizerLoadedAsync(CancellationToken cancellationToken)
    {
        if ((expectedFileHashes is null || hashesVerified) && metadata is not null && vocab is not null && mergePriority is not null)
        {
            return;
        }

        await loadLock.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref disposed) != 0, this);
            if (expectedFileHashes is not null && !hashesVerified)
            {
                await VerifyPinnedFilesAsync(cancellationToken).ConfigureAwait(false);
                ObjectDisposedException.ThrowIf(Volatile.Read(ref disposed) != 0, this);
                hashesVerified = true;
            }

            metadata ??= LoadMetadata(modelRootPath);
            if (vocab is null || mergePriority is null)
            {
                (IReadOnlyDictionary<string, long> loadedVocab, IReadOnlyList<(string First, string Second)> loadedMerges) =
                    await LoadTokenizerFromTokenizerJsonAsync(
                        Path.Join(modelRootPath, "processor", "tokenizer.json"),
                        cancellationToken).ConfigureAwait(false);
                ObjectDisposedException.ThrowIf(Volatile.Read(ref disposed) != 0, this);
                vocab = loadedVocab;
                mergePriority = QwenTimestampProcessor.BuildMergePriority(loadedMerges, loadedMerges.Count);
            }
        }
        finally
        {
            loadLock.Release();
        }
    }

    private Task<OnnxExecutionSessionFactory.SingleSessionLease> AcquireEncoderLeaseAsync(
        DinAlignerMetadata meta,
        CancellationToken cancellationToken)
    {
        string profile = $"mel_chunks:{meta.MaxChunksPerWindow}x{meta.MelBins}x{meta.ChunkSizeFrames}," +
                         $"valid_indices:{meta.MaxTokensPerWindow}," +
                         $"attention_bias:1x1x{meta.MaxTokensPerWindow}x{meta.MaxTokensPerWindow}";
        var request = new OnnxExecutionSessionFactory.PooledSessionRequest
        {
            EngineFamily = EngineFamilyName,
            Provider = provider,
            CancellationToken = cancellationToken,
            AllowTrtInitFallback = provider != ExecutionProviderKind.TensorRTRtx,
            AdditionalTrtOptions = provider == ExecutionProviderKind.TensorRTRtx
                ? new Dictionary<string, string>
                {
                    // Dynamic-shape aligner.onnx fails TRT-RTX init with bad allocation
                    // under DefaultEnableCudaGraph = true; match benchmarked mode on both graphs.
                    ["enable_cuda_graph"] = "0",
                    ["nv_profile_min_shapes"] = profile,
                    ["nv_profile_opt_shapes"] = profile,
                    ["nv_profile_max_shapes"] = profile,
                }
                : null,
        };
        return OnnxExecutionSessionFactory.CreatePooledSingleAsync(request, Path.Join(modelRootPath, "encoder.onnx"));
    }

    private Task<OnnxExecutionSessionFactory.SingleSessionLease> AcquireAlignerLeaseAsync(
        CancellationToken cancellationToken)
    {
        var request = new OnnxExecutionSessionFactory.PooledSessionRequest
        {
            EngineFamily = EngineFamilyName,
            Provider = provider,
            CancellationToken = cancellationToken,
            AllowTrtInitFallback = provider != ExecutionProviderKind.TensorRTRtx,
            AdditionalTrtOptions = provider == ExecutionProviderKind.TensorRTRtx
                ? new Dictionary<string, string>
                {
                    ["enable_cuda_graph"] = "0",
                }
                : null,
        };
        return OnnxExecutionSessionFactory.CreatePooledSingleAsync(request, Path.Join(modelRootPath, "aligner.onnx"));
    }

    private static ForcedAlignmentResult SkippedResult(string segmentId, string reason) =>
        new(
            SegmentId: segmentId,
            Status: ForcedAlignmentStatus.Skipped,
            Words: [],
            Phonemes: [],
            Confidence: new AlignmentConfidence(0.0, null, null),
            SkipReason: reason,
            ProviderId: null,
            ModelId: null);

    private static ForcedAlignmentResult FailedResult(string segmentId, string reason) =>
        new(
            SegmentId: segmentId,
            Status: ForcedAlignmentStatus.Failed,
            Words: [],
            Phonemes: [],
            Confidence: new AlignmentConfidence(0.0, null, null),
            SkipReason: reason,
            ProviderId: null,
            ModelId: null);
}
