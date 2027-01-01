using System.Text;
using System.Text.Json;
using System.Text.RegularExpressions;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Audio;
using Trackdub.Inference.Onnx.Audio;
using Trackdub.Inference.Onnx.Pool;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.NemotronAsr;

/// <summary>
/// Executes NVIDIA DIN Deploy's streaming FP16 Nemotron 3.5 ASR export
/// (<c>preprocessor.onnx</c> + <c>encoder_step.onnx</c> + <c>predict_step.onnx</c>,
/// opset 23 with standard <c>ai.onnx::Attention</c>) used by the <c>windows-rtx</c>
/// (<c>trt-rtx</c>-only) manifest variant.
/// Uses <c>encoder_step.onnx</c> via <c>Run()</c> (2× faster than alternating
/// <see cref="OrtIoBinding"/>s on TRT-RTX CUDA graphs: 7.16 ms vs 14.5–17.3 ms/chunk)
/// paired with ping-pong <see cref="OrtIoBinding"/> state caching on
/// <c>predict_step.onnx</c> (2,100–2,300 step/s, 1.25–1.46× faster than <c>Run()</c>).
/// </summary>
internal static partial class NemotronAsrDinRunner
{
    public const string EncoderStepFileName = "encoder_step.onnx";
    private const int PromptVectorLength = 128;

    private static readonly string[] RequiredFiles =
    [
        "preprocessor.onnx",
        "encoder_step.onnx",
        "predict_step.onnx",
        "metadata.json",
        "decoder_init_hidden.f32",
        "decoder_init_cell.f32",
        "vocab.txt",
    ];

    internal sealed record DinMetadata(
        long BlankTokenId,
        int MaxSymbolsPerStep,
        int DecoderHiddenSize,
        int JointDim,
        int NumDecoderLayers,
        int SampleRate,
        int NumMelBins,
        int SubsamplingFactor,
        int MaxMelFrames,
        int ChunkFeatureFramesFirst,
        int ChunkFeatureFramesNext,
        int ShiftFeatureFramesFirst,
        int ShiftFeatureFramesNext,
        int PreEncodeCacheFramesFirst,
        int PreEncodeCacheFramesNext,
        int ValidOutLen,
        int RightContext,
        int[] AttentionCacheShape,
        int[] ConvolutionCacheShape,
        long DefaultPromptId,
        bool StripLangTags,
        IReadOnlyDictionary<string, long> PromptDictionary);

    internal sealed record DinTimingStats(
        double PreMs,
        double EncMs,
        double DecMs,
        int Chunks,
        int DecoderSteps,
        bool UsesDeviceDecoderState);

    public static bool IsDinExportEntry(string entryPath) =>
        !string.IsNullOrWhiteSpace(entryPath) &&
        string.Equals(Path.GetFileName(entryPath), EncoderStepFileName, StringComparison.OrdinalIgnoreCase);

    public static bool IsBundleComplete(string modelRoot) =>
        !string.IsNullOrWhiteSpace(modelRoot) &&
        RequiredFiles.All(rel => File.Exists(Path.Join(modelRoot, rel)));

    public static DinMetadata LoadMetadata(string metadataPath)
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(metadataPath));
        JsonElement root = doc.RootElement;
        var promptDict = new Dictionary<string, long>(StringComparer.OrdinalIgnoreCase);
        if (root.TryGetProperty("prompt_dictionary", out JsonElement pd) && pd.ValueKind == JsonValueKind.Object)
        {
            foreach (JsonProperty prop in pd.EnumerateObject().Where(static p => p.Value.TryGetInt64(out _)))
            {
                promptDict[prop.Name] = prop.Value.GetInt64();
            }
        }

        return new DinMetadata(
            BlankTokenId: root.GetProperty("blank_token_id").GetInt64(),
            MaxSymbolsPerStep: root.GetProperty("max_symbols_per_step").GetInt32(),
            DecoderHiddenSize: root.GetProperty("decoder_hidden_size").GetInt32(),
            JointDim: root.GetProperty("joint_dim").GetInt32(),
            NumDecoderLayers: root.GetProperty("num_decoder_layers").GetInt32(),
            SampleRate: root.TryGetProperty("sampling_rate", out JsonElement sr) ? sr.GetInt32() : 16_000,
            NumMelBins: root.TryGetProperty("num_mel_bins", out JsonElement nm) ? nm.GetInt32() : 128,
            SubsamplingFactor: root.GetProperty("subsampling_factor").GetInt32(),
            MaxMelFrames: root.GetProperty("max_mel_frames").GetInt32(),
            ChunkFeatureFramesFirst: root.GetProperty("chunk_feature_frames_first").GetInt32(),
            ChunkFeatureFramesNext: root.GetProperty("chunk_feature_frames_next").GetInt32(),
            ShiftFeatureFramesFirst: root.GetProperty("shift_feature_frames_first").GetInt32(),
            ShiftFeatureFramesNext: root.GetProperty("shift_feature_frames_next").GetInt32(),
            PreEncodeCacheFramesFirst: root.GetProperty("pre_encode_cache_frames_first").GetInt32(),
            PreEncodeCacheFramesNext: root.GetProperty("pre_encode_cache_frames_next").GetInt32(),
            ValidOutLen: root.GetProperty("valid_out_len").GetInt32(),
            RightContext: root.GetProperty("right_context").GetInt32(),
            AttentionCacheShape: root.GetProperty("attention_cache_shape").EnumerateArray().Select(static x => x.GetInt32()).ToArray(),
            ConvolutionCacheShape: root.GetProperty("convolution_cache_shape").EnumerateArray().Select(static x => x.GetInt32()).ToArray(),
            DefaultPromptId: root.TryGetProperty("prompt_id", out JsonElement pid) ? pid.GetInt64() : 0L,
            StripLangTags: !root.TryGetProperty("strip_lang_tags", out JsonElement slt) || slt.GetBoolean(),
            PromptDictionary: promptDict);
    }

    public static long ResolvePromptId(DinMetadata meta, string? sourceLanguage)
    {
        if (!string.IsNullOrWhiteSpace(sourceLanguage))
        {
            string trimmed = sourceLanguage.Trim();
            if (meta.PromptDictionary.TryGetValue(trimmed, out long exact))
            {
                return exact;
            }

            int dash = trimmed.IndexOf('-', StringComparison.Ordinal);
            if (dash > 0 && meta.PromptDictionary.TryGetValue(trimmed[..dash], out long baseId))
            {
                return baseId;
            }
        }

        return meta.PromptDictionary.TryGetValue("auto", out long autoId)
            ? autoId
            : meta.DefaultPromptId;
    }

    public static (string Text, string? DetectedLanguage) DecodeVocabTokens(
        IReadOnlyDictionary<long, string> vocab,
        IEnumerable<long> tokenIds,
        bool stripLangTags)
    {
        var sb = new StringBuilder();
        foreach (long id in tokenIds)
        {
            if (vocab.TryGetValue(id, out string? token))
            {
                sb.Append(token);
            }
        }

        string raw = sb.ToString().Replace('\u2581', ' ').Trim();
        string? detectedLanguage = null;
        Match tagMatch = LanguageTagRegex().Match(raw);
        if (tagMatch.Success)
        {
            string tag = tagMatch.Groups[1].Value;
            int dash = tag.IndexOf('-', StringComparison.Ordinal);
            detectedLanguage = (dash > 0 ? tag[..dash] : tag).ToLowerInvariant();
        }

        if (stripLangTags)
        {
            raw = LanguageTagRegex().Replace(raw, " ");
            raw = MultiSpaceRegex().Replace(raw, " ").Trim();
        }

        return (raw, detectedLanguage);
    }

    public static IReadOnlyDictionary<long, string> LoadVocab(string vocabPath)
    {
        string[] lines = File.ReadAllLines(vocabPath);
        var map = new Dictionary<long, string>(lines.Length);
        for (int i = 0; i < lines.Length; i++)
        {
            string line = lines[i];
            int lastSpace = line.LastIndexOf(' ');
            if (lastSpace > 0 && long.TryParse(line[(lastSpace + 1)..], out long id))
            {
                map[id] = line[..lastSpace];
            }
            else
            {
                map[i] = line;
            }
        }

        return map;
    }

    public static float[] ReadFloat32(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        var values = new float[bytes.Length / 4];
        Buffer.BlockCopy(bytes, 0, values, 0, values.Length * 4);
        return values;
    }

    public static async Task<(IReadOnlyList<RecognizedTranscriptSegment> Segments, StageRuntimeExecutionSummary Summary)>
        TranscribeAsync(
            AudioTranscriptionRequest request,
            StageRuntimePlan plan,
            string encoderStepPath,
            CancellationToken cancellationToken)
    {
        string modelRoot = Path.GetDirectoryName(encoderStepPath)
            ?? throw new InvalidOperationException("DIN Deploy Nemotron ASR model root path could not be resolved.");
        if (!IsBundleComplete(modelRoot))
        {
            throw new FileNotFoundException(
                $"DIN Deploy Nemotron ASR bundle in '{modelRoot}' is missing required files.");
        }

        DinMetadata meta = LoadMetadata(Path.Join(modelRoot, "metadata.json"));
        IReadOnlyDictionary<long, string> vocab = LoadVocab(Path.Join(modelRoot, "vocab.txt"));
        float[] initHidden = ReadFloat32(Path.Join(modelRoot, "decoder_init_hidden.f32"));
        float[] initCell = ReadFloat32(Path.Join(modelRoot, "decoder_init_cell.f32"));

        using IAudioSamples rawAudio = await WaveAudioReader
            .ReadMonoPcm16Async(request.NormalizedAudioPath, cancellationToken)
            .ConfigureAwait(false);
        using IAudioSamples targetAudio = AudioResampler.CreateResampledStream(rawAudio, meta.SampleRate);
        double durationSeconds = targetAudio.SampleFrameCount / (double)meta.SampleRate;

        IReadOnlyList<SpeechRegion> effectiveRegions = request.Regions;
        if (effectiveRegions.Count == 0)
        {
            if (durationSeconds >= 30.0)
            {
                return (
                    [],
                    new StageRuntimeExecutionSummary(
                        "auto",
                        "not-run",
                        plan.ModelId,
                        plan.ModelAlias,
                        plan.Variant,
                        $"ASR skipped: VAD detected no speech regions in {durationSeconds:F1}s audio."));
            }

            effectiveRegions = [new SpeechRegion(0, 0.0, durationSeconds)];
        }

        ExecutionProviderKind provider = plan.ExecutionProvider!.Value;
        string encShape = BuildEncoderProfile(meta);
        string predShape = BuildPredictorProfile(meta);

        OnnxExecutionSessionFactory.PooledSessionRequest BuildRequest(string? profile) =>
            new()
            {
                EngineFamily = NemotronAsrOnnxAudioTranscriptionEngine.EngineFamilyName,
                ModelId = plan.ModelId,
                Variant = plan.Variant,
                Provider = profile is null ? ExecutionProviderKind.Cpu : provider,
                DeviceIndex = profile is null ? null : plan.DeviceIndex,
                AdapterLuid = profile is null ? null : plan.AdapterLuid,
                PlannedDeviceKind = profile is null ? null : plan.PlannedDeviceKind,
                HardwareVendorId = profile is null ? null : plan.HardwareVendorId,
                HardwareDeviceId = profile is null ? null : plan.HardwareDeviceId,
                HardwareBindingKey = profile is null ? null : plan.HardwareBindingKey,
                RequirePreferredExecutionProvider = profile is not null && plan.RequirePreferredExecutionProvider,
                HasExplicitProviderPreference = profile is not null && plan.HasExplicitProviderPreference,
                AllowTrtInitFallback = profile is not null && !plan.RequirePreferredExecutionProvider && provider != ExecutionProviderKind.TensorRTRtx,
                CancellationToken = cancellationToken,
                AdditionalTrtOptions = profile is not null && provider == ExecutionProviderKind.TensorRTRtx
                    ? new Dictionary<string, string>
                    {
                        ["enable_cuda_graph"] = "1",
                        ["nv_profile_min_shapes"] = profile,
                        ["nv_profile_opt_shapes"] = profile,
                        ["nv_profile_max_shapes"] = profile,
                    }
                    : null,
            };

        using OnnxExecutionSessionFactory.SingleSessionLease preLease = await OnnxExecutionSessionFactory
            .CreatePooledSingleAsync(BuildRequest(null), Path.Join(modelRoot, "preprocessor.onnx"))
            .ConfigureAwait(false);
        using OnnxExecutionSessionFactory.SingleSessionLease encLease = await OnnxExecutionSessionFactory
            .CreatePooledSingleAsync(BuildRequest(encShape), Path.Join(modelRoot, "encoder_step.onnx"))
            .ConfigureAwait(false);
        using OnnxExecutionSessionFactory.SingleSessionLease predLease = await OnnxExecutionSessionFactory
            .CreatePooledSingleAsync(BuildRequest(predShape), Path.Join(modelRoot, "predict_step.onnx"))
            .ConfigureAwait(false);

        using var state = new DinBoundRunner(encLease.Session, predLease.Session, meta, initHidden, initCell);

        long promptId = ResolvePromptId(meta, request.SourceLanguage);
        string? forcedLanguage = meta.PromptDictionary.TryGetValue("auto", out long autoId) && promptId == autoId
            ? null
            : NormalizeBaseLanguage(request.SourceLanguage);

        IReadOnlyList<SpeechRegion> orderedRegions = effectiveRegions
            .Where(static r => r.EndSeconds > r.StartSeconds)
            .OrderBy(static r => r.Index)
            .ToArray();

        var segments = new List<RecognizedTranscriptSegment>(orderedRegions.Count);
        foreach (SpeechRegion region in orderedRegions)
        {
            cancellationToken.ThrowIfCancellationRequested();
            long startSample = Math.Max(0, (long)Math.Floor(region.StartSeconds * meta.SampleRate));
            long endSample = Math.Min(targetAudio.SampleFrameCount, (long)Math.Ceiling(region.EndSeconds * meta.SampleRate));
            if (endSample <= startSample)
            {
                continue;
            }

            float[] pcm = new float[checked((int)(endSample - startSample))];
            targetAudio.ReadMonoSamples(startSample, pcm);
            (List<long> tokens, _) = state.DecodeRegion(preLease.Session, promptId, pcm, cancellationToken);
            (string text, string? detected) = DecodeVocabTokens(vocab, tokens, meta.StripLangTags);
            if (string.IsNullOrWhiteSpace(text))
            {
                continue;
            }

            segments.Add(new RecognizedTranscriptSegment(
                region.Index,
                region.StartSeconds,
                region.EndSeconds,
                text,
                forcedLanguage ?? detected,
                Words: []));
        }

        var summary = new StageRuntimeExecutionSummary(
            encLease.RequestedProvider,
            encLease.SelectedProvider,
            plan.ModelId,
            plan.ModelAlias,
            plan.Variant,
            $"din-deploy-fp16-c{meta.ValidOutLen} pre={preLease.SelectedProvider} enc={encLease.SelectedProvider} pred={predLease.SelectedProvider} dec_dev={state.UsesDeviceDecoderState}");
        return (segments, summary);
    }

    internal static string BuildEncoderProfile(DinMetadata meta) =>
        $"input_features:1x{meta.MaxMelFrames}x{meta.NumMelBins}," +
        "feature_lengths:1," +
        $"prompt:1x{PromptVectorLength}," +
        $"att_cache:{string.Join('x', meta.AttentionCacheShape)}," +
        $"conv_cache:{string.Join('x', meta.ConvolutionCacheShape)}," +
        "right_context:1," +
        "cache_last_channel_len:1";

    internal static string BuildPredictorProfile(DinMetadata meta) =>
        "input_id:1x1," +
        $"hidden:{meta.NumDecoderLayers}x1x{meta.DecoderHiddenSize}," +
        $"cell:{meta.NumDecoderLayers}x1x{meta.DecoderHiddenSize}," +
        $"encoder_frame:1x1x{meta.JointDim}";

    /// <summary>
    /// Hybrid runner pairing <c>encoder_step.onnx</c> (<c>Run()</c>, avoiding stream-sync
    /// overhead across alternating bindings on TRT-RTX CUDA graphs) with ping-pong
    /// <see cref="OrtIoBinding"/> state caching on <c>predict_step.onnx</c>.
    /// </summary>
    internal sealed class DinBoundRunner : IDisposable
    {
        private readonly InferenceSession encSession;
        private readonly InferenceSession predSession;
        private readonly DinMetadata meta;
        private readonly float[] initHidden;
        private readonly float[] initCell;

        private readonly bool predUsesDevice;
        private readonly OrtIoBinding[] predBindings;
        private readonly RunOptions predRunOptions = new();

        private readonly OrtValue predInputIdHost;
        private readonly OrtValue predInputIdBound;
        private readonly long[]? predInputIdManaged;
        private readonly OrtValue predFrameHost;
        private readonly OrtValue predFrameBound;
        private readonly float[]? predFrameManaged;
        private readonly OrtValue[] predHidden;
        private readonly OrtValue[] predCell;
        private readonly OrtValue initHiddenHost;
        private readonly OrtValue initCellHost;
        private readonly long[] predTokenBacking = new long[1];
        private readonly OrtValue predTokenHost;
        private bool disposed;

        public bool UsesDeviceDecoderState => predUsesDevice;

        public DinBoundRunner(
            InferenceSession encSession,
            InferenceSession predSession,
            DinMetadata meta,
            float[] initHidden,
            float[] initCell)
        {
            this.encSession = encSession;
            this.predSession = predSession;
            this.meta = meta;
            this.initHidden = initHidden;
            this.initCell = initCell;

            OrtAllocator? predAlloc = TryGetDeviceAllocator(GetInputMemoryInfo(predSession, "hidden"));
            predUsesDevice = predAlloc is not null;
            OrtAllocator? predPinned = predUsesDevice ? PinnedHostAllocatorResolver.TryResolve(predSession) : null;
            OrtAllocator predStateAlloc = predAlloc ?? OrtAllocator.DefaultInstance;

            long[] stateShape = [meta.NumDecoderLayers, 1, meta.DecoderHiddenSize];
            OrtValue? allocatedInputIdHost = null;
            OrtValue? allocatedInputIdBound = null;
            OrtValue? allocatedFrameHost = null;
            OrtValue? allocatedFrameBound = null;
            OrtValue[]? allocatedHidden = null;
            OrtValue[]? allocatedCell = null;
            OrtValue? allocatedInitHiddenHost = null;
            OrtValue? allocatedInitCellHost = null;
            OrtValue? allocatedTokenHost = null;
            OrtIoBinding[]? allocatedBindings = null;
            try
            {
                (allocatedInputIdHost, allocatedInputIdBound, predInputIdManaged) =
                    CreateStaged<long>([1, 1], TensorElementType.Int64, predAlloc, predPinned);
                (allocatedFrameHost, allocatedFrameBound, predFrameManaged) =
                    CreateStaged<float>([1, 1, meta.JointDim], TensorElementType.Float, predAlloc, predPinned);
                allocatedHidden =
                [
                    OrtValue.CreateAllocatedTensorValue(predStateAlloc, TensorElementType.Float, stateShape),
                    OrtValue.CreateAllocatedTensorValue(predStateAlloc, TensorElementType.Float, stateShape),
                ];
                allocatedCell =
                [
                    OrtValue.CreateAllocatedTensorValue(predStateAlloc, TensorElementType.Float, stateShape),
                    OrtValue.CreateAllocatedTensorValue(predStateAlloc, TensorElementType.Float, stateShape),
                ];
                allocatedInitHiddenHost = OrtValue.CreateTensorValueFromMemory((float[])initHidden.Clone(), stateShape);
                allocatedInitCellHost = OrtValue.CreateTensorValueFromMemory((float[])initCell.Clone(), stateShape);
                allocatedTokenHost = OrtValue.CreateTensorValueFromMemory(predTokenBacking, [1, 1]);

                allocatedBindings = new OrtIoBinding[2];
                allocatedBindings[0] = predSession.CreateIoBinding();
                allocatedBindings[1] = predSession.CreateIoBinding();
                for (int slot = 0; slot < 2; slot++)
                {
                    int outSlot = 1 - slot;
                    OrtIoBinding b = allocatedBindings[slot];
                    b.BindInput("input_id", allocatedInputIdBound);
                    b.BindInput("hidden", allocatedHidden[slot]);
                    b.BindInput("cell", allocatedCell[slot]);
                    b.BindInput("encoder_frame", allocatedFrameBound);
                    b.BindOutput("token_id", allocatedTokenHost);
                    b.BindOutput("next_hidden", allocatedHidden[outSlot]);
                    b.BindOutput("next_cell", allocatedCell[outSlot]);
                }

                predInputIdHost = allocatedInputIdHost;
                predInputIdBound = allocatedInputIdBound;
                predFrameHost = allocatedFrameHost;
                predFrameBound = allocatedFrameBound;
                predHidden = allocatedHidden;
                predCell = allocatedCell;
                initHiddenHost = allocatedInitHiddenHost;
                initCellHost = allocatedInitCellHost;
                predTokenHost = allocatedTokenHost;
                predBindings = allocatedBindings;
            }
            catch
            {
                if (allocatedBindings is not null)
                {
                    foreach (OrtIoBinding b in allocatedBindings)
                    {
                        b?.Dispose();
                    }
                }

                allocatedTokenHost?.Dispose();
                allocatedInitCellHost?.Dispose();
                allocatedInitHiddenHost?.Dispose();
                if (allocatedCell is not null)
                {
                    DisposeArray(allocatedCell);
                }

                if (allocatedHidden is not null)
                {
                    DisposeArray(allocatedHidden);
                }

                if (allocatedFrameHost is not null && allocatedFrameBound is not null)
                {
                    DisposeStaged(allocatedFrameHost, allocatedFrameBound);
                }

                if (allocatedInputIdHost is not null && allocatedInputIdBound is not null)
                {
                    DisposeStaged(allocatedInputIdHost, allocatedInputIdBound);
                }

                predRunOptions.Dispose();
                throw;
            }
        }

        public (List<long> Tokens, DinTimingStats Stats) DecodeRegion(
            InferenceSession preSession,
            long promptId,
            float[] pcm,
            CancellationToken cancellationToken)
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            var sw = System.Diagnostics.Stopwatch.StartNew();

            using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> preOut = preSession.Run(
            [
                NamedOnnxValue.CreateFromTensor("input_signal", new DenseTensor<float>(pcm, [1, pcm.Length])),
                NamedOnnxValue.CreateFromTensor("lengths", new DenseTensor<int>(new int[] { pcm.Length }, [1])),
            ]);
            float[] feats = preOut.Single(static o => string.Equals(o.Name, "input_features", StringComparison.Ordinal)).AsTensor<float>().ToArray();
            long totalFeatFrames = preOut.Single(static o => string.Equals(o.Name, "feature_lengths", StringComparison.Ordinal)).AsTensor<int>().GetValue(0);
            double preMs = sw.Elapsed.TotalMilliseconds;

            int attLen = meta.AttentionCacheShape.Aggregate(1, static (a, b) => a * b);
            int convLen = meta.ConvolutionCacheShape.Aggregate(1, static (a, b) => a * b);
            var attCache = new float[attLen];
            var convCache = new float[convLen];
            var prompt = new float[PromptVectorLength];
            if ((ulong)promptId < PromptVectorLength)
            {
                prompt[(int)promptId] = 1.0f;
            }

            int[] rightCtxArr = [meta.RightContext];
            int[] cacheLastChannelLen = [0];
            var chunk = new float[meta.MaxMelFrames * meta.NumMelBins];

            // Reset decoder LSTM state into slot 0.
            if (predUsesDevice)
            {
                OrtEnv.Instance().CopyTensors(
                    [initHiddenHost, initCellHost],
                    [predHidden[0], predCell[0]],
                    default);
                GetSpan(predInputIdHost, predInputIdManaged)[0] = meta.BlankTokenId;
                OrtEnv.Instance().CopyTensors([predInputIdHost], [predInputIdBound], default);
            }
            else
            {
                initHidden.AsSpan().CopyTo(predHidden[0].GetTensorMutableDataAsSpan<float>());
                initCell.AsSpan().CopyTo(predCell[0].GetTensorMutableDataAsSpan<float>());
                GetSpan(predInputIdHost, predInputIdManaged)[0] = meta.BlankTokenId;
            }

            Span<float> frameSpan = GetSpan(predFrameHost, predFrameManaged);
            var tokens = new List<long>();
            int predSlot = 0;
            int chunks = 0;
            int decoderSteps = 0;
            double encMs = 0.0;
            double decMs = 0.0;

            for (long start = meta.PreEncodeCacheFramesFirst; start < totalFeatFrames;)
            {
                cancellationToken.ThrowIfCancellationRequested();
                bool isFirst = chunks == 0;
                long chunkFeatFrames = isFirst ? meta.ChunkFeatureFramesFirst : meta.ChunkFeatureFramesNext;
                long shiftFeatFrames = isFirst ? meta.ShiftFeatureFramesFirst : meta.ShiftFeatureFramesNext;
                long preCacheFrames = isFirst ? meta.PreEncodeCacheFramesFirst : meta.PreEncodeCacheFramesNext;

                Array.Clear(chunk);
                long actualFrames = Math.Min(chunkFeatFrames, totalFeatFrames - start);
                long prefixFrames = Math.Min(preCacheFrames, start);
                long prefixStart = start - prefixFrames;
                long prefixDst = preCacheFrames - prefixFrames;
                if (prefixFrames > 0)
                {
                    Array.Copy(feats, prefixStart * meta.NumMelBins, chunk, prefixDst * meta.NumMelBins, prefixFrames * meta.NumMelBins);
                }

                if (actualFrames > 0)
                {
                    Array.Copy(feats, start * meta.NumMelBins, chunk, preCacheFrames * meta.NumMelBins, actualFrames * meta.NumMelBins);
                }

                int curChunkLen = (int)(preCacheFrames + actualFrames);
                sw.Restart();
                using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> encOut = encSession.Run(
                [
                    NamedOnnxValue.CreateFromTensor("input_features", new DenseTensor<float>(chunk, [1, meta.MaxMelFrames, meta.NumMelBins])),
                    NamedOnnxValue.CreateFromTensor("feature_lengths", new DenseTensor<int>(new int[] { curChunkLen }, [1])),
                    NamedOnnxValue.CreateFromTensor("prompt", new DenseTensor<float>(prompt, [1, PromptVectorLength])),
                    NamedOnnxValue.CreateFromTensor("att_cache", new DenseTensor<float>(attCache, meta.AttentionCacheShape)),
                    NamedOnnxValue.CreateFromTensor("conv_cache", new DenseTensor<float>(convCache, meta.ConvolutionCacheShape)),
                    NamedOnnxValue.CreateFromTensor("right_context", new DenseTensor<int>(rightCtxArr, [1])),
                    NamedOnnxValue.CreateFromTensor("cache_last_channel_len", new DenseTensor<int>(cacheLastChannelLen, [1])),
                ]);

                float[] encStates = encOut.Single(static o => string.Equals(o.Name, "encoder_states", StringComparison.Ordinal)).AsTensor<float>().ToArray();
                attCache = encOut.Single(static o => string.Equals(o.Name, "next_att_cache", StringComparison.Ordinal)).AsTensor<float>().ToArray();
                convCache = encOut.Single(static o => string.Equals(o.Name, "next_conv_cache", StringComparison.Ordinal)).AsTensor<float>().ToArray();
                cacheLastChannelLen[0] = encOut.Single(static o => string.Equals(o.Name, "next_cache_last_channel_len", StringComparison.Ordinal)).AsTensor<int>().GetValue(0);
                encMs += sw.Elapsed.TotalMilliseconds;

                long effFrames = curChunkLen - meta.PreEncodeCacheFramesNext;
                int encodedFrames = effFrames <= 0
                    ? 0
                    : (int)Math.Min((effFrames + meta.SubsamplingFactor - 1) / meta.SubsamplingFactor, meta.ValidOutLen);

                sw.Restart();
                for (int t = 0; t < encodedFrames; t++)
                {
                    encStates.AsSpan(t * meta.JointDim, meta.JointDim).CopyTo(frameSpan);
                    if (predUsesDevice)
                    {
                        OrtEnv.Instance().CopyTensors([predFrameHost], [predFrameBound], default);
                    }

                    for (int syms = 0; syms < meta.MaxSymbolsPerStep; syms++)
                    {
                        OrtIoBinding predBinding = predBindings[predSlot];
                        predSession.RunWithBinding(predRunOptions, predBinding);
                        predBinding.SynchronizeBoundOutputs();
                        decoderSteps++;
                        long tok = predTokenBacking[0];
                        if (tok == meta.BlankTokenId)
                        {
                            // Keep previous non-blank LSTM state slot for the next frame.
                            break;
                        }

                        tokens.Add(tok);
                        predSlot = 1 - predSlot;
                        GetSpan(predInputIdHost, predInputIdManaged)[0] = tok;
                        if (predUsesDevice)
                        {
                            OrtEnv.Instance().CopyTensors([predInputIdHost], [predInputIdBound], default);
                        }
                    }
                }

                decMs += sw.Elapsed.TotalMilliseconds;
                start += shiftFeatFrames;
                chunks++;
            }

            return (tokens, new DinTimingStats(preMs, encMs, decMs, chunks, decoderSteps, predUsesDevice));
        }

        public void Dispose()
        {
            if (disposed)
            {
                return;
            }

            disposed = true;
            foreach (OrtIoBinding b in predBindings)
            {
                b.ClearBoundInputs();
                b.ClearBoundOutputs();
                b.Dispose();
            }

            DisposeArray(predHidden);
            DisposeArray(predCell);
            DisposeStaged(predInputIdHost, predInputIdBound);
            DisposeStaged(predFrameHost, predFrameBound);
            initHiddenHost.Dispose();
            initCellHost.Dispose();
            predTokenHost.Dispose();
            predRunOptions.Dispose();
        }
    }

    private static (OrtValue Host, OrtValue Bound, T[]? Managed) CreateStaged<T>(
        long[] shape,
        TensorElementType elementType,
        OrtAllocator? deviceAllocator,
        OrtAllocator? pinnedHostAllocator)
        where T : unmanaged
    {
        int count = checked((int)shape.Aggregate(1L, static (a, d) => a * d));
        if (deviceAllocator is null)
        {
            var managed = new T[count];
            OrtValue host = OrtValue.CreateTensorValueFromMemory(managed, shape);
            return (host, host, managed);
        }

        OrtValue hostValue;
        T[]? managedBacking = null;
        if (pinnedHostAllocator is not null && !pinnedHostAllocator.IsInvalid)
        {
            hostValue = OrtValue.CreateAllocatedTensorValue(pinnedHostAllocator, elementType, shape);
            hostValue.GetTensorMutableDataAsSpan<T>().Clear();
        }
        else
        {
            managedBacking = new T[count];
            hostValue = OrtValue.CreateTensorValueFromMemory(managedBacking, shape);
        }

        try
        {
            OrtValue deviceValue = OrtValue.CreateAllocatedTensorValue(deviceAllocator, elementType, shape);
            return (hostValue, deviceValue, managedBacking);
        }
        catch
        {
            hostValue.Dispose();
            throw;
        }
    }

    private static Span<T> GetSpan<T>(OrtValue host, T[]? managed) where T : unmanaged =>
        managed is not null ? managed.AsSpan() : host.GetTensorMutableDataAsSpan<T>();

    private static OrtMemoryInfo GetInputMemoryInfo(InferenceSession session, string name)
    {
        IReadOnlyList<OrtMemoryInfo> infos = session.GetMemoryInfosForInputs();
        for (int i = 0; i < session.InputNames.Count && i < infos.Count; i++)
        {
            if (string.Equals(session.InputNames[i], name, StringComparison.Ordinal))
            {
                return infos[i];
            }
        }

        return OrtMemoryInfo.DefaultInstance;
    }

    private static OrtAllocator? TryGetDeviceAllocator(OrtMemoryInfo info)
    {
        if (info.Equals(OrtMemoryInfo.DefaultInstance) ||
            string.Equals(info.Name, "Cpu", StringComparison.OrdinalIgnoreCase))
        {
            return null;
        }

        OrtAllocator? allocator = OrtEnv.Instance().GetSharedAllocator(info);
        return allocator is not null && !allocator.IsInvalid ? allocator : null;
    }

    private static void DisposeStaged(OrtValue host, OrtValue bound)
    {
        if (!ReferenceEquals(host, bound))
        {
            bound.Dispose();
        }

        host.Dispose();
    }

    private static void DisposeArray(OrtValue[] values)
    {
        foreach (OrtValue value in values)
        {
            value.Dispose();
        }
    }

    private static string? NormalizeBaseLanguage(string? language)
    {
        if (string.IsNullOrWhiteSpace(language))
        {
            return null;
        }

        string trimmed = language.Trim().ToLowerInvariant();
        int dash = trimmed.IndexOf('-', StringComparison.Ordinal);
        return dash > 0 ? trimmed[..dash] : trimmed;
    }

    [GeneratedRegex(@"<([a-z]{2,3}(?:-[A-Z]{2})?)>", RegexOptions.CultureInvariant)]
    private static partial Regex LanguageTagRegex();

    [GeneratedRegex(@"\s{2,}", RegexOptions.CultureInvariant)]
    private static partial Regex MultiSpaceRegex();
}
