using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Audio;
using Trackdub.Inference.Onnx.Audio;
using Trackdub.Inference.Onnx.Pool;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.ParakeetTdt;

/// <summary>
/// Executes NVIDIA DIN Deploy's FP16 Parakeet-TDT 0.6B v3 export
/// (<c>windows-rtx/encoder.onnx</c> + <c>windows-rtx/predict_step.onnx</c>, opset 23 with
/// standard <c>ai.onnx::Attention</c>) used by the <c>windows-rtx</c> (<c>trt-rtx</c>-only)
/// manifest variant.
/// Reuses Trackdub's pinned root <c>nemo128.onnx</c> preprocessor on CPU (fixes DIN Deploy's
/// <c>preprocessor.onnx</c> boundary-frame mismatch that truncated the final sentence of
/// <c>grp-cosmonaut</c>) and pairs <c>encoder.onnx</c> (<c>Run()</c>) with ping-pong
/// <see cref="OrtIoBinding"/> state caching on <c>predict_step.onnx</c>.
/// </summary>
internal static class ParakeetTdtDinRunner
{
    public const string EncoderFileName = "encoder.onnx";
    public const string PreprocessorFileName = "nemo128.onnx";
    private const int MaxEncoderProfileFrames = 4096;
    private const int OptEncoderProfileFrames = 1024;
    private const int MinEncoderProfileFrames = 16;

    private static readonly string[] RequiredFiles =
    [
        "encoder.onnx",
        "predict_step.onnx",
        "metadata.json",
        "tokenizer.json",
    ];

    internal sealed record DinMetadata(
        long BlankTokenId,
        int MaxSymbolsPerStep,
        int DecoderHiddenSize,
        int JointDim,
        int NumDecoderLayers,
        int SampleRate,
        int HopLength,
        int SubsamplingFactor,
        long[] Durations);

    public static bool IsDinExportEntry(string entryPath)
    {
        if (string.IsNullOrWhiteSpace(entryPath))
        {
            return false;
        }

        string normalized = entryPath.Replace('\\', '/');
        return normalized.EndsWith("/" + EncoderFileName, StringComparison.OrdinalIgnoreCase) ||
               string.Equals(normalized, EncoderFileName, StringComparison.OrdinalIgnoreCase);
    }

    public static bool IsBundleComplete(string windowsRtxRoot)
    {
        if (string.IsNullOrWhiteSpace(windowsRtxRoot))
        {
            return false;
        }

        if (!RequiredFiles.All(rel => File.Exists(Path.Join(windowsRtxRoot, rel))))
        {
            return false;
        }

        return ResolvePreprocessorPath(windowsRtxRoot) is not null;
    }

    public static string? ResolvePreprocessorPath(string windowsRtxRoot)
    {
        if (string.IsNullOrWhiteSpace(windowsRtxRoot))
        {
            return null;
        }

        string direct = Path.Join(windowsRtxRoot, PreprocessorFileName);
        if (File.Exists(direct))
        {
            return direct;
        }

        DirectoryInfo? parent = Directory.GetParent(Path.TrimEndingDirectorySeparator(windowsRtxRoot));
        if (parent is not null)
        {
            string shared = Path.Join(parent.FullName, PreprocessorFileName);
            if (File.Exists(shared))
            {
                return shared;
            }
        }

        return null;
    }

    public static DinMetadata LoadMetadata(string metadataPath)
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(metadataPath));
        JsonElement root = doc.RootElement;
        int decHidden = root.GetProperty("decoder_hidden_size").GetInt32();
        return new DinMetadata(
            BlankTokenId: root.GetProperty("blank_token_id").GetInt64(),
            MaxSymbolsPerStep: root.GetProperty("max_symbols_per_step").GetInt32(),
            DecoderHiddenSize: decHidden,
            JointDim: root.TryGetProperty("joint_dim", out JsonElement jd) ? jd.GetInt32() : decHidden,
            NumDecoderLayers: root.GetProperty("num_decoder_layers").GetInt32(),
            SampleRate: root.TryGetProperty("sampling_rate", out JsonElement sr) ? sr.GetInt32() : 16_000,
            HopLength: root.TryGetProperty("hop_length", out JsonElement hl) ? hl.GetInt32() : 160,
            SubsamplingFactor: root.TryGetProperty("subsampling_factor", out JsonElement sf) ? sf.GetInt32() : 8,
            Durations: root.GetProperty("durations").EnumerateArray().Select(static x => x.GetInt64()).ToArray());
    }

    public static string[] LoadTokenizerPieces(string tokenizerJsonPath)
    {
        using JsonDocument doc = JsonDocument.Parse(File.ReadAllText(tokenizerJsonPath));
        JsonElement vocab = doc.RootElement.GetProperty("model").GetProperty("vocab");
        if (vocab.ValueKind == JsonValueKind.Array)
        {
            var list = new List<string>(vocab.GetArrayLength());
            foreach (JsonElement item in vocab.EnumerateArray())
            {
                string piece = item.ValueKind == JsonValueKind.Array && item.GetArrayLength() > 0
                    ? item[0].GetString() ?? string.Empty
                    : item.GetString() ?? string.Empty;
                list.Add(piece);
            }

            return list.ToArray();
        }

        var map = new Dictionary<int, string>();
        int maxId = -1;
        foreach (JsonProperty prop in vocab.EnumerateObject())
        {
            if (prop.Value.TryGetInt32(out int id) && id >= 0)
            {
                map[id] = prop.Name;
                if (id > maxId)
                {
                    maxId = id;
                }
            }
        }

        var pieces = new string[maxId + 1];
        for (int i = 0; i < pieces.Length; i++)
        {
            pieces[i] = map.GetValueOrDefault(i, string.Empty);
        }

        return pieces;
    }

    public static bool IsControlPiece(string piece) =>
        piece.Length > 2 && piece[0] == '<' && piece[^1] == '>';

    public static (float[] Transposed, bool[] Mask) TransposeMelAndBuildMask(
        Tensor<float> mel,
        long melLength,
        out int frames,
        out int bins)
    {
        bins = mel.Dimensions[1];
        frames = mel.Dimensions[2];
        var transposed = new float[frames * bins];
        for (int f = 0; f < frames; f++)
        {
            int rowOffset = f * bins;
            for (int m = 0; m < bins; m++)
            {
                transposed[rowOffset + m] = mel[0, m, f];
            }
        }

        var mask = new bool[frames];
        long clamped = Math.Clamp(melLength, 0, frames);
        for (int f = 0; f < clamped; f++)
        {
            mask[f] = true;
        }

        return (transposed, mask);
    }

    public static async Task<(IReadOnlyList<RecognizedTranscriptSegment> Segments, StageRuntimeExecutionSummary Summary)>
        TranscribeAsync(
            AudioTranscriptionRequest request,
            StageRuntimePlan plan,
            string encoderPath,
            double contextPaddingSeconds,
            double maxWindowSeconds,
            CancellationToken cancellationToken)
    {
        string modelRoot = Path.GetDirectoryName(encoderPath)
            ?? throw new InvalidOperationException("DIN Deploy Parakeet-TDT model root path could not be resolved.");
        if (!IsBundleComplete(modelRoot))
        {
            throw new FileNotFoundException(
                $"DIN Deploy Parakeet-TDT bundle in '{modelRoot}' is missing required files (or shared '{PreprocessorFileName}').");
        }

        string preprocessorPath = ResolvePreprocessorPath(modelRoot)!;
        DinMetadata meta = LoadMetadata(Path.Join(modelRoot, "metadata.json"));
        string[] pieces = LoadTokenizerPieces(Path.Join(modelRoot, "tokenizer.json"));

        using IAudioSamples rawAudio = await WaveAudioReader
            .ReadMonoPcm16Async(request.NormalizedAudioPath, cancellationToken)
            .ConfigureAwait(false);
        using IAudioSamples targetAudio = AudioResampler.CreateResampledStream(rawAudio, meta.SampleRate);
        double durationSeconds = targetAudio.SampleFrameCount / (double)meta.SampleRate;

        IReadOnlyList<SpeechRegion> regions = request.Regions.Count > 0
            ? request.Regions
            : durationSeconds < 30.0 ? [new SpeechRegion(0, 0.0, durationSeconds)] : [];

        ExecutionProviderKind provider = plan.ExecutionProvider!.Value;
        using OnnxExecutionSessionFactory.SingleSessionLease preLease = await OnnxExecutionSessionFactory
            .CreatePooledSingleAsync(
                new OnnxExecutionSessionFactory.PooledSessionRequest
                {
                    EngineFamily = "parakeet-tdt-preprocessor",
                    Provider = ExecutionProviderKind.Cpu,
                    CancellationToken = cancellationToken,
                    ModelId = plan.ModelId,
                    Variant = plan.Variant,
                },
                preprocessorPath)
            .ConfigureAwait(false);

        using OnnxExecutionSessionFactory.SingleSessionLease encLease = await OnnxExecutionSessionFactory
            .CreatePooledSingleAsync(
                BuildDeviceSessionRequest(plan, provider, isEncoder: true, meta, cancellationToken),
                encoderPath)
            .ConfigureAwait(false);

        using OnnxExecutionSessionFactory.SingleSessionLease predLease = await OnnxExecutionSessionFactory
            .CreatePooledSingleAsync(
                BuildDeviceSessionRequest(plan, provider, isEncoder: false, meta, cancellationToken),
                Path.Join(modelRoot, "predict_step.onnx"))
            .ConfigureAwait(false);

        using var decoder = new DinBoundDecoder(predLease.Session, meta);

        SpeechRegion[] ordered = regions
            .Where(static r => r.EndSeconds > r.StartSeconds)
            .OrderBy(static r => r.StartSeconds)
            .ToArray();
        var regionWords = new List<List<RecognizedTranscriptWord>>(ordered.Length);
        for (int regionIndex = 0; regionIndex < ordered.Length; regionIndex++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            SpeechRegion region = ordered[regionIndex];
            (double claimStart, double claimEnd) = ParakeetTdtOnnxAudioTranscriptionEngine.ResolveClaimInterval(ordered, regionIndex);
            var words = new List<RecognizedTranscriptWord>();
            bool isFirstWindow = true;
            for (double windowStart = region.StartSeconds; windowStart < region.EndSeconds; windowStart += maxWindowSeconds)
            {
                double windowEnd = Math.Min(region.EndSeconds, windowStart + maxWindowSeconds);
                words.AddRange(TranscribeWindow(
                    preLease.Session,
                    encLease.Session,
                    decoder,
                    pieces,
                    meta,
                    targetAudio,
                    windowStart,
                    windowEnd,
                    isFirstWindow ? claimStart : windowStart,
                    windowEnd >= region.EndSeconds ? claimEnd : windowEnd,
                    durationSeconds,
                    contextPaddingSeconds,
                    words.Count,
                    cancellationToken));
                isFirstWindow = false;
            }

            regionWords.Add(words);
        }

        ParakeetTdtOnnxAudioTranscriptionEngine.DropBoundaryDuplicates(regionWords);
        var segments = new List<RecognizedTranscriptSegment>(ordered.Length);
        for (int regionIndex = 0; regionIndex < ordered.Length; regionIndex++)
        {
            List<RecognizedTranscriptWord> words = regionWords[regionIndex]
                .Select(static (word, wordIndex) => word with { WordIndex = wordIndex })
                .ToList();
            string text = string.Join(' ', words.Select(static w => w.Text)).Trim();
            if (text.Length > 0)
            {
                SpeechRegion region = ordered[regionIndex];
                segments.Add(new RecognizedTranscriptSegment(
                    region.Index, region.StartSeconds, region.EndSeconds, text, DetectedLanguage: null, Words: words));
            }
        }

        var summary = new StageRuntimeExecutionSummary(
            encLease.RequestedProvider,
            encLease.SelectedProvider,
            plan.ModelId,
            plan.ModelAlias,
            plan.Variant,
            $"parakeet-din-fp16 pre={preLease.SelectedProvider} enc={encLease.SelectedProvider} pred={predLease.SelectedProvider} dec_dev={decoder.UsesDeviceState}");
        return (segments, summary);
    }

    private static List<RecognizedTranscriptWord> TranscribeWindow(
        InferenceSession preprocessor,
        InferenceSession encoder,
        DinBoundDecoder decoder,
        string[] pieces,
        DinMetadata meta,
        IAudioSamples audio,
        double keepStart,
        double keepEnd,
        double claimStart,
        double claimEnd,
        double audioDuration,
        double contextPaddingSeconds,
        int firstWordIndex,
        CancellationToken cancellationToken)
    {
        double windowStart = Math.Max(0.0, keepStart - contextPaddingSeconds);
        double windowEnd = Math.Min(audioDuration, keepEnd + contextPaddingSeconds);
        long startSample = (long)Math.Floor(windowStart * meta.SampleRate);
        long endSample = Math.Min(audio.SampleFrameCount, (long)Math.Ceiling(windowEnd * meta.SampleRate));
        if (endSample - startSample < 400)
        {
            return [];
        }

        var samples = new float[checked((int)(endSample - startSample))];
        audio.ReadMonoSamples(startSample, samples);

        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> features = preprocessor.RunWithRetry(
        [
            NamedOnnxValue.CreateFromTensor("waveforms", new DenseTensor<float>(samples, [1, samples.Length])),
            NamedOnnxValue.CreateFromTensor("waveforms_lens", new DenseTensor<long>(new long[] { samples.Length }, [1])),
        ], cancellationToken: cancellationToken);
        Tensor<float> mel = features.Single(static v => v.Name == "features").AsTensor<float>();
        long melLength = features.Single(static v => v.Name == "features_lens").AsTensor<long>().First();

        (float[] transposed, bool[] mask) = TransposeMelAndBuildMask(mel, melLength, out int frames, out int bins);
        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> encoded = encoder.RunWithRetry(
        [
            NamedOnnxValue.CreateFromTensor("input_features", new DenseTensor<float>(transposed, [1, frames, bins])),
            NamedOnnxValue.CreateFromTensor("attention_mask", new DenseTensor<bool>(mask, [1, frames])),
        ], cancellationToken: cancellationToken);
        Tensor<float> encStatesTensor = encoded.Single(static v => v.Name == "encoder_states").AsTensor<float>();
        Tensor<bool> encMaskTensor = encoded.Single(static v => v.Name == "encoder_mask").AsTensor<bool>();
        int encFrames = encStatesTensor.Dimensions[1];
        int validFrames = ComputeValidFrames(encMaskTensor, encFrames);

        float[] encStates = encStatesTensor.ToArray();
        List<ParakeetTdtGreedyDecoder.EmittedToken> emitted = decoder.Decode(encStates, validFrames, cancellationToken);
        return ParakeetTdtOnnxAudioTranscriptionEngine.GroupWords(
            emitted,
            id => (uint)id < (uint)pieces.Length ? pieces[id] : string.Empty,
            id => (uint)id >= (uint)pieces.Length || IsControlPiece(pieces[id]),
            windowStart,
            claimStart,
            claimEnd,
            firstWordIndex);
    }

    // One past the last valid encoder frame, or 0 when the mask is entirely false
    // (silent/padding window): Decode must then process nothing, not garbage frames.
    internal static int ComputeValidFrames(Tensor<bool> encMaskTensor, int encFrames)
    {
        for (int i = encFrames - 1; i >= 0; i--)
        {
            if (encMaskTensor.GetValue(i))
            {
                return i + 1;
            }
        }

        return 0;
    }

    // Runs one second of silence through preprocessor -> encoder -> DIN decode so a
    // provider smoke test proves the same three sessions TranscribeAsync leases.
    internal static void RunSmokeDecode(
        InferenceSession preprocessor,
        InferenceSession encoder,
        InferenceSession predictor,
        DinMetadata meta,
        CancellationToken cancellationToken)
    {
        var samples = new float[meta.SampleRate];
        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> features = preprocessor.RunWithRetry(
        [
            NamedOnnxValue.CreateFromTensor("waveforms", new DenseTensor<float>(samples, [1, samples.Length])),
            NamedOnnxValue.CreateFromTensor("waveforms_lens", new DenseTensor<long>(new long[] { samples.Length }, [1])),
        ], cancellationToken: cancellationToken);
        Tensor<float> mel = features.Single(static v => v.Name == "features").AsTensor<float>();
        long melLength = features.Single(static v => v.Name == "features_lens").AsTensor<long>().First();

        (float[] transposed, bool[] mask) = TransposeMelAndBuildMask(mel, melLength, out int frames, out int bins);
        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> encoded = encoder.RunWithRetry(
        [
            NamedOnnxValue.CreateFromTensor("input_features", new DenseTensor<float>(transposed, [1, frames, bins])),
            NamedOnnxValue.CreateFromTensor("attention_mask", new DenseTensor<bool>(mask, [1, frames])),
        ], cancellationToken: cancellationToken);
        Tensor<float> encStatesTensor = encoded.Single(static v => v.Name == "encoder_states").AsTensor<float>();
        Tensor<bool> encMaskTensor = encoded.Single(static v => v.Name == "encoder_mask").AsTensor<bool>();
        int validFrames = ComputeValidFrames(encMaskTensor, encStatesTensor.Dimensions[1]);

        using var decoder = new DinBoundDecoder(predictor, meta);
        _ = decoder.Decode(encStatesTensor.ToArray(), validFrames, cancellationToken);
    }

    private static OnnxExecutionSessionFactory.PooledSessionRequest BuildDeviceSessionRequest(
        StageRuntimePlan plan,
        ExecutionProviderKind provider,
        bool isEncoder,
        DinMetadata meta,
        CancellationToken cancellationToken)
    {
        Dictionary<string, string>? trtOptions = provider == ExecutionProviderKind.TensorRTRtx
            ? BuildTrtOptions(isEncoder, meta)
            : null;

        return new OnnxExecutionSessionFactory.PooledSessionRequest
        {
            EngineFamily = ParakeetTdtOnnxAudioTranscriptionEngine.EngineFamilyName,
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
            HasExplicitProviderPreference = plan.HasExplicitProviderPreference,
            AllowTrtInitFallback = !plan.RequirePreferredExecutionProvider && provider != ExecutionProviderKind.TensorRTRtx,
            CancellationToken = cancellationToken,
            AdditionalTrtOptions = trtOptions,
        };
    }

    internal static Dictionary<string, string> BuildTrtOptions(bool isEncoder, DinMetadata meta)
    {
        if (isEncoder)
        {
            return new Dictionary<string, string>(StringComparer.Ordinal)
            {
                // Dynamic-shape encoder.onnx handles arbitrary windows safely with CUDA graphs off.
                ["enable_cuda_graph"] = "0",
                ["nv_profile_min_shapes"] = $"input_features:1x{MinEncoderProfileFrames}x128,attention_mask:1x{MinEncoderProfileFrames}",
                ["nv_profile_opt_shapes"] = $"input_features:1x{OptEncoderProfileFrames}x128,attention_mask:1x{OptEncoderProfileFrames}",
                ["nv_profile_max_shapes"] = $"input_features:1x{MaxEncoderProfileFrames}x128,attention_mask:1x{MaxEncoderProfileFrames}",
            };
        }

        string predShape = BuildPredictorProfile(meta);
        return new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["enable_cuda_graph"] = "1",
            ["nv_profile_min_shapes"] = predShape,
            ["nv_profile_opt_shapes"] = predShape,
            ["nv_profile_max_shapes"] = predShape,
        };
    }

    internal static string BuildPredictorProfile(DinMetadata meta) =>
        "input_id:1x1," +
        $"hidden:{meta.NumDecoderLayers}x1x{meta.DecoderHiddenSize}," +
        $"cell:{meta.NumDecoderLayers}x1x{meta.DecoderHiddenSize}," +
        $"encoder_frame:1x1x{meta.JointDim}";

    internal sealed class DinBoundDecoder : IDisposable
    {
        private readonly InferenceSession predSession;
        private readonly DinMetadata meta;
        private readonly bool usesDevice;
        private readonly RunOptions runOptions = new();
        private readonly OrtIoBinding[] bindings;
        private readonly OrtValue idHost;
        private readonly OrtValue idBound;
        private readonly long[]? idManaged;
        private readonly OrtValue frameHost;
        private readonly OrtValue frameBound;
        private readonly float[]? frameManaged;
        private readonly OrtValue[] hidden;
        private readonly OrtValue[] cell;
        private readonly OrtValue zeroStateHost;
        private readonly long[] controlBacking = new long[2];
        private readonly OrtValue controlHost;
        private bool disposed;

        public bool UsesDeviceState => usesDevice;

        public DinBoundDecoder(InferenceSession predSession, DinMetadata meta)
        {
            this.predSession = predSession;
            this.meta = meta;

            OrtAllocator? devAlloc = TryGetDeviceAllocator(GetInputMemoryInfo(predSession, "hidden"));
            usesDevice = devAlloc is not null;
            OrtAllocator? pinned = usesDevice ? PinnedHostAllocatorResolver.TryResolve(predSession) : null;
            OrtAllocator stateAlloc = devAlloc ?? OrtAllocator.DefaultInstance;

            long[] stateShape = [meta.NumDecoderLayers, 1, meta.DecoderHiddenSize];
            var zeroState = new float[meta.NumDecoderLayers * meta.DecoderHiddenSize];

            OrtValue? allocIdHost = null;
            OrtValue? allocIdBound = null;
            OrtValue? allocFrameHost = null;
            OrtValue? allocFrameBound = null;
            OrtValue[]? allocHidden = null;
            OrtValue[]? allocCell = null;
            OrtValue? allocZeroState = null;
            OrtValue? allocControl = null;
            OrtIoBinding[]? allocBindings = null;
            try
            {
                (allocIdHost, allocIdBound, idManaged) = CreateStaged<long>([1, 1], TensorElementType.Int64, devAlloc, pinned);
                (allocFrameHost, allocFrameBound, frameManaged) = CreateStaged<float>([1, 1, meta.JointDim], TensorElementType.Float, devAlloc, pinned);
                allocHidden =
                [
                    OrtValue.CreateAllocatedTensorValue(stateAlloc, TensorElementType.Float, stateShape),
                    OrtValue.CreateAllocatedTensorValue(stateAlloc, TensorElementType.Float, stateShape),
                ];
                allocCell =
                [
                    OrtValue.CreateAllocatedTensorValue(stateAlloc, TensorElementType.Float, stateShape),
                    OrtValue.CreateAllocatedTensorValue(stateAlloc, TensorElementType.Float, stateShape),
                ];
                allocZeroState = OrtValue.CreateTensorValueFromMemory(zeroState, stateShape);
                allocControl = OrtValue.CreateTensorValueFromMemory(controlBacking, [1, 1, 2]);

                allocBindings = new OrtIoBinding[2];
                allocBindings[0] = predSession.CreateIoBinding();
                allocBindings[1] = predSession.CreateIoBinding();
                for (int slot = 0; slot < 2; slot++)
                {
                    int outSlot = 1 - slot;
                    OrtIoBinding b = allocBindings[slot];
                    b.BindInput("input_id", allocIdBound);
                    b.BindInput("hidden", allocHidden[slot]);
                    b.BindInput("cell", allocCell[slot]);
                    b.BindInput("encoder_frame", allocFrameBound);
                    b.BindOutput("control", allocControl);
                    b.BindOutput("next_hidden", allocHidden[outSlot]);
                    b.BindOutput("next_cell", allocCell[outSlot]);
                }

                idHost = allocIdHost;
                idBound = allocIdBound;
                frameHost = allocFrameHost;
                frameBound = allocFrameBound;
                hidden = allocHidden;
                cell = allocCell;
                zeroStateHost = allocZeroState;
                controlHost = allocControl;
                bindings = allocBindings;
            }
            catch
            {
                if (allocBindings is not null)
                {
                    foreach (OrtIoBinding b in allocBindings)
                    {
                        b?.Dispose();
                    }
                }

                allocControl?.Dispose();
                allocZeroState?.Dispose();
                if (allocCell is not null)
                {
                    DisposeArray(allocCell);
                }

                if (allocHidden is not null)
                {
                    DisposeArray(allocHidden);
                }

                if (allocFrameHost is not null && allocFrameBound is not null)
                {
                    DisposeStaged(allocFrameHost, allocFrameBound);
                }

                if (allocIdHost is not null && allocIdBound is not null)
                {
                    DisposeStaged(allocIdHost, allocIdBound);
                }

                runOptions.Dispose();
                throw;
            }
        }

        public List<ParakeetTdtGreedyDecoder.EmittedToken> Decode(
            float[] encStates,
            int validFrames,
            CancellationToken cancellationToken)
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            int cur = 0;
            if (usesDevice)
            {
                GetSpan(idHost, idManaged)[0] = meta.BlankTokenId;
                OrtEnv.Instance().CopyTensors([idHost], [idBound], null!);
                OrtEnv.Instance().CopyTensors([zeroStateHost, zeroStateHost], [hidden[0], cell[0]], null!);
            }
            else
            {
                idManaged![0] = meta.BlankTokenId;
                hidden[0].GetTensorMutableDataAsSpan<float>().Clear();
                cell[0].GetTensorMutableDataAsSpan<float>().Clear();
            }

            var emitted = new List<ParakeetTdtGreedyDecoder.EmittedToken>(validFrames / 2);
            int frameIdx = 0;
            while (frameIdx < validFrames)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int syms = 0;
                long skip = 0;
                while (syms < meta.MaxSymbolsPerStep)
                {
                    encStates.AsSpan(frameIdx * meta.JointDim, meta.JointDim).CopyTo(GetSpan(frameHost, frameManaged));
                    if (usesDevice)
                    {
                        OrtEnv.Instance().CopyTensors([frameHost], [frameBound], null!);
                    }

                    predSession.RunWithBinding(runOptions, bindings[cur]);
                    bindings[cur].SynchronizeBoundOutputs();
                    long tok = controlBacking[0];
                    long durIdx = controlBacking[1];
                    skip = (ulong)durIdx < (ulong)meta.Durations.Length ? meta.Durations[durIdx] : 1;
                    if (tok != meta.BlankTokenId)
                    {
                        emitted.Add(new ParakeetTdtGreedyDecoder.EmittedToken((int)tok, frameIdx, (int)skip));
                        cur = 1 - cur;
                        GetSpan(idHost, idManaged)[0] = tok;
                        if (usesDevice)
                        {
                            OrtEnv.Instance().CopyTensors([idHost], [idBound], null!);
                        }
                    }

                    syms++;
                    frameIdx += (int)skip;
                    if (skip != 0)
                    {
                        break;
                    }
                }

                // A positive duration already advanced frameIdx above (mirrors
                // ParakeetTdtGreedyDecoder.AdvanceFrame, where duration > 0 wins over the
                // symbol-limit force-advance) — only a zero-skip step that exhausted the
                // symbol budget at this frame needs the extra advance.
                if (skip == 0)
                {
                    frameIdx++;
                }
            }

            return emitted;
        }

        public void Dispose()
        {
            if (disposed)
            {
                return;
            }

            disposed = true;
            foreach (OrtIoBinding b in bindings)
            {
                b.Dispose();
            }

            controlHost.Dispose();
            zeroStateHost.Dispose();
            DisposeArray(cell);
            DisposeArray(hidden);
            DisposeStaged(frameHost, frameBound);
            DisposeStaged(idHost, idBound);
            runOptions.Dispose();
        }
    }

    private static (OrtValue Host, OrtValue Bound, T[]? Managed) CreateStaged<T>(
        long[] shape,
        TensorElementType elementType,
        OrtAllocator? deviceAllocator,
        OrtAllocator? pinnedHostAllocator) where T : unmanaged
    {
        int count = (int)shape.Aggregate(1L, static (a, b) => a * b);
        if (deviceAllocator is null)
        {
            var backing = new T[count];
            var value = OrtValue.CreateTensorValueFromMemory(backing, shape);
            return (value, value, backing);
        }

        T[]? managedBacking = null;
        OrtValue hostValue;
        if (pinnedHostAllocator is not null)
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
}
