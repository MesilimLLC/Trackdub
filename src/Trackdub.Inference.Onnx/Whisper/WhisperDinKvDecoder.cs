using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Onnx.Whisper;

/// <summary>
/// Runs NVIDIA DIN Deploy's FP16 Whisper <c>encoder.onnx</c> + <c>decoder.onnx</c> pair with
/// <see cref="OrtIoBinding"/> so:
/// <list type="bullet">
///   <item>Cross-attention KV tensors (<c>present_*_cross_*</c> → <c>past_*_cross_*</c>) stay in
///   encoder/decoder device memory for the entire 30 s window (zero per-step H2D copies).</item>
///   <item>Self-attention KV tensors (<c>past_*_self_*</c> / <c>present_*_self_*</c>) ping-pong
///   between two fixed-shape pre-allocated device buffer sets (<c>[1, nHeads, maxKv, headDim]</c>)
///   using two pre-bound <see cref="OrtIoBinding"/>s — zero per-step allocation, zero rebinding,
///   and zero D2H/H2D round-trips.</item>
/// </list>
/// When a session reports host-resident memory only (CPU tests or fallback), the exact same
/// ping-pong structure runs over host <see cref="OrtValue"/> buffers.
/// <para>
/// Not thread-safe: <see cref="RunEncoder"/>, <see cref="DecodeGreedy"/> and <see cref="Dispose"/>
/// must not be called concurrently on one instance. Each transcription call owns its own decoder.
/// </para>
/// </summary>
internal sealed class WhisperDinKvDecoder : IDisposable
{
    internal sealed record DinWhisperLayout(
        int Layers,
        int Heads,
        int MaxSelfKvLength,
        int CrossKvLength,
        int HeadDim,
        int VocabSize,
        int MelBins,
        int MelFrames);

    private readonly InferenceSession encoderSession;
    private readonly InferenceSession decoderSession;
    private readonly DinWhisperLayout layout;
    private readonly string[] crossOutputNames;
    private readonly string[] pastSelfKeyNames;
    private readonly string[] pastSelfValueNames;
    private readonly string[] presentSelfKeyNames;
    private readonly string[] presentSelfValueNames;
    private readonly string[] pastCrossKeyNames;
    private readonly string[] pastCrossValueNames;

    private readonly bool encoderUsesDeviceInput;
    private readonly bool decoderUsesDeviceInput;
    private readonly bool crossKvDirectlyShareable;
    private readonly OrtMemoryInfo encoderCrossOutputMemory;
    private readonly OrtAllocator decoderCrossAllocator;

    private readonly OrtIoBinding encoderBinding;
    private readonly RunOptions encoderRunOptions;
    private readonly OrtValue encoderInputHost;
    private readonly OrtValue encoderInputBound;
    private readonly Float16[]? encoderInputManaged;

    private readonly OrtIoBinding prefillBinding;
    private readonly OrtIoBinding[] stepBindings;
    private readonly RunOptions decoderRunOptions;

    private readonly OrtValue[][] selfKeys;
    private readonly OrtValue[][] selfValues;
    private readonly OrtValue[]? decoderCrossKeys;
    private readonly OrtValue[]? decoderCrossValues;
    private OrtValue[]? activeEncoderCrossOutputs;

    private readonly OrtValue stepInputIdsHost;
    private readonly OrtValue stepInputIdsBound;
    private readonly int[]? stepInputIdsManaged;
    private readonly OrtValue stepWriteIdxHost;
    private readonly OrtValue stepWriteIdxBound;
    private readonly long[]? stepWriteIdxManaged;
    private readonly OrtValue stepNonpadHost;
    private readonly OrtValue stepNonpadBound;
    private readonly long[]? stepNonpadManaged;

    private readonly Float16[] logitsBacking;
    private readonly OrtValue logitsHostValue;
    private int activeSlot;
    private bool hasCrossKv;
    private bool disposed;

    public DinWhisperLayout Layout => layout;

    /// <summary>True when decoder self-KV buffers reside in non-CPU device memory.</summary>
    public bool UsesDeviceKvCache { get; }

    /// <summary>True when encoder cross-KV outputs bind directly into decoder without copying.</summary>
    public bool UsesZeroCopyCrossKv => crossKvDirectlyShareable;

    public WhisperDinKvDecoder(InferenceSession encoderSession, InferenceSession decoderSession)
    {
        this.encoderSession = encoderSession ?? throw new ArgumentNullException(nameof(encoderSession));
        this.decoderSession = decoderSession ?? throw new ArgumentNullException(nameof(decoderSession));
        layout = DiscoverLayout(encoderSession, decoderSession);

        int layers = layout.Layers;
        pastSelfKeyNames = new string[layers];
        pastSelfValueNames = new string[layers];
        presentSelfKeyNames = new string[layers];
        presentSelfValueNames = new string[layers];
        pastCrossKeyNames = new string[layers];
        pastCrossValueNames = new string[layers];
        crossOutputNames = new string[layers * 2];

        for (int l = 0; l < layers; l++)
        {
            pastSelfKeyNames[l] = $"past_key_self_{l}";
            pastSelfValueNames[l] = $"past_value_self_{l}";
            presentSelfKeyNames[l] = $"present_key_self_{l}";
            presentSelfValueNames[l] = $"present_value_self_{l}";
            pastCrossKeyNames[l] = $"past_key_cross_{l}";
            pastCrossValueNames[l] = $"past_value_cross_{l}";
            crossOutputNames[l] = $"present_key_cross_{l}";
            crossOutputNames[layers + l] = $"present_value_cross_{l}";
        }

        // Resolve memory placement for encoder and decoder
        OrtMemoryInfo encInMem = GetInputMemoryInfo(encoderSession, "audio_features");
        OrtAllocator? encInAlloc = TryGetDeviceAllocator(encInMem);
        encoderUsesDeviceInput = encInAlloc is not null;

        OrtMemoryInfo encOutMem = GetOutputMemoryInfo(encoderSession, crossOutputNames[0]);
        encoderCrossOutputMemory = encOutMem;

        OrtMemoryInfo decInScalarMem = GetInputMemoryInfo(decoderSession, "input_ids");
        OrtAllocator? decScalarAlloc = TryGetDeviceAllocator(decInScalarMem);
        decoderUsesDeviceInput = decScalarAlloc is not null;

        OrtMemoryInfo decSelfKvMem = GetInputMemoryInfo(decoderSession, pastSelfKeyNames[0]);
        OrtAllocator? decSelfKvAlloc = TryGetDeviceAllocator(decSelfKvMem);
        UsesDeviceKvCache = decSelfKvAlloc is not null;

        OrtMemoryInfo decCrossKvMem = GetInputMemoryInfo(decoderSession, pastCrossKeyNames[0]);
        OrtAllocator? decCrossKvAlloc = TryGetDeviceAllocator(decCrossKvMem);
        decoderCrossAllocator = decCrossKvAlloc ?? OrtAllocator.DefaultInstance;
        crossKvDirectlyShareable = IsSameMemorySpace(encOutMem, decCrossKvMem);

        OrtAllocator? encPinned = encoderUsesDeviceInput ? PinnedHostAllocatorResolver.TryResolve(encoderSession) : null;
        OrtAllocator? decPinned = decoderUsesDeviceInput ? PinnedHostAllocatorResolver.TryResolve(decoderSession) : null;

        long[] encInShape = [1, layout.MelBins, layout.MelFrames];
        (encoderInputHost, encoderInputBound, encoderInputManaged) =
            CreateStagedBuffer<Float16>(encInShape, TensorElementType.Float16, encInAlloc, encPinned);

        encoderBinding = encoderSession.CreateIoBinding();
        encoderRunOptions = new RunOptions();
        encoderBinding.BindInput("audio_features", encoderInputBound);
        for (int i = 0; i < crossOutputNames.Length; i++)
        {
            encoderBinding.BindOutputToDevice(crossOutputNames[i], encoderCrossOutputMemory);
        }

        long[] selfShape = [1, layout.Heads, layout.MaxSelfKvLength, layout.HeadDim];
        OrtAllocator selfAlloc = decSelfKvAlloc ?? OrtAllocator.DefaultInstance;
        selfKeys = [new OrtValue[layers], new OrtValue[layers]];
        selfValues = [new OrtValue[layers], new OrtValue[layers]];
        for (int slot = 0; slot < 2; slot++)
        {
            for (int l = 0; l < layers; l++)
            {
                selfKeys[slot][l] = OrtValue.CreateAllocatedTensorValue(selfAlloc, TensorElementType.Float16, selfShape);
                selfValues[slot][l] = OrtValue.CreateAllocatedTensorValue(selfAlloc, TensorElementType.Float16, selfShape);
            }
        }

        if (!crossKvDirectlyShareable)
        {
            long[] crossShape = [1, layout.Heads, layout.CrossKvLength, layout.HeadDim];
            decoderCrossKeys = new OrtValue[layers];
            decoderCrossValues = new OrtValue[layers];
            for (int l = 0; l < layers; l++)
            {
                decoderCrossKeys[l] = OrtValue.CreateAllocatedTensorValue(decoderCrossAllocator, TensorElementType.Float16, crossShape);
                decoderCrossValues[l] = OrtValue.CreateAllocatedTensorValue(decoderCrossAllocator, TensorElementType.Float16, crossShape);
            }
        }

        (stepInputIdsHost, stepInputIdsBound, stepInputIdsManaged) =
            CreateStagedBuffer<int>([1, 1], TensorElementType.Int32, decScalarAlloc, decPinned);
        (stepWriteIdxHost, stepWriteIdxBound, stepWriteIdxManaged) =
            CreateStagedBuffer<long>([1], TensorElementType.Int64, decScalarAlloc, decPinned);
        (stepNonpadHost, stepNonpadBound, stepNonpadManaged) =
            CreateStagedBuffer<long>([1], TensorElementType.Int64, decScalarAlloc, decPinned);

        logitsBacking = new Float16[layout.VocabSize];
        logitsHostValue = OrtValue.CreateTensorValueFromMemory(logitsBacking, [1, 1, layout.VocabSize]);

        decoderRunOptions = new RunOptions();
        prefillBinding = decoderSession.CreateIoBinding();
        stepBindings = [decoderSession.CreateIoBinding(), decoderSession.CreateIoBinding()];

        for (int slot = 0; slot < 2; slot++)
        {
            OrtIoBinding b = stepBindings[slot];
            int outSlot = 1 - slot;
            b.BindInput("input_ids", stepInputIdsBound);
            b.BindInput("write_indices", stepWriteIdxBound);
            b.BindInput("nonpad_kv_seqlen", stepNonpadBound);
            for (int l = 0; l < layers; l++)
            {
                b.BindInput(pastSelfKeyNames[l], selfKeys[slot][l]);
                b.BindInput(pastSelfValueNames[l], selfValues[slot][l]);
                b.BindOutput(presentSelfKeyNames[l], selfKeys[outSlot][l]);
                b.BindOutput(presentSelfValueNames[l], selfValues[outSlot][l]);
            }

            b.BindOutput("logits", logitsHostValue);
        }
    }

    /// <summary>
    /// Runs <c>encoder.onnx</c> for one 30 s mel window and keeps cross-attention KV bound in
    /// device memory for subsequent prefill/decode calls.
    /// </summary>
    public void RunEncoder(ReadOnlySpan<Float16> melFeatures, CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        cancellationToken.ThrowIfCancellationRequested();

        int expected = layout.MelBins * layout.MelFrames;
        if (melFeatures.Length != expected)
        {
            throw new ArgumentException(
                $"Expected {expected} mel Float16 elements ([1, {layout.MelBins}, {layout.MelFrames}]), got {melFeatures.Length}.",
                nameof(melFeatures));
        }

        Span<Float16> hostSpan = encoderInputManaged is not null
            ? encoderInputManaged.AsSpan()
            : encoderInputHost.GetTensorMutableDataAsSpan<Float16>();
        melFeatures.CopyTo(hostSpan);

        if (encoderUsesDeviceInput)
        {
            OrtEnv.Instance().CopyTensors([encoderInputHost], [encoderInputBound], default);
        }

        encoderSession.RunWithBinding(encoderRunOptions, encoderBinding);
        encoderBinding.SynchronizeBoundOutputs();

        OrtValue[] newCrossOutputs = [.. encoderBinding.GetOutputValues()];
        int layers = layout.Layers;
        if (newCrossOutputs.Length != layers * 2)
        {
            DisposeArray(newCrossOutputs);
            throw new InvalidOperationException(
                $"Expected {layers * 2} encoder cross-KV outputs, got {newCrossOutputs.Length}.");
        }

        if (crossKvDirectlyShareable)
        {
            for (int l = 0; l < layers; l++)
            {
                stepBindings[0].BindInput(pastCrossKeyNames[l], newCrossOutputs[l]);
                stepBindings[0].BindInput(pastCrossValueNames[l], newCrossOutputs[layers + l]);
                stepBindings[1].BindInput(pastCrossKeyNames[l], newCrossOutputs[l]);
                stepBindings[1].BindInput(pastCrossValueNames[l], newCrossOutputs[layers + l]);
            }

            // Dispose previous chunk's cross-KV only after rebinding the new chunk.
            DisposeArray(activeEncoderCrossOutputs);
            activeEncoderCrossOutputs = newCrossOutputs;
        }
        else
        {
            try
            {
                OrtValue[] src = new OrtValue[layers * 2];
                OrtValue[] dst = new OrtValue[layers * 2];
                for (int l = 0; l < layers; l++)
                {
                    src[l] = newCrossOutputs[l];
                    dst[l] = decoderCrossKeys![l];
                    src[layers + l] = newCrossOutputs[layers + l];
                    dst[layers + l] = decoderCrossValues![l];
                }

                OrtEnv.Instance().CopyTensors(src, dst, default);
                for (int l = 0; l < layers; l++)
                {
                    stepBindings[0].BindInput(pastCrossKeyNames[l], decoderCrossKeys![l]);
                    stepBindings[0].BindInput(pastCrossValueNames[l], decoderCrossValues![l]);
                    stepBindings[1].BindInput(pastCrossKeyNames[l], decoderCrossKeys![l]);
                    stepBindings[1].BindInput(pastCrossValueNames[l], decoderCrossValues![l]);
                }
            }
            finally
            {
                DisposeArray(newCrossOutputs);
            }
        }

        hasCrossKv = true;
    }

    /// <summary>
    /// Runs a single-token prefill with <paramref name="decoderStartToken"/> and returns the
    /// highest-scoring language token ID (or <see langword="null"/> if none are valid).
    /// </summary>
    public int? DetectLanguageToken(
        int decoderStartToken,
        IReadOnlySet<int> languageTokenIds,
        CancellationToken cancellationToken,
        out bool hasNonFinite)
    {
        hasNonFinite = false;
        if (languageTokenIds.Count == 0)
        {
            return null;
        }

        RunPrefill([decoderStartToken], cancellationToken);
        int token = ArgMaxFloat16(logitsBacking, languageTokenIds, suppressedIds: null, out hasNonFinite);
        return token >= 0 ? token : null;
    }

    /// <summary>
    /// Runs prompt prefill followed by greedy auto-regressive decoding using the two pre-bound
    /// ping-pong <see cref="OrtIoBinding"/>s.
    /// </summary>
    public (int[] Tokens, bool HasNonFinite) DecodeGreedy(
        IReadOnlyList<int> promptTokens,
        int eosToken,
        int timestampBeginToken,
        int maxNewTokens,
        Func<bool, IReadOnlySet<int>>? suppressedTokens,
        CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        ArgumentNullException.ThrowIfNull(promptTokens);
        if (promptTokens.Count == 0)
        {
            throw new ArgumentException("Prompt must contain at least one token.", nameof(promptTokens));
        }

        if (!hasCrossKv)
        {
            throw new InvalidOperationException("RunEncoder must be called before DecodeGreedy.");
        }

        IReadOnlySet<int> firstStepSuppressed = BuildDecodeSuppression(suppressedTokens, true, timestampBeginToken, eosToken);
        IReadOnlySet<int> stepSuppressed = BuildDecodeSuppression(suppressedTokens, false, timestampBeginToken, eosToken);

        RunPrefill(promptTokens, cancellationToken);
        int nextToken = ArgMaxFloat16(
            logitsBacking,
            allowedIds: null,
            suppressedIds: firstStepSuppressed,
            out bool anyNonFinite);

        int maxPosition = Math.Min(layout.MaxSelfKvLength - 1, promptTokens.Count + maxNewTokens - 1);
        var output = new List<int>(Math.Min(maxNewTokens, 128));
        int pos = promptTokens.Count;

        while (nextToken != eosToken && nextToken >= 0 && pos <= maxPosition)
        {
            cancellationToken.ThrowIfCancellationRequested();
            output.Add(nextToken);
            RunStep(nextToken, pos);
            nextToken = ArgMaxFloat16(
                logitsBacking,
                allowedIds: null,
                suppressedIds: stepSuppressed,
                out bool stepNonFinite);
            anyNonFinite |= stepNonFinite;
            pos++;
        }

        return (output.ToArray(), anyNonFinite);
    }

    private IReadOnlySet<int> BuildDecodeSuppression(
        Func<bool, IReadOnlySet<int>>? suppressedTokens,
        bool isFirstOutputToken,
        int timestampBeginToken,
        int eosToken)
    {
        var suppressed = new HashSet<int>();
        if (suppressedTokens is not null)
        {
            suppressed.UnionWith(suppressedTokens(isFirstOutputToken));
        }

        for (int id = timestampBeginToken; id < logitsBacking.Length; id++)
        {
            if (id != eosToken)
            {
                suppressed.Add(id);
            }
        }

        return suppressed;
    }

    private void RunPrefill(IReadOnlyList<int> promptTokens, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (!hasCrossKv)
        {
            throw new InvalidOperationException("RunEncoder must be called before RunPrefill.");
        }

        int seqLen = promptTokens.Count;
        var idsHost = new int[seqLen];
        var writeIdxHost = new long[seqLen];
        for (int i = 0; i < seqLen; i++)
        {
            idsHost[i] = promptTokens[i];
            writeIdxHost[i] = i;
        }

        long[] nonpadHost = [seqLen];

        OrtAllocator? decScalarAlloc = decoderUsesDeviceInput
            ? TryGetDeviceAllocator(GetInputMemoryInfo(decoderSession, "input_ids"))
            : null;
        OrtAllocator? decPinned = decoderUsesDeviceInput ? PinnedHostAllocatorResolver.TryResolve(decoderSession) : null;

        (OrtValue idH, OrtValue idB, int[]? idM) = CreateStagedBuffer<int>([1, seqLen], TensorElementType.Int32, decScalarAlloc, decPinned);
        (OrtValue wiH, OrtValue wiB, long[]? wiM) = CreateStagedBuffer<long>([seqLen], TensorElementType.Int64, decScalarAlloc, decPinned);
        (OrtValue npH, OrtValue npB, long[]? npM) = CreateStagedBuffer<long>([1], TensorElementType.Int64, decScalarAlloc, decPinned);
        try
        {
            idsHost.CopyTo(idM is not null ? idM.AsSpan() : idH.GetTensorMutableDataAsSpan<int>());
            writeIdxHost.CopyTo(wiM is not null ? wiM.AsSpan() : wiH.GetTensorMutableDataAsSpan<long>());
            nonpadHost.CopyTo(npM is not null ? npM.AsSpan() : npH.GetTensorMutableDataAsSpan<long>());

            if (decoderUsesDeviceInput)
            {
                OrtEnv.Instance().CopyTensors([idH, wiH, npH], [idB, wiB, npB], default);
            }

            prefillBinding.ClearBoundInputs();
            prefillBinding.ClearBoundOutputs();
            prefillBinding.BindInput("input_ids", idB);
            prefillBinding.BindInput("write_indices", wiB);
            prefillBinding.BindInput("nonpad_kv_seqlen", npB);

            OrtValue[] crossK = crossKvDirectlyShareable ? activeEncoderCrossOutputs! : decoderCrossKeys!;
            int layers = layout.Layers;
            for (int l = 0; l < layers; l++)
            {
                prefillBinding.BindInput(pastSelfKeyNames[l], selfKeys[0][l]);
                prefillBinding.BindInput(pastSelfValueNames[l], selfValues[0][l]);
                prefillBinding.BindInput(pastCrossKeyNames[l], crossK[l]);
                prefillBinding.BindInput(pastCrossValueNames[l], crossKvDirectlyShareable ? crossK[layers + l] : decoderCrossValues![l]);
                prefillBinding.BindOutput(presentSelfKeyNames[l], selfKeys[1][l]);
                prefillBinding.BindOutput(presentSelfValueNames[l], selfValues[1][l]);
            }

            prefillBinding.BindOutput("logits", logitsHostValue);
            decoderSession.RunWithBinding(decoderRunOptions, prefillBinding);
            prefillBinding.SynchronizeBoundOutputs();
            activeSlot = 1;
        }
        finally
        {
            prefillBinding.ClearBoundInputs();
            prefillBinding.ClearBoundOutputs();
            DisposeStaged(idH, idB);
            DisposeStaged(wiH, wiB);
            DisposeStaged(npH, npB);
        }
    }

    private void RunStep(int tokenId, int position)
    {
        if (stepInputIdsManaged is not null)
        {
            stepInputIdsManaged[0] = tokenId;
            stepWriteIdxManaged![0] = position;
            stepNonpadManaged![0] = position + 1;
        }
        else
        {
            stepInputIdsHost.GetTensorMutableDataAsSpan<int>()[0] = tokenId;
            stepWriteIdxHost.GetTensorMutableDataAsSpan<long>()[0] = position;
            stepNonpadHost.GetTensorMutableDataAsSpan<long>()[0] = position + 1;
        }

        if (decoderUsesDeviceInput)
        {
            OrtEnv.Instance().CopyTensors(
                [stepInputIdsHost, stepWriteIdxHost, stepNonpadHost],
                [stepInputIdsBound, stepWriteIdxBound, stepNonpadBound],
                default);
        }

        OrtIoBinding binding = stepBindings[activeSlot];
        decoderSession.RunWithBinding(decoderRunOptions, binding);
        binding.SynchronizeBoundOutputs();
        activeSlot = 1 - activeSlot;
    }

    internal static DinWhisperLayout DiscoverLayout(InferenceSession encoderSession, InferenceSession decoderSession)
    {
        if (!encoderSession.InputMetadata.TryGetValue("audio_features", out NodeMetadata? audioMeta))
        {
            throw new InvalidOperationException("DIN Deploy Whisper encoder is missing input 'audio_features'.");
        }

        if (audioMeta.Dimensions.Length < 3)
        {
            throw new InvalidOperationException(
                $"DIN Deploy Whisper encoder 'audio_features' input must have 3 dimensions [batch, melBins, melFrames], got {audioMeta.Dimensions.Length}.");
        }

        int melBins = audioMeta.Dimensions[1];
        int melFrames = audioMeta.Dimensions[2];

        int layers = 0;
        while (decoderSession.InputMetadata.ContainsKey($"past_key_self_{layers}"))
        {
            if (!decoderSession.InputMetadata.ContainsKey($"past_value_self_{layers}") ||
                !decoderSession.OutputMetadata.ContainsKey($"present_key_self_{layers}") ||
                !decoderSession.OutputMetadata.ContainsKey($"present_value_self_{layers}") ||
                !decoderSession.InputMetadata.ContainsKey($"past_key_cross_{layers}") ||
                !decoderSession.InputMetadata.ContainsKey($"past_value_cross_{layers}") ||
                !encoderSession.OutputMetadata.ContainsKey($"present_key_cross_{layers}") ||
                !encoderSession.OutputMetadata.ContainsKey($"present_value_cross_{layers}"))
            {
                throw new InvalidOperationException($"DIN Deploy Whisper KV metadata is incomplete for layer {layers}.");
            }

            layers++;
        }

        if (layers == 0)
        {
            throw new InvalidOperationException("DIN Deploy Whisper decoder has no 'past_key_self_*' KV inputs.");
        }

        if (!decoderSession.OutputMetadata.TryGetValue("logits", out NodeMetadata? logitsMeta))
        {
            throw new InvalidOperationException("DIN Deploy Whisper decoder is missing output 'logits'.");
        }

        int[] selfDims = decoderSession.InputMetadata["past_key_self_0"].Dimensions;
        int[] crossDims = decoderSession.InputMetadata["past_key_cross_0"].Dimensions;
        if (selfDims.Length < 4)
        {
            throw new InvalidOperationException(
                $"DIN Deploy Whisper 'past_key_self_0' must have 4 dimensions [batch, heads, seqLen, headDim], got {selfDims.Length}.");
        }

        if (crossDims.Length < 3)
        {
            throw new InvalidOperationException(
                $"DIN Deploy Whisper 'past_key_cross_0' must have at least 3 dimensions [batch, heads, crossKv, ...], got {crossDims.Length}.");
        }

        int heads = selfDims[1];
        int maxSelfKv = selfDims[2];
        int headDim = selfDims[3];
        int crossKv = crossDims[2];
        int vocabSize = logitsMeta.Dimensions[^1];

        return new DinWhisperLayout(layers, heads, maxSelfKv, crossKv, headDim, vocabSize, melBins, melFrames);
    }

    internal static int ArgMaxFloat16(
        ReadOnlySpan<Float16> logits,
        IReadOnlySet<int>? allowedIds,
        IReadOnlySet<int>? suppressedIds,
        out bool hasNonFinite)
    {
        hasNonFinite = false;
        int bestId = -1;
        float bestVal = float.NegativeInfinity;

        if (allowedIds is not null)
        {
            foreach (int id in allowedIds)
            {
                if ((uint)id >= (uint)logits.Length)
                {
                    continue;
                }

                float v = (float)logits[id];
                if (!float.IsFinite(v))
                {
                    hasNonFinite = true;
                    continue;
                }

                if (v > bestVal)
                {
                    bestVal = v;
                    bestId = id;
                }
            }

            return bestId;
        }

        for (int i = 0; i < logits.Length; i++)
        {
            float v = (float)logits[i];
            if (!float.IsFinite(v))
            {
                hasNonFinite = true;
                continue;
            }

            if (suppressedIds is not null && suppressedIds.Contains(i))
            {
                continue;
            }

            if (v > bestVal)
            {
                bestVal = v;
                bestId = i;
            }
        }

        return bestId;
    }

    public void Dispose()
    {
        if (disposed)
        {
            return;
        }

        disposed = true;
        foreach (OrtIoBinding b in stepBindings)
        {
            b.ClearBoundInputs();
            b.ClearBoundOutputs();
            b.Dispose();
        }

        prefillBinding.ClearBoundInputs();
        prefillBinding.ClearBoundOutputs();
        prefillBinding.Dispose();
        encoderBinding.ClearBoundInputs();
        encoderBinding.ClearBoundOutputs();
        encoderBinding.Dispose();

        DisposeArray(activeEncoderCrossOutputs);
        DisposeArray(decoderCrossKeys);
        DisposeArray(decoderCrossValues);
        for (int slot = 0; slot < 2; slot++)
        {
            DisposeArray(selfKeys[slot]);
            DisposeArray(selfValues[slot]);
        }

        DisposeStaged(encoderInputHost, encoderInputBound);
        DisposeStaged(stepInputIdsHost, stepInputIdsBound);
        DisposeStaged(stepWriteIdxHost, stepWriteIdxBound);
        DisposeStaged(stepNonpadHost, stepNonpadBound);
        logitsHostValue.Dispose();
        encoderRunOptions.Dispose();
        decoderRunOptions.Dispose();
    }

    private static (OrtValue Host, OrtValue Bound, T[]? Managed) CreateStagedBuffer<T>(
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

    private static OrtMemoryInfo GetOutputMemoryInfo(InferenceSession session, string name)
    {
        IReadOnlyList<OrtMemoryInfo> infos = session.GetMemoryInfosForOutputs();
        for (int i = 0; i < session.OutputNames.Count && i < infos.Count; i++)
        {
            if (string.Equals(session.OutputNames[i], name, StringComparison.Ordinal))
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

    private static bool IsSameMemorySpace(OrtMemoryInfo a, OrtMemoryInfo b) =>
        a.Equals(b) ||
        (string.Equals(a.Name, b.Name, StringComparison.OrdinalIgnoreCase) && a.Id == b.Id);

    private static void DisposeStaged(OrtValue host, OrtValue bound)
    {
        if (!ReferenceEquals(host, bound))
        {
            bound.Dispose();
        }

        host.Dispose();
    }

    private static void DisposeArray(OrtValue[]? values)
    {
        if (values is null)
        {
            return;
        }

        foreach (OrtValue value in values)
        {
            value?.Dispose();
        }
    }
}
