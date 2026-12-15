using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Onnx.ParakeetTdt;

/// <summary>
/// Greedy Token-and-Duration Transducer decoding (NeMo <c>GreedyTDTInfer</c>, mirrored from the
/// parakeet-rs port of this export). The joint emits <c>vocab.Count</c> token logits (blank last)
/// followed by one logit per duration class; token and duration are chosen independently.
/// </summary>
internal sealed class ParakeetTdtGreedyDecoder : IDisposable
{
    private const int MaxSymbolsPerStep = 10;
    private const int HiddenDim = 1024;

    /// <summary>Test/diagnostic hook: forces the managed run path on TRT-RTX sessions for parity checks.</summary>
    internal static bool TrtRtxBoundRunDisabled;

    private readonly InferenceSession decoderJointSession;
    private readonly ParakeetTdtVocab vocab;
    private readonly ExecutionProviderKind? provider;
    private readonly TensorElementType targetsElementType;
    private readonly TensorElementType targetLengthElementType;
    private readonly int[] stateShape;
    private readonly DecoderRun? boundRun;

    internal ParakeetTdtGreedyDecoder(
        InferenceSession decoderJointSession,
        ParakeetTdtVocab vocab,
        ExecutionProviderKind? provider)
    {
        this.decoderJointSession = decoderJointSession;
        this.vocab = vocab;
        this.provider = provider;

        IReadOnlyDictionary<string, NodeMetadata> meta = decoderJointSession.InputMetadata;
        targetsElementType = meta["targets"].ElementDataType;
        targetLengthElementType = meta["target_length"].ElementDataType;
        stateShape = ResolveStateShape(meta["input_states_1"].Dimensions);

        // Only Int32/Int64 integer inputs can be bound faithfully; anything else stays on the
        // managed path, which throws NotSupportedException naming the offending input.
        if (ShouldUseDeviceBoundRuns(provider)
            && IsSupportedIntegerType(targetsElementType)
            && IsSupportedIntegerType(targetLengthElementType)
            && TryGetSharedDeviceAllocator(decoderJointSession, out OrtAllocator? allocator))
        {
            boundRun = new DecoderRun(
                decoderJointSession,
                allocator!,
                HiddenDim,
                stateShape,
                targetsElementType,
                targetLengthElementType);
        }
    }

    internal readonly record struct EmittedToken(int TokenId, int Frame, int Duration);

    internal bool UsesDeviceBoundRuns => boundRun is not null;

    public IReadOnlyList<EmittedToken> Decode(
        Tensor<float> encoded,
        int encodedLength,
        CancellationToken cancellationToken = default)
    {
        int frameCount = Math.Min(encodedLength, encoded.Dimensions[2]);
        if (boundRun is not null)
        {
            return DecodeBound(boundRun, encoded, frameCount, cancellationToken);
        }

        return DecodeManaged(encoded, frameCount, cancellationToken);
    }

    private List<EmittedToken> DecodeBound(
        DecoderRun run,
        Tensor<float> encoded,
        int frameCount,
        CancellationToken cancellationToken)
    {
        run.ResetStates();
        int lastToken = vocab.BlankId;
        var tokens = new List<EmittedToken>();
        int frame = 0;
        int symbolsAtFrame = 0;

        while (frame < frameCount)
        {
            cancellationToken.ThrowIfCancellationRequested();
            run.Load(encoded, frame, lastToken);
            run.CopyInputsToDevice();
            using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results =
                decoderJointSession.RunWithBindingAndNamesRetry(
                    run.RunOptions,
                    run.Binding,
                    run.BoundOutputNames,
                    cancellationToken: cancellationToken,
                    provider: provider);

            Tensor<float> logits = GetRequiredFloatTensor(results, "outputs");
            int totalLogits = checked((int)logits.Length);
            int durationCount = totalLogits - vocab.Count;
            if (durationCount <= 0)
            {
                throw new InvalidOperationException(
                    $"Parakeet joint emitted {totalLogits} logits for a {vocab.Count}-entry vocab; expected token + duration logits.");
            }

            int token = ArgMax(logits, 0, vocab.Count);
            int duration = ArgMax(logits, vocab.Count, durationCount);

            if (token != vocab.BlankId)
            {
                tokens.Add(new EmittedToken(token, frame, duration));
                lastToken = token;
                run.CommitStates(
                    GetRequiredFloatTensor(results, "output_states_1"),
                    GetRequiredFloatTensor(results, "output_states_2"));
                symbolsAtFrame++;
            }

            AdvanceFrame(token, duration, ref frame, ref symbolsAtFrame);
        }

        return tokens;
    }

    private List<EmittedToken> DecodeManaged(
        Tensor<float> encoded,
        int frameCount,
        CancellationToken cancellationToken)
    {
        var state1 = new DenseTensor<float>(stateShape);
        var state2 = new DenseTensor<float>(stateShape);
        int lastToken = vocab.BlankId;
        var tokens = new List<EmittedToken>();
        int frame = 0;
        int symbolsAtFrame = 0;

        while (frame < frameCount)
        {
            cancellationToken.ThrowIfCancellationRequested();
            DenseTensor<float> encoderFrame = SliceFrame(encoded, frame);
            using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results = decoderJointSession.RunWithRetry(
                BuildInputs(encoderFrame, lastToken, state1, state2, targetsElementType, targetLengthElementType),
                cancellationToken: cancellationToken,
                provider: provider);

            Tensor<float> logits = GetRequiredFloatTensor(results, "outputs");
            int totalLogits = checked((int)logits.Length);
            int durationCount = totalLogits - vocab.Count;
            if (durationCount <= 0)
            {
                throw new InvalidOperationException(
                    $"Parakeet joint emitted {totalLogits} logits for a {vocab.Count}-entry vocab; expected token + duration logits.");
            }

            int token = ArgMax(logits, 0, vocab.Count);
            // NeMo TDT durations for this family are [0, 1, ..., N-1] frames.
            int duration = ArgMax(logits, vocab.Count, durationCount);

            if (token != vocab.BlankId)
            {
                tokens.Add(new EmittedToken(token, frame, duration));
                lastToken = token;
                state1 = CloneTensor(GetRequiredFloatTensor(results, "output_states_1"));
                state2 = CloneTensor(GetRequiredFloatTensor(results, "output_states_2"));
                symbolsAtFrame++;
            }

            AdvanceFrame(token, duration, ref frame, ref symbolsAtFrame);
        }

        return tokens;
    }

    private void AdvanceFrame(int token, int duration, ref int frame, ref int symbolsAtFrame)
    {
        if (duration > 0)
        {
            frame += duration;
            symbolsAtFrame = 0;
        }
        else if (token == vocab.BlankId || symbolsAtFrame >= MaxSymbolsPerStep)
        {
            frame++;
            symbolsAtFrame = 0;
        }
    }

    private static bool ShouldUseDeviceBoundRuns(ExecutionProviderKind? provider) =>
        provider is ExecutionProviderKind.TensorRTRtx
        && !TrtRtxBoundRunDisabled
        && !string.Equals(Environment.GetEnvironmentVariable("TRACKDUB_DISABLE_TRT_RTX_BOUND_RUN"), "1", StringComparison.Ordinal);

    internal static bool IsSupportedIntegerType(TensorElementType elementType) =>
        elementType is TensorElementType.Int32 or TensorElementType.Int64;

    // SelectedProvider is the lease's effective (post-fallback) provider label. Only TensorRT-RTX
    // changes bound-run/retry behaviour; every other label maps to null (the retry policy's
    // permissive default) instead of guessing from the requested provider.
    internal static ExecutionProviderKind? ResolveProviderHint(string selectedProviderLabel) =>
        string.Equals(
            selectedProviderLabel,
            ProviderNames.FormatProviderLabel(ExecutionProviderKind.TensorRTRtx),
            StringComparison.Ordinal)
            ? ExecutionProviderKind.TensorRTRtx
            : null;

    private static bool TryGetSharedDeviceAllocator(InferenceSession session, out OrtAllocator? allocator)
    {
        allocator = null;
        OrtMemoryInfo? deviceMemoryInfo = session.GetMemoryInfosForInputs()
            .FirstOrDefault(static memoryInfo => !memoryInfo.Equals(OrtMemoryInfo.DefaultInstance));
        if (deviceMemoryInfo is null)
        {
            return false;
        }

        OrtAllocator? shared = OrtEnv.Instance().GetSharedAllocator(deviceMemoryInfo);
        if (shared is null || shared.IsInvalid)
        {
            return false;
        }

        allocator = shared;
        return true;
    }

    private static Tensor<float> GetRequiredFloatTensor(
        IDisposableReadOnlyCollection<DisposableNamedOnnxValue> results,
        string name) =>
        results.Single(value => string.Equals(value.Name, name, StringComparison.Ordinal)).AsTensor<float>();

    private static List<NamedOnnxValue> BuildInputs(
        DenseTensor<float> encoderFrame,
        int lastToken,
        DenseTensor<float> state1,
        DenseTensor<float> state2,
        TensorElementType targetsElementType,
        TensorElementType targetLengthElementType) =>
    [
        NamedOnnxValue.CreateFromTensor("encoder_outputs", encoderFrame),
        CreateIntegerInput("targets", targetsElementType, lastToken, [1, 1]),
        CreateIntegerInput("target_length", targetLengthElementType, 1, [1]),
        NamedOnnxValue.CreateFromTensor("input_states_1", state1),
        NamedOnnxValue.CreateFromTensor("input_states_2", state2),
    ];

    private static NamedOnnxValue CreateIntegerInput(string name, TensorElementType elementType, int value, int[] dimensions) =>
        elementType switch
        {
            TensorElementType.Int32 => NamedOnnxValue.CreateFromTensor(name, new DenseTensor<int>(new[] { value }, dimensions)),
            TensorElementType.Int64 => NamedOnnxValue.CreateFromTensor(name, new DenseTensor<long>(new long[] { value }, dimensions)),
            TensorElementType other => throw new NotSupportedException($"Parakeet decoder input '{name}' has unsupported type {other}."),
        };

    internal static int[] ResolveStateShape(int[] dims)
    {
        // [layers, batch, hidden]; batch is dynamic in the export. Short/empty declared
        // shapes fall back per-dimension instead of indexing past the end.
        int layers = dims.Length >= 1 && dims[0] > 0 ? dims[0] : 2;
        int hidden = dims.Length >= 3 && dims[2] > 0 ? dims[2] : 640;
        return [layers, 1, hidden];
    }

    private static DenseTensor<float> SliceFrame(Tensor<float> encoded, int frame)
    {
        var data = new float[HiddenDim];
        for (int hidden = 0; hidden < HiddenDim; hidden++)
        {
            data[hidden] = encoded[0, hidden, frame];
        }

        return new DenseTensor<float>(data, [1, HiddenDim, 1]);
    }

    private static DenseTensor<float> CloneTensor(Tensor<float> tensor) =>
        new(tensor.ToArray(), tensor.Dimensions.ToArray());

    private static int ArgMax(Tensor<float> values, int offset, int count)
    {
        if (values is DenseTensor<float> dense)
        {
            ReadOnlySpan<float> span = dense.Buffer.Span.Slice(offset, count);
            int best = 0;
            float bestValue = float.NegativeInfinity;
            for (int index = 0; index < span.Length; index++)
            {
                if (span[index] > bestValue)
                {
                    bestValue = span[index];
                    best = index;
                }
            }

            return best;
        }

        float[] flat = values.ToArray();
        int fallbackBest = 0;
        float fallbackBestValue = float.NegativeInfinity;
        for (int index = 0; index < count; index++)
        {
            if (flat[offset + index] > fallbackBestValue)
            {
                fallbackBestValue = flat[offset + index];
                fallbackBest = index;
            }
        }

        return fallbackBest;
    }

    public void Dispose() => boundRun?.Dispose();

    /// <summary>
    /// Persistent decoder_joint binding: encoder frame, token, and LSTM-state inputs all sit in
    /// pinned host buffers copied to fixed-address device buffers so TensorRT-RTX CUDA graphs
    /// replay without recapture across the decode loop.
    /// </summary>
    private sealed class DecoderRun : IDisposable
    {
        private readonly DeviceBoundTensor<float> encoderOutputs;
        private readonly DeviceBoundTensor<long>? targets64;
        private readonly DeviceBoundTensor<int>? targets32;
        private readonly DeviceBoundTensor<long>? targetLength64;
        private readonly DeviceBoundTensor<int>? targetLength32;
        private readonly DeviceBoundTensor<float> state1In;
        private readonly DeviceBoundTensor<float> state2In;
        private readonly OrtValue[] hostInputs;
        private readonly OrtValue[] deviceInputs;

        internal DecoderRun(
            InferenceSession session,
            OrtAllocator allocator,
            int encoderHiddenDim,
            int[] stateShape,
            TensorElementType targetsElementType,
            TensorElementType targetLengthElementType)
        {
            try
            {
                Binding = session.CreateIoBinding();
                RunOptions = new RunOptions();
                encoderOutputs = new DeviceBoundTensor<float>(allocator, [1, encoderHiddenDim, 1]);
                long[] longStateShape = Array.ConvertAll(stateShape, static d => (long)d);
                state1In = new DeviceBoundTensor<float>(allocator, longStateShape);
                state2In = new DeviceBoundTensor<float>(allocator, longStateShape);

                // Never silently coerce an unsupported integer type to Int64.
                (targets32, targets64) = targetsElementType switch
                {
                    TensorElementType.Int32 => (new DeviceBoundTensor<int>(allocator, [1, 1]), (DeviceBoundTensor<long>?)null),
                    TensorElementType.Int64 => ((DeviceBoundTensor<int>?)null, new DeviceBoundTensor<long>(allocator, [1, 1])),
                    TensorElementType other => throw new NotSupportedException(
                        $"Parakeet decoder input 'targets' has unsupported type {other}."),
                };
                (targetLength32, targetLength64) = targetLengthElementType switch
                {
                    TensorElementType.Int32 => (new DeviceBoundTensor<int>(allocator, [1]), (DeviceBoundTensor<long>?)null),
                    TensorElementType.Int64 => ((DeviceBoundTensor<int>?)null, new DeviceBoundTensor<long>(allocator, [1])),
                    TensorElementType other => throw new NotSupportedException(
                        $"Parakeet decoder input 'target_length' has unsupported type {other}."),
                };
                if (targetLength32 is not null)
                {
                    targetLength32.Backing[0] = 1;
                }
                else
                {
                    targetLength64!.Backing[0] = 1;
                }

                OrtValue targetsDevice = targets64?.Device ?? targets32!.Device;
                OrtValue targetLengthDevice = targetLength64?.Device ?? targetLength32!.Device;
                OrtValue targetsHost = targets64?.Host ?? targets32!.Host;
                OrtValue targetLengthHost = targetLength64?.Host ?? targetLength32!.Host;

                Binding.BindInput("encoder_outputs", encoderOutputs.Device);
                Binding.BindInput("targets", targetsDevice);
                Binding.BindInput("target_length", targetLengthDevice);
                Binding.BindInput("input_states_1", state1In.Device);
                Binding.BindInput("input_states_2", state2In.Device);

                // Output-bind order must match BoundOutputNames. Host-bound BindOutput targets stay
                // zeroed on TRT-RTX, so every output is device-bound and fetched.
                var outputNames = new List<string>(4) { "outputs" };
                Binding.BindOutputToDevice("outputs", OrtMemoryInfo.DefaultInstance);
                if (session.OutputMetadata.ContainsKey("prednet_lengths"))
                {
                    outputNames.Add("prednet_lengths");
                    Binding.BindOutputToDevice("prednet_lengths", OrtMemoryInfo.DefaultInstance);
                }

                outputNames.Add("output_states_1");
                Binding.BindOutputToDevice("output_states_1", OrtMemoryInfo.DefaultInstance);
                outputNames.Add("output_states_2");
                Binding.BindOutputToDevice("output_states_2", OrtMemoryInfo.DefaultInstance);
                BoundOutputNames = [.. outputNames];

                hostInputs = [encoderOutputs.Host, targetsHost, targetLengthHost, state1In.Host, state2In.Host];
                deviceInputs = [encoderOutputs.Device, targetsDevice, targetLengthDevice, state1In.Device, state2In.Device];
            }
            catch
            {
                // A mid-construction allocation/bind failure must not leak the binding,
                // run options, or any device tensors allocated so far.
                Dispose();
                throw;
            }
        }

        internal OrtIoBinding Binding { get; }

        internal RunOptions RunOptions { get; }

        internal string[] BoundOutputNames { get; }

        internal void ResetStates()
        {
            Array.Clear(state1In.Backing);
            Array.Clear(state2In.Backing);
        }

        internal void Load(Tensor<float> encoded, int frame, int lastToken)
        {
            for (int hidden = 0; hidden < encoderOutputs.Backing.Length; hidden++)
            {
                encoderOutputs.Backing[hidden] = encoded[0, hidden, frame];
            }

            if (targets64 is not null)
            {
                targets64.Backing[0] = lastToken;
            }
            else
            {
                targets32!.Backing[0] = lastToken;
            }
        }

        internal void CopyInputsToDevice() =>
            OrtEnv.Instance().CopyTensors(hostInputs, deviceInputs, default);

        internal void CommitStates(Tensor<float> state1Next, Tensor<float> state2Next)
        {
            CopyTensor(state1Next, state1In.Backing);
            CopyTensor(state2Next, state2In.Backing);
        }

        private static void CopyTensor(Tensor<float> source, float[] destination)
        {
            // A larger output would throw mid-copy and a smaller one would leave stale tail
            // values in the predictor state; both mean the export no longer matches the
            // declared state shape, so fail before either can happen.
            if (source.Length != destination.Length)
            {
                throw new InvalidOperationException(
                    $"Parakeet decoder output state has {source.Length} elements; expected {destination.Length}.");
            }

            if (source is DenseTensor<float> dense)
            {
                dense.Buffer.Span.CopyTo(destination);
                return;
            }

            int index = 0;
            foreach (float value in source)
            {
                destination[index++] = value;
            }
        }

        public void Dispose()
        {
            // Null-tolerant: also used to clean up a partially constructed instance.
            Binding?.Dispose();
            RunOptions?.Dispose();
            encoderOutputs?.Dispose();
            targets64?.Dispose();
            targets32?.Dispose();
            targetLength64?.Dispose();
            targetLength32?.Dispose();
            state1In?.Dispose();
            state2In?.Dispose();
        }
    }
}
