using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Onnx.Qwen3Asr;

/// <summary>
/// Runs Qwen3-ASR's <c>decoder_init</c> and <c>decoder_step</c> graphs with <see cref="OrtIoBinding"/>
/// so the KV cache (<c>present_*</c> → <c>past_*</c>) stays in session memory (CPU, CUDA, or
/// TensorRT-RTX) between steps without per-token D2H/H2D round-trips or CPU array clones.
/// </summary>
internal sealed class Qwen3AsrKvStepper : IDisposable
{
    private readonly InferenceSession _initSession;
    private readonly InferenceSession _stepSession;
    private readonly OrtMemoryInfo _cacheMemory;
    private readonly string[] _presentNames;
    private readonly string[] _pastNames;
    private readonly OrtIoBinding _initBinding;
    private readonly RunOptions _initRunOptions;
    private readonly OrtIoBinding _stepBinding;
    private readonly RunOptions _stepRunOptions;
    private readonly bool _stepRequiresDeviceInputs;
    private readonly DeviceBoundTensor<float>? _stepEmbedsDevice;
    private readonly DeviceBoundTensor<long>? _stepPositionDevice;
    private readonly float[]? _stepEmbedsHostBuffer;
    private readonly long[]? _stepPositionHostBuffer;
    private readonly OrtValue? _stepEmbedsHostValue;
    private readonly OrtValue? _stepPositionHostValue;
    private OrtValue[]? _pastKv;
    private bool _disposed;

    private Qwen3AsrKvStepper(
        InferenceSession initSession,
        InferenceSession stepSession,
        OrtMemoryInfo cacheMemory,
        string[] presentNames,
        string[] pastNames,
        int hiddenSize)
    {
        _initSession = initSession;
        _stepSession = stepSession;
        _cacheMemory = cacheMemory;
        _presentNames = presentNames;
        _pastNames = pastNames;
        try
        {
            _initBinding = initSession.CreateIoBinding();
            _initRunOptions = new RunOptions();
            _stepBinding = stepSession.CreateIoBinding();
            _stepRunOptions = new RunOptions();

            OrtAllocator? stepInputAllocator = ResolveDeviceInputAllocator(stepSession);
            _stepRequiresDeviceInputs = stepInputAllocator is not null;
            if (stepInputAllocator is not null)
            {
                OrtAllocator? pinnedHost = PinnedHostAllocatorResolver.TryResolve(stepSession);
                _stepEmbedsDevice = new DeviceBoundTensor<float>(stepInputAllocator, [1, 1, hiddenSize], pinnedHost);
                _stepPositionDevice = new DeviceBoundTensor<long>(stepInputAllocator, [1, 1], pinnedHost);
            }
            else
            {
                _stepEmbedsHostBuffer = new float[hiddenSize];
                _stepPositionHostBuffer = new long[1];
                _stepEmbedsHostValue = OrtValue.CreateTensorValueFromMemory(_stepEmbedsHostBuffer, [1, 1, hiddenSize]);
                _stepPositionHostValue = OrtValue.CreateTensorValueFromMemory(_stepPositionHostBuffer, [1, 1]);
            }
        }
        catch
        {
            // A failed setup must release what it already acquired: the caller never receives
            // the half-built stepper, and finalizer-time cleanup can arrive too late under
            // the memory pressure that caused the failure.
            Dispose();
            throw;
        }
    }

    public static Qwen3AsrKvStepper? TryCreate(
        InferenceSession initSession,
        InferenceSession stepSession,
        int hiddenSize)
    {
        ArgumentNullException.ThrowIfNull(initSession);
        ArgumentNullException.ThrowIfNull(stepSession);

        OrtMemoryInfo? cacheMemory = ResolveBoundCacheMemory(stepSession);
        if (cacheMemory is null)
        {
            return null;
        }

        if (!TryResolveKvPairs(initSession, stepSession, out string[] presentNames, out string[] pastNames))
        {
            return null;
        }

        return new Qwen3AsrKvStepper(
            initSession,
            stepSession,
            cacheMemory,
            presentNames,
            pastNames,
            hiddenSize);
    }

    public int RunInit(IReadOnlyList<NamedOnnxValue> initInputs, CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        cancellationToken.ThrowIfCancellationRequested();

        OrtAllocator? initDeviceAllocator = ResolveDeviceInputAllocator(_initSession);
        List<OrtValue>? stagedValues = null;

        // Binding, device allocation, and uploads are attempt-scoped: a transient failure
        // retries the whole staging inside the bound run, so each attempt rebuilds the
        // bindings from scratch and releases the previous attempt's OrtValues first. The
        // active KV cache is untouched until CaptureKvAndSelectNextToken swaps it in.
        void StageInit()
        {
            _initBinding.ClearBoundInputs();
            _initBinding.ClearBoundOutputs();
            if (stagedValues is not null)
            {
                foreach (OrtValue value in stagedValues)
                {
                    value.Dispose();
                }

                stagedValues = null;
            }

            var attemptValues = new List<OrtValue>(initInputs.Count * 2);
            var hostValues = new List<OrtValue>(initInputs.Count);
            var deviceValues = new List<OrtValue>(initInputs.Count);
            try
            {
                foreach (NamedOnnxValue input in initInputs)
                {
                    OrtValue hostValue = CreateHostOrtValue(input);
                    attemptValues.Add(hostValue);
                    if (initDeviceAllocator is not null)
                    {
                        OrtTensorTypeAndShapeInfo shapeInfo = hostValue.GetTensorTypeAndShape();
                        OrtValue deviceValue = OrtValue.CreateAllocatedTensorValue(
                            initDeviceAllocator, shapeInfo.ElementDataType, shapeInfo.Shape);
                        attemptValues.Add(deviceValue);
                        hostValues.Add(hostValue);
                        deviceValues.Add(deviceValue);
                        _initBinding.BindInput(input.Name, deviceValue);
                    }
                    else
                    {
                        _initBinding.BindInput(input.Name, hostValue);
                    }
                }

                if (initDeviceAllocator is not null && hostValues.Count > 0)
                {
                    OrtEnv.Instance().CopyTensors(hostValues.ToArray(), deviceValues.ToArray(), default);
                }

                _initBinding.BindOutputToDevice("logits", OrtMemoryInfo.DefaultInstance);
                for (int i = 0; i < _presentNames.Length; i++)
                {
                    _initBinding.BindOutputToDevice(_presentNames[i], _cacheMemory);
                }
            }
            catch
            {
                foreach (OrtValue value in attemptValues)
                {
                    value.Dispose();
                }

                throw;
            }

            stagedValues = attemptValues;
        }

        try
        {
            _initSession.RunWithBindingRetry(
                _initRunOptions, _initBinding, cancellationToken: cancellationToken, beforeRun: StageInit);

            return CaptureKvAndSelectNextToken(_initBinding);
        }
        finally
        {
            // ORT keeps its own references to bound OrtValues, so clearing the init
            // bindings releases the one-shot prompt tensors instead of holding them for
            // the whole decode; the extracted present_* values keep the KV cache alive.
            _initBinding.ClearBoundInputs();
            _initBinding.ClearBoundOutputs();
            if (stagedValues is not null)
            {
                foreach (OrtValue value in stagedValues)
                {
                    value.Dispose();
                }
            }
        }
    }

    public int RunStep(ReadOnlySpan<float> tokenEmbedding, long position, CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        cancellationToken.ThrowIfCancellationRequested();

        if (_pastKv is null)
        {
            throw new InvalidOperationException("RunInit must be called before RunStep.");
        }

        // The embedding copy is a pure managed write into the pinned host buffer, so it runs
        // eagerly — tokenEmbedding is a ref-like span the retried lambda cannot capture. The
        // native staging (CopyTensors) and rebinding run inside the retried attempt: a
        // transient allocation failure there gets the same backoff-and-retry the run itself
        // gets, and a retry re-copies the same host buffer contents.
        if (_stepRequiresDeviceInputs)
        {
            _stepEmbedsDevice!.CopyFrom(tokenEmbedding);
            _stepPositionDevice!.Span[0] = position;
        }
        else
        {
            tokenEmbedding.CopyTo(_stepEmbedsHostBuffer!);
            _stepPositionHostBuffer![0] = position;
        }

        void StageInputs()
        {
            _stepBinding.ClearBoundInputs();
            _stepBinding.ClearBoundOutputs();

            if (_stepRequiresDeviceInputs)
            {
                OrtEnv.Instance().CopyTensors(
                    [_stepEmbedsDevice!.Host, _stepPositionDevice!.Host],
                    [_stepEmbedsDevice.Device, _stepPositionDevice.Device],
                    default);
                _stepBinding.BindInput("input_embeds", _stepEmbedsDevice.Device);
                _stepBinding.BindInput("position_ids", _stepPositionDevice.Device);
            }
            else
            {
                _stepBinding.BindInput("input_embeds", _stepEmbedsHostValue!);
                _stepBinding.BindInput("position_ids", _stepPositionHostValue!);
            }

            for (int i = 0; i < _pastNames.Length; i++)
            {
                _stepBinding.BindInput(_pastNames[i], _pastKv[i]);
            }

            _stepBinding.BindOutputToDevice("logits", OrtMemoryInfo.DefaultInstance);
            for (int i = 0; i < _presentNames.Length; i++)
            {
                _stepBinding.BindOutputToDevice(_presentNames[i], _cacheMemory);
            }
        }

        _stepSession.RunWithBindingRetry(
            _stepRunOptions, _stepBinding, cancellationToken: cancellationToken, beforeRun: StageInputs);

        return CaptureKvAndSelectNextToken(_stepBinding);
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        DisposePastKv();
        _stepEmbedsDevice?.Dispose();
        _stepPositionDevice?.Dispose();
        _stepEmbedsHostValue?.Dispose();
        _stepPositionHostValue?.Dispose();
        _initBinding?.Dispose();
        _initRunOptions?.Dispose();
        _stepBinding?.Dispose();
        _stepRunOptions?.Dispose();
    }

    private int CaptureKvAndSelectNextToken(OrtIoBinding binding)
    {
        OrtValue[] outputs = [.. binding.GetOutputValues()];
        try
        {
            // Output order matches BindOutputToDevice order: [0] = logits, [1..N] = present_*.
            OrtValue logitsValue = outputs[0];
            OrtTensorTypeAndShapeInfo logitsInfo = logitsValue.GetTensorTypeAndShape();
            long[] shape = logitsInfo.Shape;
            int vocabSize = checked((int)shape[^1]);
            int seqLen = checked((int)shape[1]);
            ReadOnlySpan<float> logitsSpan = logitsValue.GetTensorDataAsSpan<float>();
            int nextToken = ArgMaxLastRow(logitsSpan, seqLen - 1, vocabSize);

            var nextKv = new OrtValue[_presentNames.Length];
            for (int i = 0; i < _presentNames.Length; i++)
            {
                nextKv[i] = outputs[i + 1];
                outputs[i + 1] = null!;
            }

            DisposePastKv();
            _pastKv = nextKv;
            return nextToken;
        }
        finally
        {
            foreach (OrtValue? value in outputs)
            {
                value?.Dispose();
            }
        }
    }

    private void DisposePastKv()
    {
        if (_pastKv is null)
        {
            return;
        }

        foreach (OrtValue value in _pastKv)
        {
            value.Dispose();
        }

        _pastKv = null;
    }

    private static int ArgMaxLastRow(ReadOnlySpan<float> logits, int timeIndex, int vocabSize)
    {
        int offset = timeIndex * vocabSize;
        ReadOnlySpan<float> row = logits.Slice(offset, vocabSize);
        int bestToken = 0;
        float bestValue = float.NegativeInfinity;
        for (int tokenIndex = 0; tokenIndex < row.Length; tokenIndex++)
        {
            float value = row[tokenIndex];
            if (value > bestValue)
            {
                bestValue = value;
                bestToken = tokenIndex;
            }
        }

        return bestToken;
    }

    private static bool TryResolveKvPairs(
        InferenceSession initSession,
        InferenceSession stepSession,
        out string[] presentNames,
        out string[] pastNames)
    {
        presentNames = [];
        pastNames = [];

        if (!initSession.OutputMetadata.ContainsKey("logits") ||
            !stepSession.OutputMetadata.ContainsKey("logits") ||
            !stepSession.InputMetadata.ContainsKey("input_embeds") ||
            !stepSession.InputMetadata.ContainsKey("position_ids"))
        {
            return false;
        }

        var presents = new List<string>();
        var pasts = new List<string>();
        foreach (string outputName in stepSession.OutputNames)
        {
            if (string.Equals(outputName, "logits", StringComparison.Ordinal))
            {
                continue;
            }

            if (!initSession.OutputMetadata.ContainsKey(outputName))
            {
                return false;
            }

            string pastName = outputName.Replace("present_", "past_", StringComparison.Ordinal);
            if (!stepSession.InputMetadata.ContainsKey(pastName))
            {
                return false;
            }

            presents.Add(outputName);
            pasts.Add(pastName);
        }

        if (presents.Count == 0)
        {
            return false;
        }

        presentNames = presents.ToArray();
        pastNames = pasts.ToArray();
        return true;
    }

    private static OrtMemoryInfo? ResolveBoundCacheMemory(InferenceSession stepSession)
    {
        int presentIndex = -1;
        for (int i = 0; i < stepSession.OutputNames.Count; i++)
        {
            if (!string.Equals(stepSession.OutputNames[i], "logits", StringComparison.Ordinal))
            {
                presentIndex = i;
                break;
            }
        }

        if (presentIndex < 0)
        {
            return null;
        }

        IReadOnlyList<OrtMemoryInfo> outputInfos = stepSession.GetMemoryInfosForOutputs();
        if (presentIndex >= outputInfos.Count)
        {
            return null;
        }

        OrtMemoryInfo info = outputInfos[presentIndex];
        if (info.Name is "Cpu" or "Cuda")
        {
            return info;
        }

        if (info.Equals(OrtMemoryInfo.DefaultInstance))
        {
            return null;
        }

        OrtAllocator? allocator = OrtEnv.Instance().GetSharedAllocator(info);
        return allocator is not null && !allocator.IsInvalid ? info : null;
    }

    private static OrtAllocator? ResolveDeviceInputAllocator(InferenceSession session)
    {
        foreach (OrtMemoryInfo info in session.GetMemoryInfosForInputs())
        {
            if (info.Equals(OrtMemoryInfo.DefaultInstance) ||
                string.Equals(info.Name, "Cpu", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            OrtAllocator? allocator = OrtEnv.Instance().GetSharedAllocator(info);
            if (allocator is not null && !allocator.IsInvalid)
            {
                return allocator;
            }
        }

        return null;
    }

    private static OrtValue CreateHostOrtValue(NamedOnnxValue input)
    {
        if (input.ValueType == OnnxValueType.ONNX_TYPE_TENSOR)
        {
            if (input.AsTensor<float>() is { } floatTensor)
            {
                return CreateTensorHostValue(input.Name, floatTensor);
            }

            if (input.AsTensor<long>() is { } longTensor)
            {
                return CreateTensorHostValue(input.Name, longTensor);
            }
        }

        throw new NotSupportedException($"Unsupported Qwen3-ASR input '{input.Name}'.");
    }

    private static OrtValue CreateTensorHostValue<T>(string name, Tensor<T> tensor)
        where T : unmanaged
    {
        long[] shape = Array.ConvertAll(tensor.Dimensions.ToArray(), static d => (long)d);
        if (tensor is DenseTensor<T> dense)
        {
            return OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, dense.Buffer, shape);
        }

        // ORT-backed result tensors (for example an encoder output passed straight into the
        // decoder inputs) are not DenseTensor instances, so their memory cannot be wrapped
        // directly. Copy once into a managed array; the Memory<T> keeps the copy alive for the
        // OrtValue's lifetime.
        int count = checked((int)tensor.Length);
        var copy = new T[count];
        int index = 0;
        foreach (T value in tensor)
        {
            if (index >= count)
            {
                break;
            }

            copy[index++] = value;
        }

        if (index != count)
        {
            throw new NotSupportedException($"Qwen3-ASR input '{name}' tensor length mismatch.");
        }

        return OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, copy.AsMemory(), shape);
    }
}
