using System.Runtime.CompilerServices;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Onnx.Qwen3Tts.Models;

/// <summary>
/// Runs the Qwen3-TTS <c>code_predictor.onnx</c> sub-loop (groups 1..15 per frame) with
/// <see cref="OrtIoBinding"/> so its growing KV cache (<c>present_keys</c>/<c>present_values</c>)
/// stays in session memory (CPU, CUDA, or TensorRT-RTX) between sub-steps instead of
/// round-tripping to CPU 15 times per audio frame.
/// </summary>
internal sealed class CodePredictorStepper : IDisposable
{
    private const string PresentKeysName = "present_keys";

    // One frame runs at most a seqLen-2 prefill plus 14 single-token sub-steps (groups 1..15).
    private const int MaxPositions = 16;

    private const string DirectMlMemoryName = "DML";
    private const int WarmupPastLength = 8;

    private static readonly object WarmupGate = new();
    private static readonly ConditionalWeakTable<InferenceSession, object> WarmedSessions = new();

    private readonly InferenceSession _session;
    private readonly int _numLayers;
    private readonly int _numKvHeads;
    private readonly int _headDim;
    private readonly int _inputDim;
    private readonly int _elementsPerPosition;
    private readonly OrtMemoryInfo? _cacheMemory;
    private readonly OrtAllocator? _deviceInputAllocator;
    private readonly OrtIoBinding? _binding;
    private readonly RunOptions? _runOptions;
    private readonly float[] _emptyCache = [];
    private float[]? _hostKeys;
    private float[]? _hostValues;
    private float[] _logitsBuffer = [];
    private OrtValue? _pastKeys;
    private OrtValue? _pastValues;
    private int _pastLength;
    private bool _disposed;

    public CodePredictorStepper(
        InferenceSession session,
        int numLayers,
        int numKvHeads,
        int headDim,
        int inputDim,
        bool forceHostMode = false)
    {
        ArgumentNullException.ThrowIfNull(session);
        _session = session;
        _numLayers = numLayers;
        _numKvHeads = numKvHeads;
        _headDim = headDim;
        _inputDim = inputDim;
        _elementsPerPosition = numLayers * numKvHeads * headDim;

        _cacheMemory = forceHostMode ? null : ResolveBoundCacheMemory(session);
        if (_cacheMemory is not null)
        {
            _deviceInputAllocator = ResolveDeviceInputAllocator(session);
            _binding = session.CreateIoBinding();
            _runOptions = new RunOptions();
        }
        else
        {
            _hostKeys = new float[_elementsPerPosition * MaxPositions];
            _hostValues = new float[_elementsPerPosition * MaxPositions];

            if (FindCacheOutputMemory(session)?.Name == DirectMlMemoryName)
            {
                try
                {
                    TryWarmFirstShape(session, numLayers, numKvHeads, headDim, inputDim);
                }
                catch (OnnxRuntimeException)
                {
                    // The warm-up is only an optimization; the real shapes may still run, so do not fail the synthesis.
                }
            }
        }
    }

    /// <summary>
    /// Runs one throwaway single-token call with a cached prefix, once per session. DirectML
    /// recompiles its operators whenever an input shape changes and keeps only the first shape a
    /// session sees cheap. The first real call of a frame (two tokens, empty cache) would take that
    /// slot and leave the other 14 calls slow, which made a 15-call frame take 859 ms instead of 336 ms.
    /// The prefix length does not need to match later calls: 2, 8 and 15 measured the same.
    /// The session is marked before the call, so a failed warm-up is not retried; the constructor treats the failure as non-fatal.
    /// </summary>
    /// <returns><see langword="true"/> when the call ran; <see langword="false"/> when it was already attempted for this session.</returns>
    internal static bool TryWarmFirstShape(InferenceSession session, int numLayers, int numKvHeads, int headDim, int inputDim)
    {
        ArgumentNullException.ThrowIfNull(session);
        lock (WarmupGate)
        {
            if (WarmedSessions.TryGetValue(session, out _))
            {
                return false;
            }

            int[] pastShape = [numLayers, 1, numKvHeads, WarmupPastLength, headDim];
            int pastElements = numLayers * numKvHeads * headDim * WarmupPastLength;
            var inputs = new List<NamedOnnxValue>(4)
            {
                NamedOnnxValue.CreateFromTensor("inputs_embeds", new DenseTensor<float>(new float[inputDim], [1, 1, inputDim])),
                NamedOnnxValue.CreateFromTensor("generation_steps", new DenseTensor<long>(new long[] { WarmupPastLength - 1 }, [1])),
                NamedOnnxValue.CreateFromTensor("past_keys", new DenseTensor<float>(new float[pastElements], pastShape)),
                NamedOnnxValue.CreateFromTensor("past_values", new DenseTensor<float>(new float[pastElements], pastShape)),
            };

            WarmedSessions.Add(session, new object());
            using (session.Run(inputs))
            {
            }

            return true;
        }
    }

    /// <summary>Whether the KV cache stays in session memory between sub-steps.</summary>
    public bool IsBound => _cacheMemory is not null;

    /// <summary>Cache positions currently held for the active frame.</summary>
    public int PastLength => _pastLength;

    /// <summary>Resets KV cache state at the start of each Talker frame.</summary>
    public void ResetForFrame()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _pastKeys?.Dispose();
        _pastValues?.Dispose();
        _pastKeys = null;
        _pastValues = null;
        _pastLength = 0;
    }

    /// <summary>
    /// Runs one code-predictor sub-step and returns a span over the resulting <c>logits</c>.
    /// The returned span is valid until the next <see cref="Step"/> call.
    /// </summary>
    public ReadOnlySpan<float> Step(ReadOnlySpan<float> inputEmbeds, int seqLen, long generationStep)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _binding is null
            ? StepHost(inputEmbeds, seqLen, generationStep)
            : StepBound(inputEmbeds, seqLen, generationStep);
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _pastKeys?.Dispose();
        _pastValues?.Dispose();
        _pastKeys = null;
        _pastValues = null;
        _binding?.Dispose();
        _runOptions?.Dispose();
    }

    private ReadOnlySpan<float> StepHost(ReadOnlySpan<float> inputEmbeds, int seqLen, long generationStep)
    {
        int expectedEmbedCount = seqLen * _inputDim;
        float[] embedsArray = inputEmbeds[..expectedEmbedCount].ToArray();
        int pastElements = _elementsPerPosition * _pastLength;
        int[] pastShape = [_numLayers, 1, _numKvHeads, _pastLength, _headDim];

        // The grown cache must fit the host buffers; reject before running so a rejected
        // step neither burns a native run nor leaves _pastLength ahead of the stored data.
        int candidateLength = _pastLength + seqLen;
        int candidateElements = _elementsPerPosition * candidateLength;
        if (candidateElements > _hostKeys!.Length || candidateElements > _hostValues!.Length)
        {
            throw new InvalidOperationException(
                $"Code predictor cache grew to {candidateLength} positions, beyond the {MaxPositions}-position host capacity.");
        }

        var inputs = new List<NamedOnnxValue>(4)
        {
            NamedOnnxValue.CreateFromTensor("inputs_embeds", new DenseTensor<float>(embedsArray, [1, seqLen, _inputDim])),
            NamedOnnxValue.CreateFromTensor("generation_steps", new DenseTensor<long>(new[] { generationStep }, [1])),
            NamedOnnxValue.CreateFromTensor("past_keys", new DenseTensor<float>(_hostKeys.AsMemory(0, pastElements), pastShape)),
            NamedOnnxValue.CreateFromTensor("past_values", new DenseTensor<float>(_hostValues.AsMemory(0, pastElements), pastShape)),
        };

        using var outputs = _session.Run(inputs);
        Tensor<float> logitsTensor = outputs.First(static x => x.Name == "logits").AsTensor<float>();
        int logitsLength = checked((int)logitsTensor.Length);
        EnsureLogitsBuffer(logitsLength);
        CopyTensorInto(logitsTensor, _logitsBuffer, logitsLength);

        CopyTensorInto(outputs.First(static x => x.Name == PresentKeysName).AsTensor<float>(), _hostKeys!, candidateElements);
        CopyTensorInto(outputs.First(static x => x.Name == "present_values").AsTensor<float>(), _hostValues!, candidateElements);
        _pastLength = candidateLength;
        return _logitsBuffer.AsSpan(0, logitsLength);
    }

    private ReadOnlySpan<float> StepBound(ReadOnlySpan<float> inputEmbeds, int seqLen, long generationStep)
    {
        OrtIoBinding binding = _binding!;
        int expectedEmbedCount = seqLen * _inputDim;
        float[] embedsCopy = inputEmbeds[..expectedEmbedCount].ToArray();
        long[] genStepArray = [generationStep];
        long[] pastShape = [_numLayers, 1, _numKvHeads, _pastLength, _headDim];

        using var embedsHost = OrtValue.CreateTensorValueFromMemory(
            OrtMemoryInfo.DefaultInstance, embedsCopy.AsMemory(), [1, seqLen, _inputDim]);
        using var genStepHost = OrtValue.CreateTensorValueFromMemory(
            OrtMemoryInfo.DefaultInstance, genStepArray.AsMemory(), [1]);
        using OrtValue? emptyPastKeys = _pastKeys is null
            ? OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, _emptyCache.AsMemory(), pastShape)
            : null;
        using OrtValue? emptyPastValues = _pastValues is null
            ? OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, _emptyCache.AsMemory(), pastShape)
            : null;

        OrtValue? devEmbeds = null;
        OrtValue? devGenStep = null;
        OrtValue? devEmptyKeys = null;
        OrtValue? devEmptyValues = null;

        try
        {
            TensorRtRtx.TensorRtRtxTeardownGuard.InvokeWithOomPoisoning(_session, () =>
            {
                binding.ClearBoundInputs();
                binding.ClearBoundOutputs();

                if (_deviceInputAllocator is not null)
                {
                    devEmbeds = OrtValue.CreateAllocatedTensorValue(_deviceInputAllocator, TensorElementType.Float, [1, seqLen, _inputDim]);
                    devGenStep = OrtValue.CreateAllocatedTensorValue(_deviceInputAllocator, TensorElementType.Int64, [1]);

                    if (_pastKeys is null)
                    {
                        devEmptyKeys = OrtValue.CreateAllocatedTensorValue(_deviceInputAllocator, TensorElementType.Float, pastShape);
                        devEmptyValues = OrtValue.CreateAllocatedTensorValue(_deviceInputAllocator, TensorElementType.Float, pastShape);
                        OrtEnv.Instance().CopyTensors(
                            [embedsHost, genStepHost, emptyPastKeys!, emptyPastValues!],
                            [devEmbeds, devGenStep, devEmptyKeys, devEmptyValues],
                            default);
                    }
                    else
                    {
                        OrtEnv.Instance().CopyTensors(
                            [embedsHost, genStepHost],
                            [devEmbeds, devGenStep],
                            default);
                    }

                    binding.BindInput("inputs_embeds", devEmbeds);
                    binding.BindInput("generation_steps", devGenStep);
                    binding.BindInput("past_keys", _pastKeys ?? devEmptyKeys!);
                    binding.BindInput("past_values", _pastValues ?? devEmptyValues!);
                }
                else
                {
                    binding.BindInput("inputs_embeds", embedsHost);
                    binding.BindInput("generation_steps", genStepHost);
                    binding.BindInput("past_keys", _pastKeys ?? emptyPastKeys!);
                    binding.BindInput("past_values", _pastValues ?? emptyPastValues!);
                }

                binding.BindOutputToDevice("logits", OrtMemoryInfo.DefaultInstance);
                binding.BindOutputToDevice(PresentKeysName, _cacheMemory!);
                binding.BindOutputToDevice("present_values", _cacheMemory!);
            });

            _session.RunWithBindingRetry(_runOptions!, binding);

            OrtValue[] outputs = [.. binding.GetOutputValues()];
            try
            {
                ReadOnlySpan<float> logitsSpan = outputs[0].GetTensorDataAsSpan<float>();
                EnsureLogitsBuffer(logitsSpan.Length);
                logitsSpan.CopyTo(_logitsBuffer);

                _pastKeys?.Dispose();
                _pastValues?.Dispose();
                _pastKeys = outputs[1];
                _pastValues = outputs[2];
                outputs[1] = null!;
                outputs[2] = null!;
                _pastLength += seqLen;
                return _logitsBuffer.AsSpan(0, logitsSpan.Length);
            }
            finally
            {
                foreach (OrtValue? value in outputs)
                {
                    value?.Dispose();
                }
            }
        }
        finally
        {
            devEmbeds?.Dispose();
            devGenStep?.Dispose();
            devEmptyKeys?.Dispose();
            devEmptyValues?.Dispose();
        }
    }

    private void EnsureLogitsBuffer(int length)
    {
        if (_logitsBuffer.Length < length)
        {
            _logitsBuffer = new float[length];
        }
    }

    private static OrtMemoryInfo? FindCacheOutputMemory(InferenceSession session)
    {
        int index = -1;
        for (int i = 0; i < session.OutputNames.Count; i++)
        {
            if (session.OutputNames[i] == PresentKeysName)
            {
                index = i;
                break;
            }
        }

        if (index < 0)
        {
            return null;
        }

        IReadOnlyList<OrtMemoryInfo> memoryInfos = session.GetMemoryInfosForOutputs();
        return index < memoryInfos.Count ? memoryInfos[index] : null;
    }

    private static OrtMemoryInfo? ResolveBoundCacheMemory(InferenceSession session)
    {
        OrtMemoryInfo? info = FindCacheOutputMemory(session);
        if (info is null)
        {
            return null;
        }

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

    private static void CopyTensorInto(Tensor<float> source, float[] destination, int count)
    {
        if (source is DenseTensor<float> dense)
        {
            ReadOnlySpan<float> buffer = dense.Buffer.Span;
            if (buffer.Length >= count)
            {
                buffer[..count].CopyTo(destination);
                return;
            }
        }

        int index = 0;
        foreach (float value in source)
        {
            if (index >= count)
            {
                break;
            }

            destination[index++] = value;
        }
    }
}
