using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Onnx.Qwen3Tts.Models;

/// <summary>
/// Runs the Qwen3-TTS talker decode graph one step at a time and owns its growing KV cache
/// (<c>past_keys</c>/<c>past_values</c> in, <c>present_keys</c>/<c>present_values</c> out, each
/// shaped (layers, 1, kv_heads, positions, head_dim)).
/// </summary>
/// <remarks>
/// <para>
/// <b>Bound mode</b> (sessions whose cache outputs land in CPU or CUDA memory): the
/// <c>present_*</c> outputs are bound with <see cref="OrtIoBinding"/> to the memory the session
/// reports for them and passed straight back as the next step's <c>past_*</c>. On CUDA the cache
/// stays on the GPU; only the small logits and hidden-state outputs are copied to the host. The
/// previous path uploaded the whole cache and copied it back every step (about 0.5 MB per
/// position per step for the 1.7B talker).
/// </para>
/// <para>
/// <b>Host mode</b> (any other provider): the cache is copied into host buffers after every step
/// and passed back from there, as before.
/// </para>
/// </remarks>
internal sealed class TalkerDecodeStepper : IDisposable
{
    private const string PresentKeysName = "present_keys";

    private readonly InferenceSession _session;
    private readonly int _hiddenSize;
    private readonly int _numLayers;
    private readonly int _numKvHeads;
    private readonly int _headDim;
    private readonly int _elementsPerPosition;
    private readonly float[] _hostKeys;
    private readonly float[] _hostValues;
    private readonly OrtMemoryInfo? _cacheMemory;
    private readonly OrtAllocator? _deviceInputAllocator;
    private readonly OrtIoBinding? _binding;
    private readonly RunOptions? _runOptions;
    private OrtValue? _pastKeys;
    private OrtValue? _pastValues;
    private int _pastLength;
    private bool _disposed;

    /// <param name="session">Talker decode session.</param>
    /// <param name="hostKeys">Prefill keys, stacked by layer. In host mode it also receives every later step, so it must hold <see cref="HostCapacityPositions"/> positions.</param>
    /// <param name="hostValues">Prefill values, laid out like <paramref name="hostKeys"/>.</param>
    /// <param name="prefillLength">Positions already in the host buffers.</param>
    /// <param name="forceHostMode">Use host mode even when bound mode is possible (tests).</param>
    public TalkerDecodeStepper(
        InferenceSession session,
        int hiddenSize,
        int numLayers,
        int numKvHeads,
        int headDim,
        float[] hostKeys,
        float[] hostValues,
        int prefillLength,
        bool forceHostMode = false)
    {
        _session = session;
        _hiddenSize = hiddenSize;
        _numLayers = numLayers;
        _numKvHeads = numKvHeads;
        _headDim = headDim;
        _elementsPerPosition = numLayers * numKvHeads * headDim;
        _hostKeys = hostKeys;
        _hostValues = hostValues;
        _pastLength = prefillLength;

        _cacheMemory = forceHostMode ? null : ResolveBoundCacheMemory(session);
        if (_cacheMemory is not null)
        {
            _deviceInputAllocator = ResolveDeviceInputAllocator(session);
            _binding = session.CreateIoBinding();
            _runOptions = new RunOptions();
        }
    }

    /// <summary>Whether the cache stays in session memory between steps.</summary>
    public bool IsBound => _cacheMemory is not null;

    /// <summary>Cache positions currently held.</summary>
    public int PastLength => _pastLength;

    /// <summary>
    /// Host buffer size, in positions, that <see cref="TalkerDecodeStepper"/> needs for a session:
    /// only the prefill in bound mode, the whole generation in host mode.
    /// </summary>
    public static int HostCapacityPositions(InferenceSession session, int prefillLength, int maxNewTokens) =>
        ResolveBoundCacheMemory(session) is null ? prefillLength + maxNewTokens + 1 : prefillLength;

    /// <summary>
    /// Runs one decode step for <paramref name="inputsEmbeds"/> (length hidden size) at
    /// <paramref name="position"/> with the first <paramref name="maskLength"/> entries of
    /// <paramref name="attentionMask"/>, and returns copies of the logits and hidden states.
    /// </summary>
    public (float[] Logits, float[] HiddenStates) Step(float[] inputsEmbeds, long[] attentionMask, int maskLength, long position)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        return _binding is null
            ? StepHost(inputsEmbeds, attentionMask, maskLength, position)
            : StepBound(inputsEmbeds, attentionMask, maskLength, position);
    }

    public void Dispose()
    {
        if (_disposed)
            return;

        _disposed = true;
        _pastKeys?.Dispose();
        _pastValues?.Dispose();
        _binding?.Dispose();
        _runOptions?.Dispose();
    }

    private (float[] Logits, float[] HiddenStates) StepHost(float[] inputsEmbeds, long[] attentionMask, int maskLength, long position)
    {
        int pastElements = _elementsPerPosition * _pastLength;
        int[] pastShape = [_numLayers, 1, _numKvHeads, _pastLength, _headDim];
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("inputs_embeds", new DenseTensor<float>(inputsEmbeds.AsMemory(0, _hiddenSize), [1, 1, _hiddenSize])),
            NamedOnnxValue.CreateFromTensor("attention_mask", new DenseTensor<long>(attentionMask.AsMemory(0, maskLength), [1, maskLength])),
            NamedOnnxValue.CreateFromTensor("position_ids", new DenseTensor<long>(new[] { position, position, position }, [3, 1, 1])),
            NamedOnnxValue.CreateFromTensor("past_keys", new DenseTensor<float>(_hostKeys.AsMemory(0, pastElements), pastShape)),
            NamedOnnxValue.CreateFromTensor("past_values", new DenseTensor<float>(_hostValues.AsMemory(0, pastElements), pastShape)),
        };

        using var outputs = _session.Run(inputs);
        float[] logits = outputs.First(x => x.Name == "logits").AsEnumerable<float>().ToArray();
        float[] hiddenStates = outputs.First(x => x.Name == "hidden_states").AsEnumerable<float>().ToArray();

        // The cache only gains positions, so the grown cache is copied over the reserved buffer.
        int presentElements = _elementsPerPosition * (_pastLength + 1);
        CopyTensorInto(outputs.First(x => x.Name == PresentKeysName).AsTensor<float>(), _hostKeys, presentElements);
        CopyTensorInto(outputs.First(x => x.Name == "present_values").AsTensor<float>(), _hostValues, presentElements);
        _pastLength++;
        return (logits, hiddenStates);
    }

    private (float[] Logits, float[] HiddenStates) StepBound(float[] inputsEmbeds, long[] attentionMask, int maskLength, long position)
    {
        OrtIoBinding binding = _binding!;
        long[] pastShape = [_numLayers, 1, _numKvHeads, _pastLength, _headDim];
        using var embeds = OrtValue.CreateTensorValueFromMemory(
            OrtMemoryInfo.DefaultInstance, inputsEmbeds.AsMemory(0, _hiddenSize), [1, 1, _hiddenSize]);
        using var mask = OrtValue.CreateTensorValueFromMemory(
            OrtMemoryInfo.DefaultInstance, attentionMask.AsMemory(0, maskLength), [1, maskLength]);
        using var positions = OrtValue.CreateTensorValueFromMemory(
            OrtMemoryInfo.DefaultInstance, new long[] { position, position, position }.AsMemory(), [3, 1, 1]);

        // The first step reads the prefill cache from the host buffers; later steps reuse the
        // previous step's outputs where the session left them.
        int pastElements = _elementsPerPosition * _pastLength;
        using OrtValue? prefillKeys = _pastKeys is null
            ? OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, _hostKeys.AsMemory(0, pastElements), pastShape)
            : null;
        using OrtValue? prefillValues = _pastValues is null
            ? OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, _hostValues.AsMemory(0, pastElements), pastShape)
            : null;

        binding.ClearBoundInputs();
        binding.ClearBoundOutputs();

        OrtValue? devEmbeds = null;
        OrtValue? devMask = null;
        OrtValue? devPositions = null;
        OrtValue? devPrefillKeys = null;
        OrtValue? devPrefillValues = null;

        try
        {
            TensorRtRtx.TensorRtRtxTeardownGuard.InvokeWithOomPoisoning(_session, () =>
            {
                if (_deviceInputAllocator is not null)
                {
                    devEmbeds = OrtValue.CreateAllocatedTensorValue(_deviceInputAllocator, TensorElementType.Float, [1, 1, _hiddenSize]);
                    devMask = OrtValue.CreateAllocatedTensorValue(_deviceInputAllocator, TensorElementType.Int64, [1, maskLength]);
                    devPositions = OrtValue.CreateAllocatedTensorValue(_deviceInputAllocator, TensorElementType.Int64, [3, 1, 1]);

                    if (_pastKeys is null)
                    {
                        devPrefillKeys = OrtValue.CreateAllocatedTensorValue(_deviceInputAllocator, TensorElementType.Float, pastShape);
                        devPrefillValues = OrtValue.CreateAllocatedTensorValue(_deviceInputAllocator, TensorElementType.Float, pastShape);
                        OrtEnv.Instance().CopyTensors(
                            [embeds, mask, positions, prefillKeys!, prefillValues!],
                            [devEmbeds, devMask, devPositions, devPrefillKeys, devPrefillValues],
                            default);
                    }
                    else
                    {
                        OrtEnv.Instance().CopyTensors(
                            [embeds, mask, positions],
                            [devEmbeds, devMask, devPositions],
                            default);
                    }

                    binding.BindInput("inputs_embeds", devEmbeds);
                    binding.BindInput("attention_mask", devMask);
                    binding.BindInput("position_ids", devPositions);
                    binding.BindInput("past_keys", _pastKeys ?? devPrefillKeys!);
                    binding.BindInput("past_values", _pastValues ?? devPrefillValues!);
                }
                else
                {
                    binding.BindInput("inputs_embeds", embeds);
                    binding.BindInput("attention_mask", mask);
                    binding.BindInput("position_ids", positions);
                    binding.BindInput("past_keys", _pastKeys ?? prefillKeys!);
                    binding.BindInput("past_values", _pastValues ?? prefillValues!);
                }

                // GetOutputValues returns values in this binding order.
                binding.BindOutputToDevice("logits", OrtMemoryInfo.DefaultInstance);
                binding.BindOutputToDevice("hidden_states", OrtMemoryInfo.DefaultInstance);
                binding.BindOutputToDevice(PresentKeysName, _cacheMemory!);
                binding.BindOutputToDevice("present_values", _cacheMemory!);
            });

            _session.RunWithBindingRetry(_runOptions!, binding);

            OrtValue[] outputs = [.. binding.GetOutputValues()];
            try
            {
                float[] logits = outputs[0].GetTensorDataAsSpan<float>().ToArray();
                float[] hiddenStates = outputs[1].GetTensorDataAsSpan<float>().ToArray();

                _pastKeys?.Dispose();
                _pastValues?.Dispose();
                _pastKeys = outputs[2];
                _pastValues = outputs[3];
                outputs[2] = null!;
                outputs[3] = null!;
                _pastLength++;
                return (logits, hiddenStates);
            }
            finally
            {
                foreach (OrtValue? value in outputs)
                    value?.Dispose();
            }
        }
        finally
        {
            // ORT keeps its own references to bound OrtValues, so clearing the bindings
            // releases this step's inputs — including the one-shot prefill device tensors —
            // before the next frame's code-predictor steps instead of at the next StepBound.
            // The extracted present_* values keep the active cache alive on their own.
            binding.ClearBoundInputs();
            binding.ClearBoundOutputs();
            devEmbeds?.Dispose();
            devMask?.Dispose();
            devPositions?.Dispose();
            devPrefillKeys?.Dispose();
            devPrefillValues?.Dispose();
        }
    }

    /// <summary>
    /// The memory the session puts <c>present_keys</c> in, when bound mode supports it (CPU,
    /// CUDA, or any device memory with a registered shared allocator such as TensorRT-RTX);
    /// otherwise <see langword="null"/>.
    /// </summary>
    private static OrtMemoryInfo? ResolveBoundCacheMemory(InferenceSession session)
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
            return null;

        IReadOnlyList<OrtMemoryInfo> memoryInfos = session.GetMemoryInfosForOutputs();
        if (index >= memoryInfos.Count)
            return null;

        OrtMemoryInfo info = memoryInfos[index];
        if (info.Name is "Cpu" or "Cuda")
            return info;

        if (info.Equals(OrtMemoryInfo.DefaultInstance))
            return null;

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
                break;

            destination[index++] = value;
        }
    }
}
