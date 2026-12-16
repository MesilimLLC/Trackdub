using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Contracts.Diagnostics;

namespace Trackdub.Inference.Onnx.Qwen3Tts.Models;

/// <summary>
/// Loads and runs the vocoder ONNX model.
/// Converts discrete audio codes (16 RVQ codebooks) to PCM waveform at 24 kHz.
/// Input shape: (1, 16, T) int64 — Output shape: (1, 1, T*1920) float32.
/// </summary>
internal sealed class Vocoder : IDisposable
{
    private InferenceSession? _session;
    private string? _inputName;
    private readonly string _modelPath;
    private readonly Func<SessionOptions> _sessionOptionsFactory;
    private readonly QwenPooledSession? _pooledSession;

    public int SampleRate => 24000;

    /// <summary>Number of PCM samples per code frame (24000 Hz / 12.5 Hz = 1920).</summary>
    public const int SamplesPerFrame = 1920;

    /// <summary>
    /// Creates a vocoder wrapper. Session is loaded lazily on first Decode call.
    /// </summary>
    /// <param name="modelPath">Path to the vocoder ONNX model.</param>
    /// <param name="sessionOptionsFactory">Optional factory for ONNX Runtime session options (e.g., for GPU acceleration).</param>
    public Vocoder(string modelPath, Func<SessionOptions>? sessionOptionsFactory = null)
        : this(modelPath, sessionOptionsFactory, pooledSession: null)
    {
    }

    internal Vocoder(string modelPath, Func<SessionOptions>? sessionOptionsFactory, QwenPooledSession? pooledSession)
    {
        _modelPath = modelPath;
        _sessionOptionsFactory = sessionOptionsFactory ?? CreateDefaultOptions;
        _pooledSession = pooledSession;
    }

    private static SessionOptions CreateDefaultOptions() => new()
    {
        GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL
    };

    private InferenceSession GetDirectSession()
    {
        if (_session is null)
        {
            // SEC-3: File size pre-check to prevent out-of-memory attacks
            // Raised to 8 GB for consistency with LanguageModel.cs (1.7B model support)
            var fileInfo = new FileInfo(_modelPath);
            const long maxOnnxSize = 8_000_000_000; // 8 GB
            if (fileInfo.Length > maxOnnxSize)
                throw new InvalidOperationException($"ONNX file too large ({fileInfo.Length / 1e9:F2} GB). Maximum allowed: {maxOnnxSize / 1e9:F2} GB.");

            _session = new InferenceSession(_modelPath, _sessionOptionsFactory());
            _inputName = _session.InputMetadata.Keys.FirstOrDefault() ?? "codes";
        }
        return _session;
    }

    /// <summary>Code frames decoded per vocoder run, as in the upstream Qwen3-TTS tokenizer's chunked decode.</summary>
    internal const int DecodeChunkFrames = 300;

    /// <summary>Earlier code frames fed ahead of each chunk so it starts from the same decoder state; their samples are dropped.</summary>
    internal const int DecodeLeftContextFrames = 25;

    /// <summary>
    /// Decode audio codes to waveform.
    /// </summary>
    /// <remarks>
    /// Long takes are decoded in chunks of <see cref="DecodeChunkFrames"/> frames with
    /// <see cref="DecodeLeftContextFrames"/> frames of left context, so the decoder's
    /// activation memory stays bounded however long the take is. A single run over a long
    /// take can ask the GPU arena for close to 1 GB in one allocation.
    /// </remarks>
    /// <param name="codes">Audio codes of shape (1, 16, T) where T is the number of timesteps.</param>
    /// <returns>PCM waveform samples at 24 kHz, values in [-1, 1].</returns>
    public float[] Decode(long[,,] codes)
    {
        ArgumentNullException.ThrowIfNull(codes);

        // Call-scoped pooled lease: the gate is held for this decode only, never for the
        // engine lifetime; residency still comes from the pin.
        using var pooledLease = _pooledSession?.AcquireAsync(CancellationToken.None).GetAwaiter().GetResult();
        InferenceSession session = pooledLease?.Session ?? GetDirectSession();
        _inputName ??= session.InputMetadata.Keys.FirstOrDefault() ?? "codes";

        return DecodeInChunks(codes, window => DecodeWindow(session, window));
    }

    /// <summary>
    /// Decodes <paramref name="codes"/> window by window and joins the results, dropping the
    /// samples of each window's left context.
    /// </summary>
    internal static float[] DecodeInChunks(
        long[,,] codes,
        Func<long[,,], float[]> decodeWindow,
        int chunkFrames = DecodeChunkFrames,
        int leftContextFrames = DecodeLeftContextFrames)
    {
        ArgumentNullException.ThrowIfNull(codes);
        ArgumentNullException.ThrowIfNull(decodeWindow);
        ArgumentOutOfRangeException.ThrowIfLessThan(chunkFrames, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(leftContextFrames);

        int timesteps = codes.GetLength(2);
        if (timesteps == 0)
        {
            throw new ArgumentException("Codes must contain at least one frame.", nameof(codes));
        }

        if (timesteps <= chunkFrames)
        {
            return decodeWindow(codes);
        }

        var waveform = new float[checked(timesteps * SamplesPerFrame)];
        int written = 0;
        for (int start = 0; start < timesteps; start += chunkFrames)
        {
            int end = Math.Min(start + chunkFrames, timesteps);
            int context = start - leftContextFrames > 0 ? leftContextFrames : start;
            float[] windowSamples = decodeWindow(SliceFrames(codes, start - context, end));

            int skip = context * SamplesPerFrame;
            int keep = (end - start) * SamplesPerFrame;
            if (windowSamples.Length != skip + keep)
            {
                throw new InvalidOperationException(
                    $"Vocoder chunk output mismatch: expected {skip + keep} samples, got {windowSamples.Length}.");
            }

            Array.Copy(windowSamples, skip, waveform, written, keep);
            written += keep;
        }

        return waveform;
    }

    private static long[,,] SliceFrames(long[,,] codes, int start, int end)
    {
        int batch = codes.GetLength(0);
        int quantizers = codes.GetLength(1);
        var slice = new long[batch, quantizers, end - start];
        for (int b = 0; b < batch; b++)
            for (int q = 0; q < quantizers; q++)
                for (int t = start; t < end; t++)
                    slice[b, q, t - start] = codes[b, q, t];
        return slice;
    }

    private float[] DecodeWindow(InferenceSession session, long[,,] codes)
    {
        int batch = codes.GetLength(0);      // 1
        int quantizers = codes.GetLength(1);  // 16
        int timesteps = codes.GetLength(2);   // T

        // Flatten 3D array into DenseTensor (row-major)
        var tensor = new DenseTensor<long>(new[] { batch, quantizers, timesteps });
        for (int b = 0; b < batch; b++)
            for (int q = 0; q < quantizers; q++)
                for (int t = 0; t < timesteps; t++)
                    tensor[b, q, t] = codes[b, q, t];

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(_inputName ?? "codes", tensor)
        };

        using var results = session.Run(inputs);
        ColdStartCapture.MarkInferenceCompleted("qwen3-tts:vocoder");

        // Extract waveform from first output tensor
        var outputTensor = results.First().AsTensor<float>();

        // Validate output size matches expected upsample factor (12 Hz codes → 24 kHz PCM = 1920×)
        int expectedSamples = timesteps * SamplesPerFrame;
        if (outputTensor.Length != expectedSamples)
        {
            throw new InvalidOperationException(
                $"Vocoder output mismatch: expected {expectedSamples} samples " +
                $"({timesteps} frames × {SamplesPerFrame}), got {outputTensor.Length}. " +
                $"The vocoder ONNX model may have been exported with a fixed time dimension. " +
                $"Re-export with dynamic_axes on the timesteps dimension.");
        }

        // Copy tensor values to a flat array
        var waveform = new float[outputTensor.Length];
        int i = 0;
        foreach (var sample in outputTensor)
            waveform[i++] = sample;

        return waveform;
    }

    public void Dispose()
    {
        _session?.Dispose();
        _pooledSession?.Dispose();
    }
}
