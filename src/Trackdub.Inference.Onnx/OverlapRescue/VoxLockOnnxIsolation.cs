using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Onnx.OverlapRescue;

/// <summary>Offline rendition of the pinned VoxLock streaming graph, with a new state for each enrollment.</summary>
internal static class VoxLockOnnxIsolation
{
    internal const int SampleRate = 16000;
    internal const int EnrollmentSamples = 48000;
    private const int Hop = 128;
    private const int Fft = 512;
    private const int Pad = 256;
    private const int FramesPerRun = 100;
    private const float Gain = -0.5f;
    private static readonly float[] WindowPower = Enumerable.Range(0, Fft).Select(static index =>
    {
        float window = (float)(0.5d - (0.5d * Math.Cos(2d * Math.PI * index / Fft)));
        return window * window;
    }).ToArray();

    public static float[] Isolate(OnnxExecutionSessionFactory.SingleSessionLease enrollment,
        OnnxExecutionSessionFactory.SingleSessionLease chunk, float[] samples, float[] reference, CancellationToken cancellationToken)
    {
        if (reference.Length != EnrollmentSamples || samples.Length <= Pad ||
            reference.Any(static sample => !float.IsFinite(sample)) || samples.Any(static sample => !float.IsFinite(sample)))
        {
            throw new ArgumentException("VoxLock requires finite input and an exact three-second enrollment.");
        }

        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> embedding = enrollment.Session.RunWithRetry(
            [NamedOnnxValue.CreateFromTensor("enroll", new DenseTensor<float>(reference, [1, EnrollmentSamples]))],
            cancellationToken: cancellationToken);
        float[] enroll = ReadTensor(embedding, "enroll_n", [257, 376]);
        float[] key = ReadTensor(embedding, "k", [32, 2, 64, 298]);
        float[] value = ReadTensor(embedding, "v", [32, 2, 298, 64]);
        float[] h = new float[6 * 32 * 256];
        float[] c = new float[h.Length];

        // Centered STFT, reflect at both original boundaries. The entire region is available;
        // offline overlap-add is algebraically equivalent to streaming finalization.
        float[] padded = ReflectPad(samples);
        int frames = 1 + ((padded.Length - Fft) / Hop);
        float[] accumulated = new float[padded.Length];
        float[] envelope = new float[padded.Length];
        int framesBeforeFlush = 1 + ((samples.Length + Pad - Fft) / Hop);
        for (int firstFrame = 0; firstFrame < frames;)
        {
            cancellationToken.ThrowIfCancellationRequested();
            // Preserve the upstream push/flush batch boundary. Dynamic INT8 quantization
            // can depend on the exact segment length, even with identical STFT frames.
            int boundary = firstFrame < framesBeforeFlush ? framesBeforeFlush : frames;
            int count = Math.Min(FramesPerRun, boundary - firstFrame);
            int length = ((count - 1) * Hop) + Fft;
            float[] segment = padded.AsSpan(firstFrame * Hop, length).ToArray();
            var inputs = new List<NamedOnnxValue>
            {
                NamedOnnxValue.CreateFromTensor("wav", new DenseTensor<float>(segment, [1, length])),
                NamedOnnxValue.CreateFromTensor("enroll_n", new DenseTensor<float>(enroll, [257, 376])),
                NamedOnnxValue.CreateFromTensor("k", new DenseTensor<float>(key, [32, 2, 64, 298])),
                NamedOnnxValue.CreateFromTensor("v", new DenseTensor<float>(value, [32, 2, 298, 64])),
                NamedOnnxValue.CreateFromTensor("h", new DenseTensor<float>(h, [6, 32, 256])),
                NamedOnnxValue.CreateFromTensor("c", new DenseTensor<float>(c, [6, 32, 256]))
            };
            using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> result =
                chunk.Session.RunWithRetry(inputs, cancellationToken: cancellationToken);
            float[] output = ReadTensor(result, "frames", [1, count, Fft]);
            h = ReadTensor(result, "h_out", [6, 32, 256]);
            c = ReadTensor(result, "c_out", [6, 32, 256]);
            for (int frame = 0; frame < count; frame++)
            {
                int offset = (firstFrame + frame) * Hop;
                for (int i = 0; i < Fft; i++)
                {
                    accumulated[offset + i] += output[(frame * Fft) + i];
                    envelope[offset + i] += WindowPower[i];
                }
            }
            firstFrame += count;
        }

        float[] restored = new float[samples.Length];
        for (int i = 0; i < restored.Length; i++)
        {
            int paddedIndex = i + Pad;
            restored[i] = (accumulated[paddedIndex] / (envelope[paddedIndex] > 1e-11f ? envelope[paddedIndex] : 1f)) * Gain;
            if (!float.IsFinite(restored[i]))
            {
                throw new InvalidOperationException("VoxLock emitted non-finite restored audio.");
            }
        }

        return restored;
    }

    internal static float[] ReflectPad(float[] samples)
    {
        if (samples.Length <= Pad)
        {
            throw new ArgumentException("The region must exceed 256 samples.", nameof(samples));
        }

        var result = new float[samples.Length + (2 * Pad)];
        for (int i = 0; i < Pad; i++)
        {
            result[i] = samples[Pad - i];
            result[Pad + samples.Length + i] = samples[samples.Length - 2 - i];
        }

        samples.CopyTo(result, Pad);
        return result;
    }

    private static float[] ReadTensor(IDisposableReadOnlyCollection<DisposableNamedOnnxValue> values,
        string name, int[] shape)
    {
        Tensor<float> tensor = values.Single(value => string.Equals(value.Name, name, StringComparison.Ordinal)).AsTensor<float>();
        if (!tensor.Dimensions.SequenceEqual(shape))
        {
            throw new InvalidOperationException($"VoxLock tensor {name} has an unexpected shape.");
        }

        float[] data = tensor.ToArray();
        if (data.Any(static sample => !float.IsFinite(sample)))
        {
            throw new InvalidOperationException($"VoxLock tensor {name} contains non-finite values.");
        }

        return data;
    }
}
