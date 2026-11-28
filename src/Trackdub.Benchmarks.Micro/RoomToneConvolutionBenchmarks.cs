using System.Numerics.Tensors;
using BenchmarkDotNet.Attributes;

namespace Trackdub.Benchmarks.Micro;

// Isolates the room-tone convolution cost shapes at production scale: one second of
// 48 kHz mono input against a 1024-tap impulse response, the maximum the convolver uses.
// The former production kernel relied on JIT auto-vectorization of the scatter-accumulate
// inner loop; current production and the candidate use TensorPrimitives.MultiplyAdd per IR tap.
[BenchmarkCategory("Audio")]
[MemoryDiagnoser]
public class RoomToneConvolutionBenchmarks
{
    private const int InputLength = 48_000;
    private const int IrLength = 1024;

    private float[] _input = [];
    private float[] _irNormalized = [];

    [GlobalSetup]
    public void Setup()
    {
        var random = new Random(42);
        _input = new float[InputLength];
        _irNormalized = new float[IrLength];
        for (int i = 0; i < InputLength; i++)
        {
            _input[i] = (float)((random.NextDouble() * 2.0) - 1.0) * 0.5f;
        }

        for (int i = 0; i < IrLength; i++)
        {
            _irNormalized[i] = (float)((random.NextDouble() * 2.0) - 1.0) * 0.001f;
        }
    }

    [Benchmark(Baseline = true)]
    public float[] ConvolveProduction()
    {
        float[] convolved = new float[_input.Length];
        for (int j = 0; j < _irNormalized.Length; j++)
        {
            float irCoeff = _irNormalized[j];
            int limit = _input.Length - j;
            for (int k = 0; k < limit; k++)
            {
                convolved[k + j] += irCoeff * _input[k];
            }
        }

        return convolved;
    }

    [Benchmark]
    public float[] ConvolveTensorPrimitives()
    {
        float[] convolved = new float[_input.Length];
        for (int j = 0; j < _irNormalized.Length; j++)
        {
            int limit = _input.Length - j;
            TensorPrimitives.MultiplyAdd(
                _input.AsSpan(0, limit),
                _irNormalized[j],
                convolved.AsSpan(j, limit),
                convolved.AsSpan(j, limit));
        }

        return convolved;
    }
}
