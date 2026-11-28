using System.Numerics.Tensors;
using BenchmarkDotNet.Attributes;

namespace Trackdub.Benchmarks.Micro;

// Measures the media-clip mixing loop shape from PreviewRangeRenderer: per-frame linear
// interpolation with fractional source indexing, stereo interleaved, gain applied per sample.
// When source and render sample rates match, the stepping is exactly 1 source frame per output
// frame and the interpolation coefficients are loop-invariant, but production still pays the
// full per-frame cost. The single-pass contiguous stereo AXPY below measures the frac == 0
// upper bound (no deinterleaving needed); a general non-zero fractional offset requires two
// contiguous AXPY passes over offset views.
[BenchmarkCategory("Audio")]
[MemoryDiagnoser]
public class MediaMixingBenchmarks
{
    private const int FrameCount = 480_000; // 10 seconds at 48 kHz, stereo.
    private const float Gain = 0.8f;

    private float[] _source = [];
    private float[] _output = [];

    [GlobalSetup]
    public void Setup()
    {
        var random = new Random(42);
        _source = new float[FrameCount * 2];
        for (int i = 0; i < _source.Length; i++)
        {
            _source[i] = (float)((random.NextDouble() * 2.0) - 1.0) * 0.5f;
        }

        _output = new float[FrameCount * 2];
    }

    [Benchmark(Baseline = true)]
    public float[] MixProductionSameRate() => MixProduction(1.0);

    [Benchmark]
    public float[] MixProductionResampled441() => MixProduction(44100.0 / 48000.0);

    [Benchmark]
    public float[] MixSameRateTensorPrimitives()
    {
        Array.Clear(_output);
        TensorPrimitives.MultiplyAdd(_source, Gain, _output, _output);
        return _output;
    }

    private float[] MixProduction(double step)
    {
        Array.Clear(_output);
        int lastSourceFrame = FrameCount - 1;
        for (int frame = 0; frame < FrameCount; frame++)
        {
            double sourceFrame = frame * step;
            int index = Math.Clamp((int)Math.Floor(sourceFrame), 0, lastSourceFrame);
            int nextIndex = Math.Min(lastSourceFrame, index + 1);
            float fraction = (float)(sourceFrame - index);
            int outputIndex = frame * 2;
            float firstL = _source[index * 2];
            float firstR = _source[(index * 2) + 1];
            float nextL = _source[nextIndex * 2];
            float nextR = _source[(nextIndex * 2) + 1];
            _output[outputIndex] += (firstL + ((nextL - firstL) * fraction)) * Gain;
            _output[outputIndex + 1] += (firstR + ((nextR - firstR) * fraction)) * Gain;
        }

        return _output;
    }
}
