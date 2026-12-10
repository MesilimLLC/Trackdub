using Microsoft.ML.OnnxRuntime;
using Trackdub.Inference.Onnx.Qwen3Tts.Models;

namespace Trackdub.Inference.Onnx.Tests.Qwen3Tts;

public sealed class TalkerDecodeStepperTests : IDisposable
{
    // Dimensions of Fixtures/Qwen3Tts/talker-decode.onnx (see generate.py there).
    private const int Hidden = 4;
    private const int Layers = 2;
    private const int KvHeads = 1;
    private const int HeadDim = 2;
    private const int PerPosition = Layers * KvHeads * HeadDim;
    private const int Prefill = 3;
    private const int Steps = 5;

    private readonly InferenceSession _session = new(
        Path.Join(AppContext.BaseDirectory, "Fixtures", "Qwen3Tts", "talker-decode.onnx"));

    public void Dispose() => _session.Dispose();

    [Fact]
    public void CpuSession_KeepsTheCacheInSessionMemory()
    {
        using var stepper = Create(forceHostMode: false, out _, out _);

        Assert.True(stepper.IsBound);
        Assert.Equal(Prefill, TalkerDecodeStepper.HostCapacityPositions(_session, Prefill, maxNewTokens: 10));
    }

    [Fact]
    public void BoundAndHostModes_ProduceTheSameOutputs()
    {
        float[][] inputs = Inputs();
        using var bound = Create(forceHostMode: false, out _, out _);
        using var host = Create(forceHostMode: true, out _, out _);
        Assert.False(host.IsBound);

        for (int step = 0; step < Steps; step++)
        {
            (float[] boundLogits, float[] boundHidden) = Run(bound, inputs[step], step);
            (float[] hostLogits, float[] hostHidden) = Run(host, inputs[step], step);

            // ORT's reductions add in an order that depends on buffer alignment, which differs
            // between managed host buffers and ORT-allocated ones, so allow float rounding.
            AssertClose(hostLogits, boundLogits);
            AssertClose(hostHidden, boundHidden);
        }

        Assert.Equal(Prefill + Steps, bound.PastLength);
        Assert.Equal(Prefill + Steps, host.PastLength);
    }

    [Fact]
    public void EachStep_SeesThePrefillAndEveryEarlierStep()
    {
        float[][] inputs = Inputs();
        using var stepper = Create(forceHostMode: false, out float[] keys, out float[] values);
        double keySum = keys.Take(PerPosition * Prefill).Sum();
        double valueSum = values.Take(PerPosition * Prefill).Sum();

        for (int step = 0; step < Steps; step++)
        {
            (float[] logits, float[] hidden) = Run(stepper, inputs[step], step);

            for (int i = 0; i < Hidden; i++)
                Assert.Equal(inputs[step][i] + keySum, hidden[i], 4);
            for (int i = 0; i < 3; i++)
                Assert.Equal(hidden[i] + valueSum, logits[i], 4);

            keySum += inputs[step].Sum();
            valueSum += 2 * inputs[step].Sum();
        }
    }

    [Fact]
    public void HostMode_WritesTheGrownCacheIntoTheHostBuffers()
    {
        float[][] inputs = Inputs();
        using var stepper = Create(forceHostMode: true, out float[] keys, out _);

        Run(stepper, inputs[0], 0);

        // Layer 0 of the grown (layers, 1, 1, 4, 2) cache: the prefill positions, then the new one.
        int positions = Prefill + 1;
        Assert.Equal(inputs[0][0], keys[(Prefill * HeadDim) + 0]);
        Assert.Equal(inputs[0][1], keys[(Prefill * HeadDim) + 1]);
        Assert.Equal(inputs[0][2], keys[(positions * HeadDim) + (Prefill * HeadDim) + 0]);
    }

    [Fact]
    public void Dispose_IsIdempotentAndBlocksFurtherSteps()
    {
        var stepper = Create(forceHostMode: false, out _, out _);
        stepper.Dispose();
        stepper.Dispose();

        Assert.Throws<ObjectDisposedException>(() => Run(stepper, new float[Hidden], 0));
    }

    private static void AssertClose(float[] expected, float[] actual)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.Equal(expected[i], actual[i], 1e-5f);
    }

    private TalkerDecodeStepper Create(bool forceHostMode, out float[] keys, out float[] values)
    {
        var random = new Random(7);
        int capacity = PerPosition * (Prefill + Steps + 1);
        keys = new float[capacity];
        values = new float[capacity];
        for (int i = 0; i < PerPosition * Prefill; i++)
        {
            keys[i] = (float)random.NextDouble();
            values[i] = (float)random.NextDouble();
        }

        return new TalkerDecodeStepper(_session, Hidden, Layers, KvHeads, HeadDim, keys, values, Prefill, forceHostMode);
    }

    private static (float[] Logits, float[] Hidden) Run(TalkerDecodeStepper stepper, float[] input, int step)
    {
        int maskLength = Prefill + step + 1;
        var mask = new long[maskLength + 4];
        Array.Fill(mask, 1);
        return stepper.Step(input, mask, maskLength, Prefill + step);
    }

    private static float[][] Inputs()
    {
        var random = new Random(11);
        return [.. Enumerable.Range(0, Steps).Select(_ => Enumerable.Range(0, Hidden).Select(_ => (float)random.NextDouble()).ToArray())];
    }
}
