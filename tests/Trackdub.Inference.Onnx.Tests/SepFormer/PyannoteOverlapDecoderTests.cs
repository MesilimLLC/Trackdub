using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using Trackdub.Inference.Onnx.SepFormer;

namespace Trackdub.Inference.Onnx.Tests.SepFormer;

public sealed class PyannoteOverlapDecoderTests
{
    [Fact]
    public void ThirdSingleSpeakerIsNotOverlap()
    {
        Assert.Equal(0f, PyannoteOverlapDecoder.OverlapPosterior(Class(3)));
    }

    [Theory]
    [InlineData(4)]
    [InlineData(5)]
    [InlineData(6)]
    public void EveryPairClassIsOverlap(int index)
    {
        Assert.Equal(1f, PyannoteOverlapDecoder.OverlapPosterior(Class(index)));
    }

    [Fact]
    public void SumsAllPairClassPosteriorsBeforeThresholding()
    {
        float[] log = new[] { .10f, .10f, .10f, .10f, .25f, .20f, .15f }.Select(static value => MathF.Log(value)).ToArray();
        Assert.Equal(.60f, PyannoteOverlapDecoder.OverlapPosterior(log), 5);
    }

    [Fact]
    public void UsesVerifiedHalfOpenFrameCentersWithoutInventingEdgeCoverage()
    {
        float[] log = Window(0, 4, 5, 3, 6);
        var evidence = new List<ConcurrentSpeechFrame>();
        var spans = PyannoteOverlapDecoder.DecodeWindow(log, 589, 100, 160000, 160000, .5f, evidence);
        Assert.Equal(new[] { (730, 1270), (1540, 1810) }, spans);
        Assert.Equal((460, 730), (evidence[0].StartSample, evidence[0].EndSample));
        Assert.Equal(159490, evidence[^1].EndSample);
    }

    [Fact]
    public void ClipsPositivePaddedTailAndDoesNotExtendAcrossUnobservedEdge()
    {
        float[] log = Window(4, 5);
        Assert.Equal(new[] { (360, 700) }, PyannoteOverlapDecoder.DecodeWindow(log, 589, 0, 160000, 700, .5f));
        Assert.Empty(PyannoteOverlapDecoder.DecodeWindow(log, 589, 0, 160000, 360, .5f));
        float[] allPositive = Enumerable.Repeat(Class(4), 589).SelectMany(static scores => scores).ToArray();
        Assert.Equal(new[] { (360, 159390) }, PyannoteOverlapDecoder.DecodeWindow(allPositive, 589, 0, 160000, 160000, .5f));
    }

    [Fact]
    public void RejectsUnverifiedFrameCountAndWindowLengthEvenWithSevenClasses()
    {
        Assert.Throws<ArgumentException>(() => PyannoteOverlapDecoder.DecodeWindow(Window(4), 589, 0, 159999, 159999, .5f));
        Assert.Throws<ArgumentException>(() => PyannoteOverlapDecoder.DecodeWindow(Class(4), 1, 0, 160000, 160000, .5f));
    }

    [Fact]
    public void OverlappingInputsProduceContiguousNonDuplicatedCellsAtWindowSeam()
    {
        float[] allPositive = Enumerable.Repeat(Class(4), 589).SelectMany(static scores => scores).ToArray();
        var evidence = new List<ConcurrentSpeechFrame>();
        var first = PyannoteOverlapDecoder.DecodeWindow(allPositive, 589, 0, 160000, 160000, .5f, evidence);
        var second = PyannoteOverlapDecoder.DecodeWindow(allPositive, 589, PyannoteOverlapDecoder.WindowAdvanceSamples,
            160000, 1270, .5f, evidence);
        Assert.Equal((360, 159390), Assert.Single(first));
        Assert.Equal((159390, 160300), Assert.Single(second));
        Assert.All(evidence.Zip(evidence.Skip(1)), pair =>
            Assert.Equal(pair.First.EndSample, pair.Second.StartSample));
        Assert.Equal(new[] { (0, 360) }, ConcurrentSpeechDetector.FindUnscoredRanges(evidence, 160300));
    }

    [Fact]
    public void RejectsUnverifiedGraphDigest()
    {
        PyannoteOverlapDecoder.EnsurePinnedGraph("52e073b4b6ae20b55c7cfd59c73be3388e62115c49c27d3e2257c1c0601f7143");
        Assert.Throws<InvalidOperationException>(() => PyannoteOverlapDecoder.EnsurePinnedGraph(null));
        Assert.Throws<InvalidOperationException>(() => PyannoteOverlapDecoder.EnsurePinnedGraph(new string('0', 64)));
    }

    private static float[] Window(params int[] classes) =>
        Enumerable.Range(0, 589).SelectMany(index => Class(index < classes.Length ? classes[index] : 0)).ToArray();

    [Fact]
    public void RejectsIncompatibleScoresRatherThanSilentlySkippingRescue()
    {
        Assert.Throws<InvalidOperationException>(() => PyannoteOverlapDecoder.OverlapPosterior(new float[7]));
        Assert.Throws<InvalidOperationException>(() => PyannoteOverlapDecoder.OverlapPosterior(new float[4]));
        float[] invalid = Class(4);
        invalid[0] = float.NaN;
        Assert.Throws<InvalidOperationException>(() => PyannoteOverlapDecoder.OverlapPosterior(invalid));
        float[] positive = Class(4);
        positive[4] = .005f;
        Assert.Throws<InvalidOperationException>(() => PyannoteOverlapDecoder.OverlapPosterior(positive));
        Assert.Throws<ArgumentException>(() => PyannoteOverlapDecoder.DecodeWindow(Class(4), 2, 0, 10, 10, .5f));
    }

    [Fact]
    public void PinnedModelProducesValidLogPosteriorsAndRecoversKnownPlacementControl()
    {
        string? model = Environment.GetEnvironmentVariable("TRACKDUB_TEST_OSD_MODEL");
        string? control = Environment.GetEnvironmentVariable("TRACKDUB_TEST_OSD_CONTROL_F32");
        Assert.SkipUnless(File.Exists(model) && File.Exists(control), "Opt-in pinned OSD graph and 10-second float32 control required.");
        using FileStream modelStream = File.OpenRead(model!);
        Assert.Equal("52e073b4b6ae20b55c7cfd59c73be3388e62115c49c27d3e2257c1c0601f7143", Convert.ToHexString(SHA256.HashData(modelStream)), ignoreCase: true);
        using var options = new SessionOptions { IntraOpNumThreads = 2 };
        using var session = new InferenceSession(model!, options);
        float[] audio = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(control!)).ToArray();
        Assert.Equal(160000, audio.Length);
        using var result = session.Run([NamedOnnxValue.CreateFromTensor("waveform", new DenseTensor<float>(audio, [1, audio.Length]))]);
        Tensor<float> tensor = result.Single(o => o.Name == "segmentation").AsTensor<float>();
        Assert.Equal(new[] { 1, 589, 7 }, tensor.Dimensions.ToArray());
        var spans = PyannoteOverlapDecoder.DecodeWindow(tensor.ToArray(), 589, 0, audio.Length, audio.Length, .5f);
        Assert.NotEmpty(spans);
        Assert.All(spans, span => Assert.True(span.End > span.Start && span.End <= audio.Length));
        using var silence = session.Run([NamedOnnxValue.CreateFromTensor("waveform", new DenseTensor<float>(new float[audio.Length], [1, audio.Length]))]);
        Assert.Empty(PyannoteOverlapDecoder.DecodeWindow(silence.Single().AsTensor<float>().ToArray(), 589, 0, audio.Length, audio.Length, .5f));
    }
    private static float[] Class(int index)
    {
        var log = Enumerable.Repeat(float.NegativeInfinity, 7).ToArray();
        log[index] = 0f;
        return log;
    }
}
