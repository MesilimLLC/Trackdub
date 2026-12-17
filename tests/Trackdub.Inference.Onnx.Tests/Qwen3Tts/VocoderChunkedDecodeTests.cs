using Trackdub.Inference.Onnx.Qwen3Tts;
using Trackdub.Inference.Onnx.Qwen3Tts.Models;

namespace Trackdub.Inference.Onnx.Tests.Qwen3Tts;

public sealed class VocoderChunkedDecodeTests
{
    private const int Quantizers = 16;

    [Fact]
    public void ShortTake_IsDecodedInOneRun()
    {
        long[,,] codes = Codes(Vocoder.DecodeChunkFrames);
        var windows = new List<int>();

        float[] waveform = Vocoder.DecodeInChunks(codes, window =>
        {
            windows.Add(window.GetLength(2));
            return CausalDecode(window);
        });

        Assert.Equal(new[] { Vocoder.DecodeChunkFrames }, windows);
        Assert.Equal(CausalDecode(codes), waveform);
    }

    [Fact]
    public void LongTake_IsDecodedInBoundedWindowsWithLeftContext()
    {
        long[,,] codes = Codes(700);
        var windows = new List<int>();

        float[] waveform = Vocoder.DecodeInChunks(codes, window =>
        {
            windows.Add(window.GetLength(2));
            return CausalDecode(window);
        });

        Assert.Equal(new[] { 300, 325, 125 }, windows);
        Assert.Equal(700 * Vocoder.SamplesPerFrame, waveform.Length);
        Assert.Equal(CausalDecode(codes), waveform);
    }

    [Fact]
    public void TakeOneFramePastAChunk_IsDecodedInTwoWindows()
    {
        long[,,] codes = Codes(Vocoder.DecodeChunkFrames + 1);
        var windows = new List<int>();

        float[] waveform = Vocoder.DecodeInChunks(codes, window =>
        {
            windows.Add(window.GetLength(2));
            return CausalDecode(window);
        });

        Assert.Equal(new[] { Vocoder.DecodeChunkFrames, Vocoder.DecodeLeftContextFrames + 1 }, windows);
        Assert.Equal(CausalDecode(codes), waveform);
    }

    [Fact]
    public void EmptyTake_Throws()
    {
        Assert.Throws<ArgumentException>(() => Vocoder.DecodeInChunks(new long[1, Quantizers, 0], CausalDecode));
    }

    [Fact]
    public void LongTake_WithoutLeftContext_DiffersAtChunkBoundaries()
    {
        long[,,] codes = Codes(20);

        float[] waveform = Vocoder.DecodeInChunks(codes, CausalDecode, chunkFrames: 8, leftContextFrames: 0);

        Assert.NotEqual(CausalDecode(codes), waveform);
    }

    [Fact]
    public void WindowOutputOfTheWrongLength_Throws()
    {
        long[,,] codes = Codes(20);

        Assert.Throws<InvalidOperationException>(() =>
            Vocoder.DecodeInChunks(codes, _ => new float[1], chunkFrames: 8, leftContextFrames: 2));
    }

    [Theory]
    [InlineData(null, 2048)]
    [InlineData(double.NaN, 2048)]
    [InlineData(0d, 2048)]
    [InlineData(1d, 64)]
    [InlineData(10d, 219)]
    [InlineData(22d, 482)]
    [InlineData(200d, 2048)]
    public void MaxNewTokens_FollowsTheSegmentDuration(double? targetSeconds, int expectedFrames)
    {
        Assert.Equal(expectedFrames, Qwen3TtsEngine.ResolveMaxNewTokens(targetSeconds));
    }

    private static long[,,] Codes(int frames)
    {
        var codes = new long[1, Quantizers, frames];
        for (int t = 0; t < frames; t++)
            for (int q = 0; q < Quantizers; q++)
                codes[0, q, t] = ((t * 131) + (q * 17) + (t * t)) % 997;
        return codes;
    }

    // Each frame's samples depend on every codebook of that frame and on the
    // DecodeLeftContextFrames frames before it, as in a causal decoder whose receptive field
    // is exactly the left context. A frame missing from the window adds a sentinel, so a
    // chunk without its full context, or a dropped or shuffled codebook, changes the output.
    private static float[] CausalDecode(long[,,] window)
    {
        int frames = window.GetLength(2);
        var samples = new float[frames * Vocoder.SamplesPerFrame];
        for (int t = 0; t < frames; t++)
        {
            float value = 0f;
            for (int q = 0; q < Quantizers; q++)
                value += (q + 1) * window[0, q, t];

            for (int k = 1; k <= Vocoder.DecodeLeftContextFrames; k++)
                value += t - k >= 0 ? k * window[0, k % Quantizers, t - k] : 1000f;

            Array.Fill(samples, value, t * Vocoder.SamplesPerFrame, Vocoder.SamplesPerFrame);
        }

        return samples;
    }
}
