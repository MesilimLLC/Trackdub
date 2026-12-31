using System.Buffers.Binary;
using Microsoft.ML.OnnxRuntime;
using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Onnx.SamAudio;
using Trackdub.Inference.SamAudio;

namespace Trackdub.Inference.Onnx.Tests.SamAudio;

public sealed class SamAudioTvConditioningTests
{
    [Fact]
    public void AlignVideo_uses_absolute_window_time_and_resolves_ties_to_earlier_frame()
    {
        var conditioning = new SamAudioTvConditioning(new SamAudioPrompt([0], 1, 1), [1],
            [0.46, 0.54, 0.62],
            Enumerable.Range(1, 3).Select(value => Enumerable.Repeat((float)value, SamAudioTvConditioning.VideoChannels).ToArray()).ToArray());

        float[] aligned = conditioning.AlignVideo(24000, 4);

        Assert.Equal(new float[] { 1, 2, 2, 3 }, aligned.AsSpan(0, 4).ToArray());
        Assert.Equal(new float[] { 1, 2, 2, 3 }, aligned.AsSpan(aligned.Length - 4).ToArray());
    }

    [Theory]
    [InlineData(0, 1f)]
    [InlineData(6000, 1f)]
    [InlineData(12000, 3f)]
    public void AlignVideo_uses_the_first_duplicate_without_hiding_later_timestamps(int sample, float expected)
    {
        var conditioning = new SamAudioTvConditioning(new SamAudioPrompt([0], 1, 1), [1], [0d, 0d, 0.25d],
            Enumerable.Range(1, 3).Select(value => Enumerable.Repeat((float)value, SamAudioTvConditioning.VideoChannels).ToArray()).ToArray());

        Assert.All(conditioning.AlignVideo(sample, 1), value => Assert.Equal(expected, value));
    }

    [Theory]
    [InlineData(0.0, 3.75, 48000)]
    [InlineData(2.0, 2.25, 0)]
    [InlineData(0.0, 0.25, 144000)]
    public void AlignVideo_rejects_stale_or_missing_coverage(double first, double last, int startSample)
    {
        var conditioning = new SamAudioTvConditioning(new SamAudioPrompt([0], 1, 1), [1],
            [first, last], [new float[SamAudioTvConditioning.VideoChannels], new float[SamAudioTvConditioning.VideoChannels]]);

        Assert.Throws<InvalidOperationException>(() => conditioning.AlignVideo(startSample, 1));
    }

    [Fact]
    public void FourFpsCoverageIncludesFinalPartialInterval()
    {
        double[] timestamps = [.. Enumerable.Range(0, 16).Select(index => index / 4d)];
        SamAudioTvConditioning.ValidateCoverage(timestamps, 4 * 48000);
        var conditioning = new SamAudioTvConditioning(new SamAudioPrompt([0], 1, 1), [1], timestamps,
            [.. timestamps.Select(_ => new float[SamAudioTvConditioning.VideoChannels])]);
        Assert.Equal(SamAudioTvConditioning.VideoChannels, conditioning.AlignVideo(190080, 1).Length);
    }

    [Theory]
    [InlineData(0d, 0.5d, 36000)]
    [InlineData(0.25d, 0.5d, 36000)]
    [InlineData(0d, 0.25d, 48000)]
    [InlineData(0d, 0.25d, 9600)]
    [InlineData(0d, 0.25d, 12000)]
    public void LoadRejectsIncompleteCoverageBeforeOpeningAnyGraph(double first, double last, int samples)
    {
        var prompt = new StemSeparationPrompt("speech", new StemSeparationVideoPrompt([new(first, "unused"), new(last, "unused")]));
        Assert.Throws<InvalidOperationException>(() => SamAudioTvConditioning.Load(
            "unused", prompt, samples, _ => throw new Exception("Graph opened on invalid coverage"), CancellationToken.None));
    }

    [Theory]
    [InlineData(null, false, "speech")]
    [InlineData("   ", false, "speech")]
    [InlineData(null, true, "A person speaking")]
    [InlineData("   ", true, "A person speaking")]
    [InlineData("", true, "")]
    [InlineData("footsteps", true, "footsteps")]
    public void ResolveTextDefaultsOnlyMissingVideoText(string? text, bool hasVideo, string expected)
    {
        var video = hasVideo ? new StemSeparationVideoPrompt([]) : null;
        var prompt = new StemSeparationPrompt(text, video);

        Assert.Equal(expected, SamAudioTvConditioning.ResolveText(prompt));
    }

    [Fact]
    public void ResolveTextWithoutPromptRetainsTextOnlyDefault()
    {
        Assert.Equal("speech", SamAudioTvConditioning.ResolveText(null));
    }

    [Fact]
    public void TextOnlyConditioningRetainsZeroVideo()
    {
        var conditioning = new SamAudioTvConditioning(new SamAudioPrompt([0], 1, 1), [1], [], []);
        Assert.All(conditioning.AlignVideo(480000, 2), value => Assert.Equal(0f, value));
    }

    [Fact]
    public void ReadMaskedPixelsPreservesLittleEndianFloatValuesAndOrder()
    {
        string path = Path.GetTempFileName();
        try
        {
            byte[] bytes = new byte[3 * 336 * 336 * sizeof(float)];
            float[] expected = [-1f, -0.75f, 0.25f, 1f];
            for (int i = 0; i < expected.Length; i++)
            {
                BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(i * sizeof(float)), expected[i]);
            }

            BinaryPrimitives.WriteSingleLittleEndian(bytes.AsSpan(bytes.Length - sizeof(float)), 0.5f);
            File.WriteAllBytes(path, bytes);
            float[] pixels = SamAudioTvConditioning.ReadMaskedPixels(path);
            Assert.Equal(expected, pixels.AsSpan(0, expected.Length).ToArray());
            Assert.Equal(0f, pixels[expected.Length]);
            Assert.Equal(0.5f, pixels[^1]);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Theory]
    [InlineData(float.NaN)]
    [InlineData(float.PositiveInfinity)]
    [InlineData(1.01f)]
    [InlineData(-1.01f)]
    public void ReadMaskedPixelsRejectsInvalidNormalizedSamples(float invalid)
    {
        string path = Path.GetTempFileName();
        try
        {
            byte[] bytes = new byte[3 * 336 * 336 * sizeof(float)];
            BinaryPrimitives.WriteSingleLittleEndian(bytes, invalid);
            File.WriteAllBytes(path, bytes);
            Assert.Throws<InvalidOperationException>(() => SamAudioTvConditioning.ReadMaskedPixels(path));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void Exported_graphs_accept_track_and_optional_text_through_the_csharp_runner()
    {
        string? root = Environment.GetEnvironmentVariable("TRACKDUB_SAM_AUDIO_TV_ONNX_PATH");
        Assert.SkipWhen(string.IsNullOrWhiteSpace(root), "Set TRACKDUB_SAM_AUDIO_TV_ONNX_PATH to run the real Small TV graphs.");
        string pixelsPath = Path.Join(Path.GetTempPath(), $"trackdub-tv-{Guid.NewGuid():N}.f32");
        var sessions = new Dictionary<SamAudioGraph, InferenceSession>();
        using var options = new SessionOptions { IntraOpNumThreads = 4 };
        try
        {
            File.WriteAllBytes(pixelsPath, new byte[3 * 336 * 336 * sizeof(float)]);
            var prompt = new StemSeparationPrompt("footsteps", new StemSeparationVideoPrompt([new(0, pixelsPath), new(0.25d, pixelsPath)]));
            SamAudioTvConditioning conditioning = SamAudioTvConditioning.Load(root!, prompt, 24000, Open, CancellationToken.None);
            Assert.Equal(2, conditioning.Text.Tokens);
            Assert.All(conditioning.Embeddings, embedding => Assert.Equal(SamAudioTvConditioning.VideoChannels, embedding.Length));
            var graphs = new OrtSamAudioGraphs(Open, conditioning.Text, conditioning);
            float[] wave = Enumerable.Range(0, 24000).Select(i => (float)Math.Sin(i * 0.04)).ToArray();
            SamAudioSeparation separated = SamAudioSeparationRunner.Run([wave], graphs, null, CancellationToken.None);

            Assert.Equal(wave.Length, Assert.Single(separated.Speech).Length);
            Assert.Equal(wave.Length, Assert.Single(separated.Bed).Length);
            Assert.All(separated.Speech[0], sample => Assert.True(float.IsFinite(sample)));
        }
        finally
        {
            foreach (InferenceSession session in sessions.Values)
            {
                session.Dispose();
            }

            File.Delete(pixelsPath);
        }

        InferenceSession Open(SamAudioGraph graph)
        {
            if (!sessions.TryGetValue(graph, out InferenceSession? session))
            {
                session = new InferenceSession(Path.Join(root, SamAudioGraphInfo.FileName(graph)), options);
                sessions.Add(graph, session);
            }

            return session;
        }
    }
}
