using System.Numerics;
using Microsoft.ML.OnnxRuntime;
using Trackdub.Inference.Onnx.LipSynthesis;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class LatentSyncTemporalPipelineTests
{
    [Fact]
    public void Temporal_runner_rejects_wrong_graph_contract_before_inference()
    {
        using var model = new FaceAnalysisTestModel();
        using var session = new InferenceSession(model.Path);
        Assert.Throws<InvalidDataException>(() =>
            LatentSyncTemporalGraphRunner.EncodeWhisper(session, [], TestContext.Current.CancellationToken));
    }

    [Fact]
    public void Opt_in_real_temporal_components_execute_through_managed_runner()
    {
        string? bundle = Environment.GetEnvironmentVariable("TRACKDUB_LATENTSYNC_DEV_BUNDLE");
        string? audioPath = Environment.GetEnvironmentVariable("TRACKDUB_LATENTSYNC_DEV_AUDIO");
        if (string.IsNullOrWhiteSpace(bundle) || string.IsNullOrWhiteSpace(audioPath))
            Assert.Skip("Set TRACKDUB_LATENTSYNC_DEV_BUNDLE and TRACKDUB_LATENTSYNC_DEV_AUDIO for the private candidate component probe.");
        CancellationToken ct = TestContext.Current.CancellationToken;
        using var options = new SessionOptions { IntraOpNumThreads = 2, InterOpNumThreads = 1 };
        float[] samples = LatentSyncWavAudioReader.ReadMono16Khz(File.ReadAllBytes(audioPath!));
        using (var whisper = new InferenceSession(Path.Join(bundle!, "whisper_encoder.onnx"), options))
        {
            Assert.Throws<ArgumentException>(() => LatentSyncTemporalGraphRunner.EncodeWhisper(whisper, [], ct));
            float[] features = LatentSyncTemporalGraphRunner.EncodeWhisper(whisper,
                LatentSyncTensorPreprocessor.ComputeWhisperMelSpectrogram(samples), ct);
            Assert.Equal(1500 * 5 * 384, features.Length);
            Assert.Contains(features, value => MathF.Abs(value) > 1e-6f);
        }
        var face = new float[3 * 256 * 256];
        float[] latent;
        using (var encoder = new InferenceSession(Path.Join(bundle!, "vae_encoder.onnx"), options))
        {
            Assert.Throws<ArgumentException>(() => LatentSyncTemporalGraphRunner.EncodeFace(encoder, face, [], 256, ct));
            latent = LatentSyncTemporalGraphRunner.EncodeFace(encoder, face, new float[4 * 32 * 32], 256, ct);
        }
        using var decoder = new InferenceSession(Path.Join(bundle!, "vae_decoder.onnx"), options);
        Assert.Throws<ArgumentException>(() => LatentSyncTemporalGraphRunner.DecodeFace(decoder, [], 256, ct));
        float[] decoded = LatentSyncTemporalGraphRunner.DecodeFace(decoder, latent, 256, ct);
        Assert.Equal(face.Length, decoded.Length);
        Assert.Contains(decoded, value => MathF.Abs(value) > 1e-6f);
    }

    [Fact]
    public void Audio_context_contains_all_five_encoder_states_per_timestamp()
    {
        float[] layered = Enumerable.Range(0, 15 * 5).Select(i => (float)i).ToArray();
        float[] context = LatentSyncWhisperConditioning.SliceFrame(layered, 15, frameIndex: 4, fps: 25, hiddenSize: 1);
        Assert.Equal(50, context.Length);
        Assert.Equal(Enumerable.Range(20, 50).Select(i => (float)i), context);
        float[] edge = LatentSyncWhisperConditioning.SliceFrame(layered, 15, frameIndex: 0, fps: 25, hiddenSize: 1);
        Assert.Equal(Enumerable.Range(0, 5), edge.Take(5).Select(i => (int)i));
        Assert.Equal(edge.Take(5), edge.Skip(15).Take(5));
    }

    [Fact]
    public void Vae_posterior_sampling_applies_model_scale_and_rejects_invalid_data()
    {
        float[] sample = LatentSyncWhisperConditioning.SampleVaeLatents([1f, 2f], [0f, 0f], [1f, -1f]);
        Assert.Equal(0.3643f, sample[0], 5);
        Assert.Equal(0.18215f, sample[1], 5);
        Assert.Throws<InvalidDataException>(() => LatentSyncWhisperConditioning.SampleVaeLatents([1f], [float.NaN], [1f]));
    }

    [Fact]
    public void Mel_frontend_matches_shared_whisper_extractor()
    {
        float[] audio = Enumerable.Range(0, 2400).Select(i => MathF.Sin(i * 0.1f)).ToArray();
        float[] expected = new Trackdub.Inference.Onnx.Whisper.WhisperFeatureExtractor().Extract(audio).ToArray();
        Assert.Equal(expected, LatentSyncTensorPreprocessor.ComputeWhisperMelSpectrogram(audio));
    }

    [Fact]
    public void Scheduler_matches_leading_twenty_step_profile_from_upstream()
    {
        var scheduler = new DdimScheduler(20);
        Assert.Equal(Enumerable.Range(0, 20).Reverse().Select(i => (i * 50) + 1), scheduler.Timesteps);
        Assert.Throws<ArgumentOutOfRangeException>(() => new DdimScheduler(0));
    }

    [Fact]
    public void Guided_batch_packs_real_masked_and_reference_latents_and_pads_only_the_tail()
    {
        // Two real frames, three-frame fixed graph, one latent pixel per channel.
        float[] noisy = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
        float[] mask = [0.25f, 0.75f];
        float[] masked = [21, 22, 23, 24, 25, 26, 27, 28];
        float[] reference = [31, 32, 33, 34, 35, 36, 37, 38];
        float[] audio = [41, 42, 43, 44];
        float[] packed = LatentSyncTemporalBatch.PackGuidedSample(noisy, mask, masked, reference, 2, 3, 1);

        float[] expected = [1, 5, 9, 2, 6, 10, 3, 7, 11, 4, 8, 12, 0.25f, 0.75f, 0.75f,
            21, 25, 25, 22, 26, 26, 23, 27, 27, 24, 28, 28,
            31, 35, 35, 32, 36, 36, 33, 37, 37, 34, 38, 38];
        Assert.Equal(expected.Concat(expected), packed);
        Assert.Equal(new float[] { 0, 0, 0, 0, 0, 0, 41, 42, 43, 44, 43, 44 },
            LatentSyncTemporalBatch.PackGuidedAudio(audio, 2, 3, 2));
    }

    [Fact]
    public void Guided_noise_uses_conditional_minus_unconditional_and_returns_frame_major()
    {
        float[] raw = [1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18];
        Assert.Equal(new float[] { 16, 18, 20, 22, 17, 19, 21, 23 },
            LatentSyncTemporalBatch.GuideNoise(raw, 2, 1, 1.5f));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    [InlineData(int.MinValue)]
    public void Denoiser_rejects_invalid_resolution_before_size_arithmetic(int resolution)
    {
        Assert.Equal("latentResolution", Assert.Throws<ArgumentOutOfRangeException>(() =>
            LatentSyncTemporalBatch.Denoise([], [], [], [], 1, 1, resolution, 1, 1.5f,
                123, new DdimScheduler(20), (_, _, _) => throw new InvalidOperationException(),
                TestContext.Current.CancellationToken)).ParamName);
    }

    [Fact]
    public void Denoiser_repeats_one_noise_frame_and_calls_temporal_graph_at_each_step()
    {
        int calls = 0;
        float[] result = LatentSyncTemporalBatch.Denoise(
            keepMask: [1, 0], maskedLatents: [1, 1, 1, 1, 2, 2, 2, 2],
            referenceLatents: [3, 3, 3, 3, 4, 4, 4, 4], audioContexts: [5, 6],
            actualFrames: 2, fixedFrames: 3, latentResolution: 1, audioValuesPerFrame: 1,
            guidanceScale: 1.5f, seed: 123, scheduler: new DdimScheduler(20),
            predict: (sample, timestep, audio) =>
            {
                Assert.Equal(78, sample.Length);
                Assert.Equal(6, audio.Length);
                Assert.Equal(timestep[0], timestep[1]);
                if (calls++ == 0)
                {
                    Assert.Equal(sample[0], sample[1]);
                    Assert.Equal(sample[1], sample[2]);
                }
                return new float[24];
            },
            cancellationToken: TestContext.Current.CancellationToken);

        Assert.Equal(20, calls);
        Assert.Equal(8, result.Length);  // padded third frame is not exported
        Assert.All(result, value => Assert.True(float.IsFinite(value)));
    }

    [Fact]
    public void Alignment_maps_canonical_anchors_and_builds_masked_rgb_and_latent_mask()
    {
        Matrix3x2 affine = LatentSyncFaceAlignment.CreateSourceToAligned(
            new Vector2(17, 20), new Vector2(58, 20), new Vector2(37.5f, 40), 100);
        Vector2 nose = Vector2.Transform(new Vector2(37.5f, 40), affine);
        Assert.Equal(50f, nose.X, 4);
        Assert.Equal(40f, nose.Y, 4);
        Assert.Throws<ArgumentException>(() => LatentSyncFaceAlignment.CreateSourceToAligned(Vector2.Zero, Vector2.Zero, Vector2.Zero, 256));

        byte[] rgba = [255, 0, 127, 255, 0, 255, 127, 255, 255, 255, 255, 255, 0, 0, 0, 255];
        var prepared = LatentSyncFaceAlignment.Prepare(rgba, 2, 2, 2, 1, Matrix3x2.Identity, [0, 1, 1, 0]);
        Assert.Equal(1f, prepared.Reference[0]);
        Assert.Equal(0f, prepared.Masked[0]);
        Assert.Equal(-1f, prepared.Masked[1]);
        Assert.Equal(new float[] { 0 }, prepared.LatentKeepMask);
    }

    [Fact]
    public void Inverse_warp_preserves_source_pixels_and_alpha_outside_mouth()
    {
        byte[] original = Enumerable.Repeat(new byte[] { 10, 20, 30, 77 }, 16).SelectMany(x => x).ToArray();
        byte[] output = (byte[])original.Clone();
        float[] synthesized = Enumerable.Repeat(1f, 3 * 4).ToArray();
        // Source (1,1) maps to crop origin; only bottom-right crop pixel is writable.
        LatentSyncFaceComposite.Paste(output, 4, 4, synthesized, [1, 1, 1, 0], 2,
            Matrix3x2.CreateTranslation(-1, -1));

        for (int y = 0; y < 4; y++)
            for (int x = 0; x < 4; x++)
            {
                int offset = ((y * 4) + x) * 4;
                Assert.Equal((byte)77, output[offset + 3]);
                if (x == 2 && y == 2)
                    Assert.Equal(new byte[] { 255, 255, 255 }, output[offset..(offset + 3)]);
                else
                    Assert.Equal(original[offset..(offset + 4)], output[offset..(offset + 4)]);
            }
    }

    [Fact]
    public void Masked_compositor_rejects_nonfinite_pixels_and_invalid_mask_before_writing()
    {
        byte[] frame = [1, 2, 3, 4];
        Assert.Throws<InvalidDataException>(() => LatentSyncFaceComposite.Paste(frame, 1, 1,
            [float.NaN, 0, 0], [0], 1, Matrix3x2.Identity));
        Assert.Equal(new byte[] { 1, 2, 3, 4 }, frame);
        Assert.Throws<InvalidDataException>(() => LatentSyncFaceComposite.Paste(frame, 1, 1,
            [0, 0, 0], [2], 1, Matrix3x2.Identity));
    }
}
