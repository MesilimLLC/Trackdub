using Trackdub.Inference.Onnx.LipSynthesis;
using Runner = Trackdub.Inference.Onnx.LipSynthesis.LatentSyncTemporalTurnRunner;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class LatentSyncTemporalTurnRunnerTests
{
    [Fact]
    public void Multiple_groups_and_tail_dispose_each_phase_before_opening_next()
    {
        int active = 0;
        var calls = new List<string>();
        var staged = new List<int>();
        Runner.PhaseLease<T> Open<T>(string phase, T operation) where T : Delegate
        {
            Assert.Equal(0, active++);
            calls.Add(phase);
            return new Runner.PhaseLease<T>(operation, new Lifetime(() =>
            {
                Assert.Equal(1, active--);
                calls.Add($"dispose:{phase}");
            }));
        }

        const int frames = 33;
        var result = Runner.RunCore(frames, 16, 256, new float[frames * 50 * 384], Prepare,
            (frame, rgb) => staged.Add(frame),
            () => Open<Runner.Encode>("encoder", (_, _, _) => new float[4 * 32 * 32]),
            () => Open<Runner.Denoise>("denoiser", (keep, masked, reference, audio, count, _) =>
            {
                calls.Add($"group:{count}");
                Assert.Equal(count * 50 * 384, audio.Length);
                return reference;
            }),
            () => Open<Runner.Decode>("decoder", (_, _) => new float[3 * 256 * 256]),
            2026, TestContext.Current.CancellationToken);

        Assert.Equal(frames, result.Frames);
        Assert.Equal(3, result.Groups);
        Assert.Equal(Enumerable.Range(0, frames), staged);
        Assert.Equal(0, active);
        Assert.Equal(new[] { "encoder", "dispose:encoder", "denoiser", "group:16", "group:16", "group:1",
            "dispose:denoiser", "decoder", "dispose:decoder" }, calls);
    }

    [Fact]
    public void Cancellation_during_denoise_disposes_model_and_never_stages_output()
    {
        using var cancel = new CancellationTokenSource();
        int released = 0;
        Assert.ThrowsAny<OperationCanceledException>(() => Runner.RunCore(1, 16, 256,
            new float[50 * 384], Prepare, (_, _) => throw new InvalidOperationException("Unexpected stage write"),
            () => new Runner.PhaseLease<Runner.Encode>((_, _, _) => new float[4 * 32 * 32],
                new Lifetime(() => released++)),
            () => new Runner.PhaseLease<Runner.Denoise>((_, _, reference, _, _, _) =>
            {
                cancel.Cancel();
                return reference;
            }, new Lifetime(() => released++)),
            () => throw new InvalidOperationException("Decoder must not open"),
            2026, cancel.Token));
        Assert.Equal(2, released);
    }

    [Fact]
    public void Rejects_a_full_padded_tail_return_before_decoder_opens()
    {
        Assert.Throws<InvalidDataException>(() => Runner.RunCore(1, 16, 256,
            new float[50 * 384], Prepare, (_, _) => throw new InvalidOperationException("Unexpected stage write"),
            () => new Runner.PhaseLease<Runner.Encode>((_, _, _) => new float[4 * 32 * 32], new Lifetime(() => { })),
            () => new Runner.PhaseLease<Runner.Denoise>((_, _, _, _, _, _) => new float[16 * 4 * 32 * 32],
                new Lifetime(() => { })),
            () => throw new InvalidOperationException("Decoder must not open"),
            2026, TestContext.Current.CancellationToken));
    }

    [Fact]
    public void Concatenates_only_real_whisper_timestamps_across_windows()
    {
        const int fullWindow = 480000;
        const int stride = 5 * 384;
        int calls = 0;
        float[] timeline = LatentSyncTemporalGraphRunner.EncodeWhisperTimeline(new float[fullWindow + 321],
            window =>
            {
                Assert.Equal(calls == 0 ? fullWindow : 321, window.Length);
                var features = new float[1500 * stride];
                Array.Fill(features, ++calls);
                return features;
            }, TestContext.Current.CancellationToken);
        Assert.Equal(2, calls);
        Assert.Equal((1500 + 2) * stride, timeline.Length);
        Assert.All(timeline.Take(1500 * stride), x => Assert.Equal(1f, x));
        Assert.All(timeline.Skip(1500 * stride), x => Assert.Equal(2f, x));
    }

    private static Runner.PreparedFace Prepare(int _) =>
        new(new float[3 * 256 * 256], new float[3 * 256 * 256], new float[32 * 32]);

    private sealed class Lifetime(Action release) : IDisposable
    {
        public void Dispose() => release();
    }
}
