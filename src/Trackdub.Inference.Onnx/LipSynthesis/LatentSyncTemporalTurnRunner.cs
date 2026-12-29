using System.Diagnostics;
using Microsoft.ML.OnnxRuntime;

namespace Trackdub.Inference.Onnx.LipSynthesis;

/// <summary>
/// Run a previously validated single-face track in model order instead of retaining
/// four GPU sessions at once. Only bounded latent buffers survive between phases.
/// The caller owns temporary frame staging and must publish only after successful
/// completion of the entire turn. No model availability or quality claim follows.
/// </summary>
internal static class LatentSyncTemporalTurnRunner
{
    internal const int FrameRate = 25;

    // Decoder metadata may undergo floating-point serialization. Once validated,
    // all audio/frame arithmetic and assembly use the canonical integer 25 fps.
    internal static bool IsFixedFrameRate(double rate) =>
        double.IsFinite(rate) && Math.Abs(rate - FrameRate) <= 1e-6;
    internal const int MaxFrames = 1500; // bounded working set; longer turns must be partitioned deliberately
    internal const int Steps = 20;

    internal sealed record PreparedFace(float[] Reference, float[] Masked, float[] LatentKeepMask);
    internal sealed record Result(int Frames, int Groups, double EncodeSetupSeconds, double EncodeSeconds,
        double DenoiseSetupSeconds, double DenoiseSeconds, double DecodeSetupSeconds, double DecodeSeconds);

    internal enum Phase { Encoder, Denoiser, Decoder }

    internal delegate float[] Encode(float[] face, float[] noise, CancellationToken cancellationToken);
    internal delegate float[] Denoise(float[] keep, float[] masked, float[] reference, float[] audio,
        int count, CancellationToken cancellationToken);
    internal delegate float[] Decode(float[] latent, CancellationToken cancellationToken);

    internal sealed class PhaseLease<T>(T operation, IDisposable lifetime) : IDisposable where T : Delegate
    {
        internal T Operation { get; } = operation;
        public void Dispose() => lifetime.Dispose();
    }

    /// <summary>
    /// Production-compatible adapters. The factory must create a freshly admitted session
    /// on the requested provider and must not silently fall back or retain a pooled session.
    /// </summary>
    internal static Result Run(
        int frames, int fixedFrames, int resolution, float[] audioContexts,
        Func<int, PreparedFace> prepare, Action<int, float[]> stageDecoded,
        Func<Phase, InferenceSession> openSession, int seed, CancellationToken cancellationToken)
    {
        int side = resolution / 8;
        return RunCore(frames, fixedFrames, resolution, audioContexts, prepare, stageDecoded,
            () =>
            {
                var session = openSession(Phase.Encoder);
                return new PhaseLease<Encode>((face, noise, ct) =>
                    LatentSyncTemporalGraphRunner.EncodeFace(session, face, noise, resolution, ct), session);
            },
            () =>
            {
                var session = openSession(Phase.Denoiser);
                return new PhaseLease<Denoise>((keep, masked, reference, audio, count, ct) =>
                    LatentSyncTemporalGraphRunner.Denoise(session, keep, masked, reference, audio,
                        count, fixedFrames, side, 1.5f, seed, new DdimScheduler(Steps), ct), session);
            },
            () =>
            {
                var session = openSession(Phase.Decoder);
                return new PhaseLease<Decode>((latent, ct) =>
                    LatentSyncTemporalGraphRunner.DecodeFace(session, latent, resolution, ct), session);
            }, seed, cancellationToken);
    }

    internal static Result RunCore(
        int frames, int fixedFrames, int resolution, float[] audioContexts,
        Func<int, PreparedFace> prepare, Action<int, float[]> stageDecoded,
        Func<PhaseLease<Encode>> openEncoder, Func<PhaseLease<Denoise>> openDenoiser,
        Func<PhaseLease<Decode>> openDecoder, int seed, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (frames is < 1 or > MaxFrames)
            throw new ArgumentOutOfRangeException(nameof(frames));
        if (fixedFrames is < 1 or > 16)
            throw new ArgumentOutOfRangeException(nameof(fixedFrames));
        if (resolution is not (256 or 512))
            throw new ArgumentOutOfRangeException(nameof(resolution));
        int pixelCount = (resolution / 8) * (resolution / 8);
        int latentValues = 4 * pixelCount;
        int rgbValues = 3 * resolution * resolution;
        const int audioValues = LatentSyncWhisperConditioning.ContextTokens * LatentSyncWhisperConditioning.HiddenSize;
        Validate(audioContexts, checked(frames * audioValues), nameof(audioContexts));
        var keep = new float[checked(frames * pixelCount)];
        var reference = new float[checked(frames * latentValues)];
        var masked = new float[reference.Length];
        var denoised = new float[reference.Length];
        var rng = new Random(seed);

        double encodeSetup, encodeSeconds, denoiseSetup, denoiseSeconds, decodeSetup, decodeSeconds;
        int groups = 0;
        var sw = Stopwatch.StartNew();
        using (PhaseLease<Encode> encoder = openEncoder())
        {
            encodeSetup = sw.Elapsed.TotalSeconds;
            sw.Restart();
            for (int frame = 0; frame < frames; frame++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                PreparedFace face = prepare(frame);
                Validate(face.Reference, rgbValues, "reference face");
                Validate(face.Masked, rgbValues, "masked face");
                Validate(face.LatentKeepMask, pixelCount, "keep mask");
                if (face.LatentKeepMask.Any(x => x is < 0 or > 1))
                    throw new InvalidDataException("LatentSync keep mask is outside [0,1].");
                face.LatentKeepMask.CopyTo(keep, frame * pixelCount);
                float[] refLatent = encoder.Operation(face.Reference, Noise(rng, latentValues), cancellationToken);
                float[] maskedLatent = encoder.Operation(face.Masked, Noise(rng, latentValues), cancellationToken);
                Validate(refLatent, latentValues, "reference latent");
                Validate(maskedLatent, latentValues, "masked latent");
                refLatent.CopyTo(reference, frame * latentValues);
                maskedLatent.CopyTo(masked, frame * latentValues);
            }
            encodeSeconds = sw.Elapsed.TotalSeconds;
        }

        cancellationToken.ThrowIfCancellationRequested();
        sw.Restart();
        using (PhaseLease<Denoise> denoiser = openDenoiser())
        {
            denoiseSetup = sw.Elapsed.TotalSeconds;
            sw.Restart();
            for (int start = 0; start < frames; start += fixedFrames)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int count = Math.Min(fixedFrames, frames - start);
                float[] group = denoiser.Operation(
                    keep.AsSpan(start * pixelCount, count * pixelCount).ToArray(),
                    masked.AsSpan(start * latentValues, count * latentValues).ToArray(),
                    reference.AsSpan(start * latentValues, count * latentValues).ToArray(),
                    audioContexts.AsSpan(start * audioValues, count * audioValues).ToArray(), count, cancellationToken);
                // The graph runner discards padding; never decode or publish phantom tail frames.
                Validate(group, count * latentValues, "denoised group");
                group.CopyTo(denoised, start * latentValues);
                groups++;
            }
            denoiseSeconds = sw.Elapsed.TotalSeconds;
        }

        cancellationToken.ThrowIfCancellationRequested();
        sw.Restart();
        using (PhaseLease<Decode> decoder = openDecoder())
        {
            decodeSetup = sw.Elapsed.TotalSeconds;
            sw.Restart();
            for (int frame = 0; frame < frames; frame++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                float[] decoded = decoder.Operation(
                    denoised.AsSpan(frame * latentValues, latentValues).ToArray(), cancellationToken);
                Validate(decoded, rgbValues, "decoded face");
                cancellationToken.ThrowIfCancellationRequested();
                stageDecoded(frame, decoded);
            }
            decodeSeconds = sw.Elapsed.TotalSeconds;
        }
        cancellationToken.ThrowIfCancellationRequested();
        return new Result(frames, groups, encodeSetup, encodeSeconds, denoiseSetup, denoiseSeconds,
            decodeSetup, decodeSeconds);
    }

    private static float[] Noise(Random rng, int count)
    {
        var result = new float[count];
        for (int i = 0; i < result.Length; i++)
            result[i] = (float)(Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) *
                Math.Cos(2 * Math.PI * rng.NextDouble()));
        return result;
    }

    private static void Validate(float[] data, int count, string name)
    {
        if (data.Length != count || data.Any(x => !float.IsFinite(x)))
            throw new InvalidDataException($"LatentSync {name} must contain {count} finite values.");
    }
}
