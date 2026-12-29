namespace Trackdub.Inference.Onnx.LipSynthesis;

/// <summary>
/// Pure managed input preparation for a genuine temporal LatentSync graph. Internal arrays
/// are frame-major (F,C,H,W); the graph consumes (2,13,F,H,W) and (2*F,10,384).
/// The first guidance branch has zero audio conditioning, not zero image conditioning.
/// This is not a release qualification of any exported model.
/// </summary>
internal static class LatentSyncTemporalBatch
{
    private const int LatentChannels = 4;
    private const int ConditionedChannels = 13;

    internal static float[] PackGuidedSample(
        ReadOnlySpan<float> noisy, ReadOnlySpan<float> keepMask, ReadOnlySpan<float> maskedLatents,
        ReadOnlySpan<float> referenceLatents, int actualFrames, int fixedFrames, int pixels)
    {
        ValidateFrames(actualFrames, fixedFrames, pixels);
        int frameValues = checked(LatentChannels * pixels);
        ValidateFinite(noisy, checked(fixedFrames * frameValues), nameof(noisy));
        ValidateFinite(keepMask, checked(actualFrames * pixels), nameof(keepMask));
        ValidateFinite(maskedLatents, checked(actualFrames * frameValues), nameof(maskedLatents));
        ValidateFinite(referenceLatents, checked(actualFrames * frameValues), nameof(referenceLatents));
        foreach (float value in keepMask)
        {
            if (value is < 0f or > 1f)
                throw new InvalidDataException("LatentSync keep mask must be in [0,1].");
        }

        int branchValues = checked(ConditionedChannels * fixedFrames * pixels);
        var packed = new float[checked(2 * branchValues)];
        for (int frame = 0; frame < fixedFrames; frame++)
        {
            int sourceFrame = Math.Min(frame, actualFrames - 1);
            for (int channel = 0; channel < LatentChannels; channel++)
            {
                noisy.Slice((frame * LatentChannels + channel) * pixels, pixels)
                    .CopyTo(packed.AsSpan((channel * fixedFrames + frame) * pixels, pixels));
                maskedLatents.Slice((sourceFrame * LatentChannels + channel) * pixels, pixels)
                    .CopyTo(packed.AsSpan(((channel + 5) * fixedFrames + frame) * pixels, pixels));
                referenceLatents.Slice((sourceFrame * LatentChannels + channel) * pixels, pixels)
                    .CopyTo(packed.AsSpan(((channel + 9) * fixedFrames + frame) * pixels, pixels));
            }
            keepMask.Slice(sourceFrame * pixels, pixels)
                .CopyTo(packed.AsSpan((4 * fixedFrames + frame) * pixels, pixels));
        }
        packed.AsSpan(0, branchValues).CopyTo(packed.AsSpan(branchValues));
        return packed;
    }

    internal static float[] PackGuidedAudio(ReadOnlySpan<float> audio, int actualFrames, int fixedFrames, int valuesPerFrame)
    {
        ValidateFrames(actualFrames, fixedFrames, valuesPerFrame);
        ValidateFinite(audio, checked(actualFrames * valuesPerFrame), nameof(audio));
        int branchValues = checked(fixedFrames * valuesPerFrame);
        var packed = new float[checked(2 * branchValues)];
        for (int frame = 0; frame < fixedFrames; frame++)
        {
            int sourceFrame = Math.Min(frame, actualFrames - 1);
            audio.Slice(sourceFrame * valuesPerFrame, valuesPerFrame)
                .CopyTo(packed.AsSpan(branchValues + frame * valuesPerFrame, valuesPerFrame));
        }
        return packed;
    }

    internal static float[] GuideNoise(ReadOnlySpan<float> predicted, int fixedFrames, int pixels, float guidanceScale)
    {
        ValidateFrames(fixedFrames, fixedFrames, pixels);
        if (!float.IsFinite(guidanceScale) || guidanceScale < 1f)
            throw new ArgumentOutOfRangeException(nameof(guidanceScale));
        int branchValues = checked(LatentChannels * fixedFrames * pixels);
        ValidateFinite(predicted, checked(2 * branchValues), nameof(predicted));
        var guided = new float[branchValues];
        for (int frame = 0; frame < fixedFrames; frame++)
            for (int channel = 0; channel < LatentChannels; channel++)
                for (int pixel = 0; pixel < pixels; pixel++)
                {
                    int graphIndex = (channel * fixedFrames + frame) * pixels + pixel;
                    float unconditional = predicted[graphIndex];
                    guided[(frame * LatentChannels + channel) * pixels + pixel] =
                        unconditional + guidanceScale * (predicted[branchValues + graphIndex] - unconditional);
                }
        ValidateFinite(guided, branchValues, nameof(guided));
        return guided;
    }

    /// <summary>Run a fixed-size temporal group with classifier-free guidance. A supplied
    /// initial noise frame supports exact cross-runtime parity tests; otherwise the managed
    /// seed is deterministic within this implementation, not a PyTorch RNG equivalence claim.</summary>
    internal static float[] Denoise(
        float[] keepMask, float[] maskedLatents, float[] referenceLatents, float[] audioContexts,
        int actualFrames, int fixedFrames, int latentResolution, int audioValuesPerFrame,
        float guidanceScale, int seed, DdimScheduler scheduler,
        Func<float[], long[], float[], float[]> predict,
        CancellationToken cancellationToken,
        float[]? initialNoiseFrame = null)
    {
        ArgumentNullException.ThrowIfNull(scheduler);
        ArgumentNullException.ThrowIfNull(predict);
        cancellationToken.ThrowIfCancellationRequested();
        int pixels = checked(latentResolution * latentResolution);
        ValidateFrames(actualFrames, fixedFrames, pixels);
        if (latentResolution <= 0)
            throw new ArgumentOutOfRangeException(nameof(latentResolution));
        int frameValues = checked(LatentChannels * pixels);
        // Upstream initializes one random noise frame and repeats it across the temporal group.
        float[] frameNoise = initialNoiseFrame ?? BuildNoise(frameValues, seed);
        ValidateFinite(frameNoise, frameValues, nameof(initialNoiseFrame));
        var latents = new float[checked(fixedFrames * frameValues)];
        for (int frame = 0; frame < fixedFrames; frame++)
            frameNoise.CopyTo(latents, frame * frameValues);
        float[] audio = PackGuidedAudio(audioContexts, actualFrames, fixedFrames, audioValuesPerFrame);

        foreach (int step in scheduler.Timesteps)
        {
            cancellationToken.ThrowIfCancellationRequested();
            float[] input = PackGuidedSample(latents, keepMask, maskedLatents, referenceLatents,
                actualFrames, fixedFrames, pixels);
            float[] output = predict(input, [step, step], audio);
            latents = scheduler.Step(GuideNoise(output, fixedFrames, pixels, guidanceScale), step, latents);
            ValidateFinite(latents, checked(fixedFrames * frameValues), nameof(latents));
        }

        cancellationToken.ThrowIfCancellationRequested();
        // Static graph tail padding must never extend the exported turn.
        return latents.AsSpan(0, checked(actualFrames * frameValues)).ToArray();
    }

    private static float[] BuildNoise(int count, int seed)
    {
        var random = new Random(seed);
        var noise = new float[count];
        for (int i = 0; i < count; i += 2)
        {
            double magnitude = Math.Sqrt(-2d * Math.Log(1d - random.NextDouble()));
            double angle = 2d * Math.PI * random.NextDouble();
            noise[i] = (float)(magnitude * Math.Cos(angle));
            if (i + 1 < count)
                noise[i + 1] = (float)(magnitude * Math.Sin(angle));
        }
        return noise;
    }

    private static void ValidateFrames(int actualFrames, int fixedFrames, int valuesPerFrame)
    {
        if (actualFrames <= 0 || fixedFrames < actualFrames || fixedFrames > 16 || valuesPerFrame <= 0)
            throw new ArgumentOutOfRangeException(nameof(actualFrames), "LatentSync temporal groups require 1 to 16 frames and positive tensor dimensions.");
    }

    private static void ValidateFinite(ReadOnlySpan<float> values, int expectedLength, string name)
    {
        if (values.Length != expectedLength)
            throw new ArgumentException($"Expected {expectedLength} values, got {values.Length}.", name);
        foreach (float value in values)
        {
            if (!float.IsFinite(value))
                throw new InvalidDataException($"Non-finite LatentSync tensor: {name}.");
        }
    }
}
