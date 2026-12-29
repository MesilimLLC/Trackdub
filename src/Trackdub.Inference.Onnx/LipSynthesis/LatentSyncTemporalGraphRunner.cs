using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Onnx.LipSynthesis;

/// <summary>ONNX adapters for the version-2 conditioned graph contract. Sessions are supplied
/// by the caller so CPU audio/VAE and GPU denoising can have separate lifetimes and admission.
/// This runner is deliberately not registered as a validated desktop engine yet.</summary>
internal static class LatentSyncTemporalGraphRunner
{
    internal static float[] EncodeWhisper(InferenceSession session, float[] mel, CancellationToken cancellationToken)
    {
        Require(session.InputMetadata, "input_features", typeof(float), [1, 80, 3000]);
        Require(session.OutputMetadata, "encoder_embeddings", typeof(float), [1, 1500, 5, 384]);
        ValidateInput(mel, 80 * 3000, nameof(mel));
        using var output = session.RunWithRetry(
            [NamedOnnxValue.CreateFromTensor("input_features", new DenseTensor<float>(mel, [1, 80, 3000]))],
            cancellationToken: cancellationToken);
        return Read(output, "encoder_embeddings", [1, 1500, 5, 384]);
    }

    /// <summary>Concatenate the valid 50 Hz timestamps from fixed 30-second Whisper windows.
    /// Never include padded features in the audio context of a real video frame.</summary>
    internal static float[] EncodeWhisperTimeline(InferenceSession session, float[] pcm,
        CancellationToken cancellationToken) =>
        EncodeWhisperTimeline(pcm, window => EncodeWhisper(session,
            LatentSyncTensorPreprocessor.ComputeWhisperMelSpectrogram(window), cancellationToken), cancellationToken);

    internal static float[] EncodeWhisperTimeline(float[] pcm, Func<float[], float[]> encodeWindow,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(pcm);
        ArgumentNullException.ThrowIfNull(encodeWindow);
        cancellationToken.ThrowIfCancellationRequested();
        if (pcm.Length == 0 || pcm.Any(x => !float.IsFinite(x)))
            throw new InvalidDataException("LatentSync audio must contain finite PCM.");
        const int stride = LatentSyncWhisperConditioning.EncoderStates * LatentSyncWhisperConditioning.HiddenSize;
        int total = LatentSyncTensorPreprocessor.GetWhisperFeatureFrameCount(pcm.Length);
        var result = new float[checked(total * stride)];
        int written = 0;
        for (int offset = 0; offset < pcm.Length;)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int count = Math.Min(LatentSyncTensorPreprocessor.WhisperWindowSamples, pcm.Length - offset);
            float[] features = encodeWindow(pcm.AsSpan(offset, count).ToArray());
            ValidateInput(features, 1500 * stride, nameof(features));
            int valid = LatentSyncTensorPreprocessor.GetWhisperFeatureFrameCount(count);
            features.AsSpan(0, valid * stride).CopyTo(result.AsSpan(written * stride));
            written += valid;
            offset += count;
        }
        if (written != total)
            throw new InvalidDataException("LatentSync audio timeline length mismatch.");
        return result;
    }
    internal static float[] EncodeFace(InferenceSession session, float[] face, float[] noise,
        int resolution, CancellationToken cancellationToken)
    {
        if (resolution is not (256 or 512))
            throw new ArgumentOutOfRangeException(nameof(resolution));
        int side = resolution / 8;
        int[] latentShape = [1, 4, side, side];
        Require(session.InputMetadata, "sample", typeof(float), [1, 3, resolution, resolution]);
        Require(session.OutputMetadata, "latent_mean", typeof(float), latentShape);
        Require(session.OutputMetadata, "latent_logvar", typeof(float), latentShape);
        ValidateInput(face, 3 * resolution * resolution, nameof(face));
        ValidateInput(noise, 4 * side * side, nameof(noise));
        using var output = session.RunWithRetry(
            [NamedOnnxValue.CreateFromTensor("sample", new DenseTensor<float>(face, [1, 3, resolution, resolution]))],
            cancellationToken: cancellationToken);
        return LatentSyncWhisperConditioning.SampleVaeLatents(
            Read(output, "latent_mean", latentShape), Read(output, "latent_logvar", latentShape), noise);
    }

    internal static float[] DecodeFace(InferenceSession session, float[] latent,
        int resolution, CancellationToken cancellationToken)
    {
        if (resolution is not (256 or 512))
            throw new ArgumentOutOfRangeException(nameof(resolution));
        int side = resolution / 8;
        Require(session.InputMetadata, "latent_sample", typeof(float), [1, 4, side, side]);
        Require(session.OutputMetadata, "sample", typeof(float), [1, 3, resolution, resolution]);
        ValidateInput(latent, 4 * side * side, nameof(latent));
        using var output = session.RunWithRetry(
            [NamedOnnxValue.CreateFromTensor("latent_sample", new DenseTensor<float>(latent, [1, 4, side, side]))],
            cancellationToken: cancellationToken);
        return Read(output, "sample", [1, 3, resolution, resolution]);
    }

    internal static float[] Denoise(
        InferenceSession session, float[] keepMask, float[] maskedLatents, float[] referenceLatents,
        float[] audioContexts, int actualFrames, int fixedFrames, int latentResolution,
        float guidanceScale, int seed, DdimScheduler scheduler, CancellationToken cancellationToken,
        float[]? initialNoiseFrame = null)
    {
        if (latentResolution is not (32 or 64) || fixedFrames is < 1 or > 16)
            throw new ArgumentOutOfRangeException(nameof(latentResolution));
        int[] sampleShape = [2, 13, fixedFrames, latentResolution, latentResolution];
        int[] audioShape = [2 * fixedFrames, LatentSyncWhisperConditioning.ContextTokens, LatentSyncWhisperConditioning.HiddenSize];
        int[] outputShape = [2, 4, fixedFrames, latentResolution, latentResolution];
        Require(session.InputMetadata, "sample", typeof(float), sampleShape);
        Require(session.InputMetadata, "timestep", typeof(long), [2]);
        Require(session.InputMetadata, "encoder_hidden_states", typeof(float), audioShape);
        Require(session.OutputMetadata, "out_sample", typeof(float), outputShape);

        return LatentSyncTemporalBatch.Denoise(
            keepMask, maskedLatents, referenceLatents, audioContexts, actualFrames, fixedFrames, latentResolution,
            LatentSyncWhisperConditioning.ContextTokens * LatentSyncWhisperConditioning.HiddenSize,
            guidanceScale, seed, scheduler, (sample, timestep, audio) =>
            {
                using var output = session.RunWithRetry(
                    [NamedOnnxValue.CreateFromTensor("sample", new DenseTensor<float>(sample, sampleShape)),
                     NamedOnnxValue.CreateFromTensor("timestep", new DenseTensor<long>(timestep, [2])),
                     NamedOnnxValue.CreateFromTensor("encoder_hidden_states", new DenseTensor<float>(audio, audioShape))],
                    cancellationToken: cancellationToken);
                return Read(output, "out_sample", outputShape);
            }, cancellationToken, initialNoiseFrame);
    }

    private static void ValidateInput(float[] input, int expectedLength, string parameter)
    {
        ArgumentNullException.ThrowIfNull(input, parameter);
        if (input.Length != expectedLength)
            throw new ArgumentException($"Expected {expectedLength} values, got {input.Length}.", parameter);
        if (input.Any(value => !float.IsFinite(value)))
            throw new ArgumentException("Input contains non-finite values.", parameter);
    }

    private static void Require(IReadOnlyDictionary<string, NodeMetadata> metadata, string name, Type type, int[] shape)
    {
        if (!metadata.TryGetValue(name, out NodeMetadata? node) || !node.IsTensor ||
            node.ElementType != type || !node.Dimensions.SequenceEqual(shape))
            throw new InvalidDataException($"LatentSync temporal graph does not expose {name} with the required {type.Name} [{string.Join(",", shape)}] contract.");
    }

    private static float[] Read(
        IDisposableReadOnlyCollection<DisposableNamedOnnxValue> values, string name, int[] shape)
    {
        Tensor<float> tensor = values.Single(v => v.Name == name).AsTensor<float>();
        if (!tensor.Dimensions.SequenceEqual(shape))
            throw new InvalidDataException($"LatentSync graph returned unexpected shape for {name}.");
        float[] result = tensor.ToArray();
        if (result.Any(value => !float.IsFinite(value)))
            throw new InvalidDataException($"LatentSync graph returned non-finite values for {name}.");
        return result;
    }
}
