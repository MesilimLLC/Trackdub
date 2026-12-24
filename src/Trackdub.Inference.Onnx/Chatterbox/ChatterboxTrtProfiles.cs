using Microsoft.ML.OnnxRuntime;

namespace Trackdub.Inference.Onnx.Chatterbox;

internal static class ChatterboxTrtProfiles
{
    internal const string BatchDimension = "batch_size";
    internal const string SessionIdentity = "chatterbox-decoder-batch-size=1";

    // The exported speech encoder truncates the reference clip to 10 s, so it returns at most 250 prompt tokens.
    private const int MaxPromptTokens = 250;
    private const int MaxSpeechTokens = MaxPromptTokens
        + ChatterboxVoiceCloneTtsEngine.MaxNewTokens
        + ChatterboxVoiceCloneTtsEngine.TurboTrailingSilenceTokens;

    internal static bool IsConditionalDecoder(string? modelPath)
    {
        string fileName = Path.GetFileName(modelPath ?? string.Empty);
        return fileName.Equals("conditional_decoder.onnx", StringComparison.OrdinalIgnoreCase)
            || fileName.Equals("conditional_decoder_fp16.onnx", StringComparison.OrdinalIgnoreCase)
            || fileName.Equals("conditional_decoder_quantized.onnx", StringComparison.OrdinalIgnoreCase)
            || fileName.Equals("conditional_decoder_q4.onnx", StringComparison.OrdinalIgnoreCase)
            || fileName.Equals("conditional_decoder_q4f16.onnx", StringComparison.OrdinalIgnoreCase);
    }

    internal static IReadOnlyDictionary<string, string>? Resolve(string? modelPath) =>
        IsConditionalDecoder(modelPath)
            ? new Dictionary<string, string>(StringComparer.Ordinal)
            {
                // A one-token optimization shape cannot satisfy the decoder's 960/480 ISTFT.
                ["trt_profile_min_shapes"] = "speech_tokens:1x2,speaker_embeddings:1x192,speaker_features:1x1x80",
                // Typical input sizes, not timed: a 10 s reference clip (250 tokens, 500 frames) plus about 4 s of speech (100 tokens).
                ["trt_profile_opt_shapes"] = "speech_tokens:1x350,speaker_embeddings:1x192,speaker_features:1x500x80",
                ["trt_profile_max_shapes"] = $"speech_tokens:1x{MaxSpeechTokens},speaker_embeddings:1x192,speaker_features:1x1024x80",
            }
            : null;

    internal static IReadOnlyDictionary<string, string>? WithDefaults(
        string? modelPath,
        IReadOnlyDictionary<string, string>? callerOptions)
    {
        if (Resolve(modelPath) is not { } defaults)
        {
            return callerOptions;
        }

        var merged = new Dictionary<string, string>(defaults, StringComparer.Ordinal);
        if (callerOptions is not null)
        {
            foreach ((string key, string value) in callerOptions)
            {
                merged[key] = value;
            }
        }

        return merged;
    }

    internal static void ApplySessionOptions(SessionOptions options, string? modelPath)
    {
        if (IsConditionalDecoder(modelPath))
        {
            // The production adapter feeds one voice at a time. Making its batch static lets
            // ORT fold squeeze-or-identity If branches whose output ranks TRT cannot merge.
            options.AddFreeDimensionOverrideByName(BatchDimension, 1);
        }
    }
}
