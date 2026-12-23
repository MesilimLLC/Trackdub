using Trackdub.Inference.Onnx.EpContext;

namespace Trackdub.Inference.Onnx.Qwen3Asr;

/// <summary>
/// TensorRT options for Qwen3-ASR. Variable mel and KV lengths make CUDA graph capture
/// unsuitable. The bundled 0.6B RTX decoders use separate profiles for prefill and token decode.
/// </summary>
internal static class Qwen3AsrTrtProfiles
{
    // Encoder mel frames: chunks cap at 28s of 16kHz audio (2800 frames at hop 160); 3000 leaves
    // headroom for padding.
    internal static readonly IReadOnlyDictionary<string, string> Encoder = new Dictionary<string, string>
    {
        ["enable_cuda_graph"] = "0",
        ["trt_profile_min_shapes"] = "mel:1x128x1",
        ["trt_profile_max_shapes"] = "mel:1x128x3000",
        ["trt_profile_opt_shapes"] = "mel:1x128x3000",
    };

    // Keep implicit shapes for other exports, whose hidden size or cache layout may differ.
    internal static readonly IReadOnlyDictionary<string, string> Decoder = new Dictionary<string, string>
    {
        ["enable_cuda_graph"] = "0",
    };

    private const string BundledEncoderSha256 = "3c027f880f677615de85e1f6934906e1d5d77624b724096d33accef99c753eed";
    private const string DecomposedEncoderSha256 = "e59104e142e1dcde0a56e7d0a96e5327dcf5320f027e87ef3d05bc2c46bc424a";

    internal static string ResolveRtxEncoderPath(string sourcePath)
    {
        string candidate = Path.Join(Path.GetDirectoryName(sourcePath), "encoder.trt-rtx.onnx");
        try
        {
            if (File.Exists(candidate) &&
                EpContextArtifact.ComputeSha256(sourcePath) == BundledEncoderSha256 &&
                EpContextArtifact.ComputeSha256(candidate) == DecomposedEncoderSha256)
            {
                return candidate;
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            // An unreadable optional encoder should preserve the original provider fallback.
        }

        return sourcePath;
    }

    // Match the manifest-pinned graph hashes so custom exports and optimized variants with
    // different tensor layouts keep their implicit profiles, even under the same model directory.
    private const string BundledDecoderInitSha256 = "9d43df2bd332f039422bcf77b4ddfd09c8d15d334879d4ed316727b0eb06e57f";
    private const string BundledDecoderStepSha256 = "c5bb74a3758cd2e2e1bbb0c0b075b368fcca900a087cf688cf7909576b6c497a";

    internal static IReadOnlyDictionary<string, string> ResolveRtxDecoder(string modelPath)
    {
        try
        {
            return ResolveDecoderProfile(Path.GetFileName(modelPath), EpContextArtifact.ComputeSha256(modelPath));
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return Decoder;
        }
    }

    internal static IReadOnlyDictionary<string, string> ResolveDecoderProfile(string fileName, string sha256) =>
        (fileName.ToLowerInvariant(), sha256) switch
        {
            ("decoder_init.onnx", BundledDecoderInitSha256) => BundledDecoderInit,
            ("decoder_step.onnx", BundledDecoderStepSha256) => BundledDecoderStep,
            _ => Decoder,
        };

    // The 28s chunk cap fits within 390 encoder tokens plus prompt text. Decode adds up to
    // ceil(28 * 12) + 24 tokens, so the past KV cache fits within 880 positions.
    private static readonly IReadOnlyDictionary<string, string> BundledDecoderInit = new Dictionary<string, string>(Decoder)
    {
        ["trt_profile_min_shapes"] = "input_ids:1x16,position_ids:1x16,audio_features:1x1x1024",
        ["trt_profile_opt_shapes"] = "input_ids:1x80,position_ids:1x80,audio_features:1x65x1024",
        ["trt_profile_max_shapes"] = "input_ids:1x512,position_ids:1x512,audio_features:1x390x1024",
    };

    private static readonly IReadOnlyDictionary<string, string> BundledDecoderStep = new Dictionary<string, string>(Decoder)
    {
        ["trt_profile_min_shapes"] = "input_embeds:1x1x1024,position_ids:1x1,past_keys:28x1x8x16x128,past_values:28x1x8x16x128",
        ["trt_profile_opt_shapes"] = "input_embeds:1x1x1024,position_ids:1x1,past_keys:28x1x8x80x128,past_values:28x1x8x80x128",
        ["trt_profile_max_shapes"] = "input_embeds:1x1x1024,position_ids:1x1,past_keys:28x1x8x880x128,past_values:28x1x8x880x128",
    };

    /// <summary>
    /// Resolves the profile for EP-context AOT builds so they bake the same engine the runtime
    /// session would. Gated on the model directory name so unrelated encoder.onnx files elsewhere
    /// keep the default dynamic profile.
    /// </summary>
    internal static IReadOnlyDictionary<string, string>? Resolve(string modelPath)
    {
        string? directory = Path.GetDirectoryName(modelPath);
        if (directory is null
            || directory.Split(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar)
                .All(static part => !part.Contains("qwen3-asr", StringComparison.OrdinalIgnoreCase)))
        {
            return null;
        }

        return Path.GetFileName(modelPath).ToLowerInvariant() switch
        {
            "encoder.onnx" or "encoder.trt-rtx.onnx" => Encoder,
            "decoder_init.onnx" or "decoder_step.onnx" => ResolveRtxDecoder(modelPath),
            _ => null,
        };
    }
}
