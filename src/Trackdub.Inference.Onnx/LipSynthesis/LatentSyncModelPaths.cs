namespace Trackdub.Inference.Onnx.LipSynthesis;

/// <summary>
/// Model path helpers for LatentSync.
/// Paths are resolved dynamically via BenchmarkModelPathResolver.Discover(), not hardcoded;
/// helper methods validate existence and build platform-agnostic paths from model root.
/// </summary>
internal static class LatentSyncModelPaths
{
    public const string EngineFamily = "latentsync-diffusion";
    public const string ManifestAlias = "latentsync";
    public const string ModelId = "ByteDance/LatentSync-1.6";

    public static string UNetPath(string modelRoot) =>
        Path.Join(modelRoot, "unet.onnx");

    public static string VaeEncoderPath(string modelRoot) =>
        Path.Join(modelRoot, "vae_encoder.onnx");

    public static string VaeDecoderPath(string modelRoot) =>
        Path.Join(modelRoot, "vae_decoder.onnx");

    public static string WhisperEncoderPath(string modelRoot) =>
        Path.Join(modelRoot, "whisper_encoder.onnx");

    public static bool AreLatentSyncFilesPresent(string modelRoot) =>
        Directory.Exists(modelRoot) &&
        File.Exists(UNetPath(modelRoot)) &&
        File.Exists(VaeEncoderPath(modelRoot)) &&
        File.Exists(VaeDecoderPath(modelRoot)) &&
        File.Exists(WhisperEncoderPath(modelRoot));
}
