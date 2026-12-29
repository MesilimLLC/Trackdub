using System.Security.Cryptography;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Onnx.FaceAnalysis;

/// <summary>Manifest identities and file names of the face models that gate lip synthesis.</summary>
internal static class FaceAnalysisModelPaths
{
    public const string DetectorModelId = "MediaPipe/blaze-face-full-range";
    public const string DetectorEngineFamily = "mediapipe-blazeface";
    public const string DetectorFileName = "blaze_face_full_range.onnx";

    public const string LandmarkModelId = "MediaPipe/face-landmarks-detector";
    public const string LandmarkEngineFamily = "mediapipe-face-landmarks";
    public const string LandmarkFileName = "face_landmarks_detector.onnx";

    public static string? ResolveDetector(BenchmarkModelPathResolver resolver) =>
        Resolve(resolver, DetectorModelId, DetectorFileName);

    public static string? ResolveLandmarks(BenchmarkModelPathResolver resolver) =>
        Resolve(resolver, LandmarkModelId, LandmarkFileName);

    internal static string RequirePinnedCompanion(BundledModelManifestRegistry registry, string modelId,
        string fileName, string? path)
    {
        if (path is null || !registry.TryResolve(modelId, out var resolved) || resolved is null ||
            !resolved.Entry.CommercialAllowed || !resolved.Entry.CommercialSafeMode ||
            !resolved.Entry.DownloadFileHashes.TryGetValue(fileName, out string? expected))
            throw new InvalidOperationException($"The approved MediaPipe companion is unavailable: {modelId}.");
        using var stream = File.OpenRead(path);
        if (!Convert.ToHexString(SHA256.HashData(stream)).Equals(expected, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException($"The MediaPipe companion SHA-256 does not match its manifest: {modelId}.");
        return path;
    }

    public static bool IsPresent(Func<string?> modelPathProvider)
    {
        try
        {
            return modelPathProvider() is not null;
        }
        catch
        {
            return false;
        }
    }

    private static string? Resolve(BenchmarkModelPathResolver resolver, string modelId, string fileName)
    {
        BenchmarkModelResolutionResult discovery = resolver.Discover(modelId);
        if (!string.IsNullOrWhiteSpace(discovery.Error) || discovery.Candidates.Count == 0)
        {
            return null;
        }

        BenchmarkModelCandidate candidate = discovery.Candidates[0];
        string? modelRoot = candidate.RootDirectory ?? Path.GetDirectoryName(candidate.ModelPath);
        if (string.IsNullOrEmpty(modelRoot))
        {
            return null;
        }

        string modelPath = Path.Join(modelRoot, fileName);
        return File.Exists(modelPath) ? modelPath : null;
    }
}
