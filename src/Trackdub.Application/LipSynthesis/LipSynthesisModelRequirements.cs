namespace Trackdub.Application.LipSynthesis;

/// <summary>
/// Manifest aliases required by the M23 lip-synthesis stage in addition to the primary LatentSync bundle.
/// </summary>
public static class LipSynthesisModelRequirements
{
    public const string FaceDetectorManifestAlias = "MediaPipe/blaze-face-full-range";
    public const string FaceLandmarksManifestAlias = "MediaPipe/face-landmarks-detector";

    public static readonly IReadOnlyList<string> CompanionManifestAliases =
    [
        FaceDetectorManifestAlias,
        FaceLandmarksManifestAlias
    ];
}
