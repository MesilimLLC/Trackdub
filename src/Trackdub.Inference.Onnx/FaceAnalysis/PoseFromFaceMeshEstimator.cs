using Trackdub.Contracts.Pipeline;

namespace Trackdub.Inference.Onnx.FaceAnalysis;

/// <summary>
/// Head pose from the MediaPipe face mesh, with no extra model. Yaw and pitch are the depth slopes of the
/// cheek-to-cheek and forehead-to-chin axes. Positive yaw faces image right; positive pitch looks up.
/// </summary>
public sealed class PoseFromFaceMeshEstimator(IFaceLandmarkProvider landmarkProvider) : IFacePoseEstimator
{
    public bool IsAvailable => landmarkProvider.IsAvailable;

    public async Task<FacePoseEstimate> EstimatePoseAsync(
        FaceAnalysisRequest request,
        CancellationToken cancellationToken)
    {
        FaceLandmarkResult result = await landmarkProvider
            .DetectLandmarksAsync(request, cancellationToken)
            .ConfigureAwait(false);

        // Without a mesh the pose is unknown; the landmark gate that follows skips the turn.
        if (!result.LandmarksFound
            || result.LandmarkPoints is not { Count: MediaPipeFaceLandmarkProvider.LandmarkCount } points
            || result.LandmarkDepths is not { Count: MediaPipeFaceLandmarkProvider.LandmarkCount } depths)
        {
            return new FacePoseEstimate(YawDegrees: 0d, PitchDegrees: 0d, RollDegrees: 0d);
        }

        (float X, float Y) leftEye = points[FaceMeshTopology.EyeOuterLeft];
        (float X, float Y) rightEye = points[FaceMeshTopology.EyeOuterRight];
        return new FacePoseEstimate(
            YawDegrees: DepthSlopeDegrees(points, depths, FaceMeshTopology.FaceSideLeft, FaceMeshTopology.FaceSideRight),
            PitchDegrees: DepthSlopeDegrees(points, depths, FaceMeshTopology.Chin, FaceMeshTopology.ForeheadTop),
            RollDegrees: ToDegrees(Math.Atan2(rightEye.Y - leftEye.Y, rightEye.X - leftEye.X)));
    }

    private static double DepthSlopeDegrees(
        IReadOnlyList<(float X, float Y)> points,
        IReadOnlyList<float> depths,
        int from,
        int to)
    {
        double dx = points[to].X - points[from].X;
        double dy = points[to].Y - points[from].Y;
        return ToDegrees(Math.Atan2(depths[to] - depths[from], Math.Sqrt((dx * dx) + (dy * dy))));
    }

    private static double ToDegrees(double radians) => radians * (180d / Math.PI);
}
