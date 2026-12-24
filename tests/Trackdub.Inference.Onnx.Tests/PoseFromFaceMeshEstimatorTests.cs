using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Onnx.FaceAnalysis;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class PoseFromFaceMeshEstimatorTests
{
    private const int MeshSize = 478;

    [Fact]
    public async Task A_level_frontal_face_has_no_rotation()
    {
        FacePoseEstimate pose = await EstimateAsync(new float[MeshSize]);

        Assert.Equal(0d, pose.YawDegrees, 3);
        Assert.Equal(0d, pose.PitchDegrees, 3);
        Assert.Equal(0d, pose.RollDegrees, 3);
    }

    [Fact]
    public async Task Yaw_is_positive_when_the_image_right_cheek_is_farther_away()
    {
        float[] depths = new float[MeshSize];
        depths[FaceMeshTopology.FaceSideLeft] = -50f;
        depths[FaceMeshTopology.FaceSideRight] = 50f;

        FacePoseEstimate pose = await EstimateAsync(depths);

        Assert.Equal(45d, pose.YawDegrees, 3);
        Assert.Equal(0d, pose.PitchDegrees, 3);
    }

    [Fact]
    public async Task Pitch_is_positive_when_the_forehead_is_farther_away()
    {
        float[] depths = new float[MeshSize];
        depths[FaceMeshTopology.ForeheadTop] = 120f;

        Assert.Equal(45d, (await EstimateAsync(depths)).PitchDegrees, 3);
    }

    [Fact]
    public async Task Roll_follows_the_eye_line()
    {
        (float X, float Y)[] points = FrontalPoints();
        points[FaceMeshTopology.EyeOuterRight] = (70f, 80f);

        Assert.Equal(45d, (await EstimateAsync(new float[MeshSize], points)).RollDegrees, 3);
    }

    [Theory]
    [InlineData(106)]
    [InlineData(500)]
    public async Task Other_landmark_layouts_are_not_interpreted(int count)
    {
        float[] depths = new float[count];
        Array.Fill(depths, 50f);
        depths[0] = 0f;

        FacePoseEstimate pose = await EstimateAsync(depths, new (float X, float Y)[count]);

        Assert.Equal(new FacePoseEstimate(0d, 0d, 0d), pose);
    }

    private static Task<FacePoseEstimate> EstimateAsync(float[] depths, (float X, float Y)[]? points = null)
    {
        points ??= FrontalPoints();
        var provider = new StubLandmarks(new FaceLandmarkResult(true, true, false, points.Length, points, depths));
        return new PoseFromFaceMeshEstimator(provider)
            .EstimatePoseAsync(FaceAnalysisTestModel.Request, TestContext.Current.CancellationToken);
    }

    private static (float X, float Y)[] FrontalPoints()
    {
        var points = new (float X, float Y)[MeshSize];
        points[FaceMeshTopology.FaceSideLeft] = (0f, 50f);
        points[FaceMeshTopology.FaceSideRight] = (100f, 50f);
        points[FaceMeshTopology.ForeheadTop] = (50f, 0f);
        points[FaceMeshTopology.Chin] = (50f, 120f);
        points[FaceMeshTopology.EyeOuterLeft] = (30f, 40f);
        points[FaceMeshTopology.EyeOuterRight] = (70f, 40f);
        return points;
    }

    private sealed class StubLandmarks(FaceLandmarkResult result) : IFaceLandmarkProvider
    {
        public bool IsAvailable => true;

        public Task<FaceLandmarkResult> DetectLandmarksAsync(FaceAnalysisRequest request, CancellationToken cancellationToken) =>
            Task.FromResult(result);
    }
}
