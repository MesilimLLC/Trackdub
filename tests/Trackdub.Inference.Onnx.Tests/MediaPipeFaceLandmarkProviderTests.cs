using Trackdub.Contracts.Pipeline;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Inference.Onnx.FaceAnalysis;
using Trackdub.Inference.Onnx.Pool;
using Provider = Trackdub.Inference.Onnx.FaceAnalysis.MediaPipeFaceLandmarkProvider;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class MediaPipeFaceLandmarkProviderTests
{
    private const float Present = 10f;

    [Fact]
    public void FaceCrop_is_a_square_one_and_a_half_times_the_longer_side()
    {
        Provider.FaceCrop crop = Provider.FaceCrop.Around(new FaceRegion(100, 200, 80, 100), rollDegrees: 0);

        Assert.Equal(150f, crop.Side, 3);
        AssertPoint((140f, 250f), crop.ToSource(128, 128));
        AssertPoint((65f, 175f), crop.ToSource(0, 0));
    }

    [Fact]
    public void FaceCrop_turns_with_the_eye_line()
    {
        Provider.FaceCrop crop = Provider.FaceCrop.Around(new FaceRegion(0, 0, 100, 100), rollDegrees: 90);

        // Moving right in the levelled crop means moving down a face that is tilted a quarter turn clockwise.
        AssertPoint((50f, 125f), crop.ToSource(256, 128));
    }

    [Fact]
    public void BuildInput_scales_rgb_to_unit_range_and_pads_outside_the_frame_with_black()
    {
        byte[] white = new byte[10 * 10 * 4];
        Array.Fill(white, (byte)255);
        float[] tensor = Provider.BuildInput(
            new TurnFrame(white, 10, 10), Provider.FaceCrop.Around(new FaceRegion(0, 0, 10, 10), 0));

        Assert.Equal(0f, tensor[0]);
        Assert.Equal(1f, tensor[((128 * Provider.InputSize) + 128) * 3], 4);
    }

    [Fact]
    public void ToResult_maps_points_and_depths_to_source_pixels()
    {
        FaceLandmarkResult result = Provider.ToResult(Mesh(), Present, new Provider.FaceCrop(500, 400, 512, 0));

        Assert.True(result.LandmarksFound);
        Assert.True(result.IsStable);
        Assert.False(result.MouthOccluded);
        Assert.Equal(478, result.LandmarkCount);
        AssertPoint((344f, 400f), result.LandmarkPoints![FaceMeshTopology.FaceSideLeft]);
        Assert.Equal(20f, result.LandmarkDepths![FaceMeshTopology.FaceSideLeft], 3);
    }

    [Theory]
    [InlineData(-1f)]
    [InlineData(float.NaN)]
    public void ToResult_reports_nothing_when_the_model_sees_no_face(float presenceLogit) =>
        Assert.False(Provider.ToResult(Mesh(), presenceLogit, new Provider.FaceCrop(0, 0, 256, 0)).LandmarksFound);

    [Fact]
    public void ToResult_reports_nothing_for_non_finite_landmarks()
    {
        float[] mesh = Mesh();
        mesh[7] = float.NaN;

        Assert.False(Provider.ToResult(mesh, Present, new Provider.FaceCrop(0, 0, 256, 0)).LandmarksFound);
    }

    [Fact]
    public void ToResult_flags_a_collapsed_mesh_and_a_collapsed_mouth()
    {
        var crop = new Provider.FaceCrop(0, 0, 256, 0);
        float[] collapsedMouth = Mesh();
        Set(collapsedMouth, FaceMeshTopology.MouthCornerLeft, 127, 160, 0);
        Set(collapsedMouth, FaceMeshTopology.MouthCornerRight, 129, 160, 0);

        Assert.True(Provider.ToResult(collapsedMouth, Present, crop).MouthOccluded);
        Assert.False(Provider.ToResult(new float[478 * 3], Present, crop).IsStable);
    }

    [Fact]
    public async Task DetectLandmarksAsync_reuses_one_pooled_session()
    {
        using var pool = new InferenceSessionPool(maxSessions: 2);
        using var model = new FaceAnalysisTestModel();
        int createCount = 0;
        var provider = new Provider(
            new StubDetector(), new FakeFrameExtractor(), () => model.Path,
            model.PooledLease(pool, "face-landmarks-test", () => createCount++));

        Assert.False((await provider.DetectLandmarksAsync(FaceAnalysisTestModel.Request, TestContext.Current.CancellationToken)).LandmarksFound);
        Assert.False((await provider.DetectLandmarksAsync(FaceAnalysisTestModel.Request, TestContext.Current.CancellationToken)).LandmarksFound);
        Assert.Equal(1, createCount);
    }

    [Fact]
    public async Task DetectFrameAsync_uses_provided_face_and_pixels_without_extraction()
    {
        using var pool = new InferenceSessionPool(maxSessions: 2);
        using var model = new FaceAnalysisTestModel();
        var frames = new FakeFrameExtractor();
        int createCount = 0;
        var provider = new Provider(new StubDetector(), frames, () => model.Path,
            model.PooledLease(pool, "face-landmarks-frame-test", () => createCount++));
        var frame = new TurnFrame(new byte[4 * 4 * 4], 4, 4);
        var face = new FaceDetectionResult(true, 0.9, new FaceRegion(0, 0, 4, 4));
        Assert.False((await provider.DetectFrameAsync(frame, face, TestContext.Current.CancellationToken)).LandmarksFound);
        Assert.False((await provider.DetectFrameAsync(frame, face, TestContext.Current.CancellationToken)).LandmarksFound);
        Assert.Equal(0, frames.CallCount);
        Assert.Equal(1, createCount);
    }

    [Fact]
    public async Task DetectLandmarksAsync_propagates_session_lease_cancellation()
    {
        using var cancellation = new CancellationTokenSource();
        var provider = new Provider(new StubDetector(), new FakeFrameExtractor(), () => "unused.onnx", (_, token) =>
        {
            cancellation.Cancel();
            return Task.FromCanceled<OnnxExecutionSessionFactory.SingleSessionLease>(token);
        });

        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            () => provider.DetectLandmarksAsync(FaceAnalysisTestModel.Request, cancellation.Token));
    }

    private static float[] Mesh()
    {
        float[] mesh = new float[478 * 3];
        for (int i = 0; i < 478; i++)
        {
            Set(mesh, i, 128, 128, 0);
        }

        Set(mesh, FaceMeshTopology.FaceSideLeft, 50, 128, 10);
        Set(mesh, FaceMeshTopology.FaceSideRight, 206, 128, 10);
        Set(mesh, FaceMeshTopology.ForeheadTop, 128, 40, 0);
        Set(mesh, FaceMeshTopology.Chin, 128, 210, 0);
        Set(mesh, FaceMeshTopology.MouthCornerLeft, 100, 160, 0);
        Set(mesh, FaceMeshTopology.MouthCornerRight, 156, 160, 0);
        return mesh;
    }

    private static void Set(float[] mesh, int index, float x, float y, float z) =>
        (mesh[index * 3], mesh[(index * 3) + 1], mesh[(index * 3) + 2]) = (x, y, z);

    private static void AssertPoint((float X, float Y) expected, (float X, float Y) actual)
    {
        Assert.Equal(expected.X, actual.X, 2);
        Assert.Equal(expected.Y, actual.Y, 2);
    }

    private sealed class StubDetector : IFaceDetector
    {
        public bool IsAvailable => true;

        public Task<FaceDetectionResult> DetectPrimaryFaceAsync(FaceAnalysisRequest request, CancellationToken cancellationToken) =>
            Task.FromResult(new FaceDetectionResult(true, 0.9, new FaceRegion(0, 0, 2, 2)));
    }
}
