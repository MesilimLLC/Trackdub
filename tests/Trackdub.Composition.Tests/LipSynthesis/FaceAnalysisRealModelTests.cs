using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Onnx;
using Trackdub.Inference.Onnx.FaceAnalysis;
using Trackdub.Media.Extraction;

namespace Trackdub.Composition.Tests.LipSynthesis;

/// <summary>
/// Runs the real face models on the lip-synthesis video fixture (a visible, roughly frontal face).
/// Skips unless the models are cached and the fixture is set. Never downloads.
/// </summary>
public sealed class FaceAnalysisRealModelTests(ITestOutputHelper output)
{
    [Fact]
    [Trait("Category", "Integration")]
    public async Task FrontalFaceFixture_PassesEveryQualityGate()
    {
        string? video = Environment.GetEnvironmentVariable(LipSynthesisIntegrationSupport.VideoFixtureEnvVar);
        Assert.SkipUnless(File.Exists(video), $"{LipSynthesisIntegrationSupport.VideoFixtureEnvVar} is not set to a video file.");
        BenchmarkModelPathResolver resolver = BenchmarkModelPathResolver.CreateDefault();
        var frames = new FfmpegVideoFrameExtractor();
        var detector = new BlazeFaceOnnxFaceDetector(resolver, frames);
        var landmarks = new MediaPipeFaceLandmarkProvider(detector, frames, resolver);
        Assert.SkipUnless(detector.IsAvailable && landmarks.IsAvailable, "The MediaPipe face models are not in the model cache.");
        var request = new FaceAnalysisRequest(video!, TimeSpan.FromSeconds(0.5), TimeSpan.FromSeconds(2.5), null);

        FaceDetectionResult face = await detector.DetectPrimaryFaceAsync(request, TestContext.Current.CancellationToken);
        FaceLandmarkResult mesh = await landmarks.DetectLandmarksAsync(request, TestContext.Current.CancellationToken);
        FacePoseEstimate pose = await new PoseFromFaceMeshEstimator(landmarks)
            .EstimatePoseAsync(request, TestContext.Current.CancellationToken);
        output.WriteLine($"{face} {pose}");

        var limits = new LipSynthesisOptions();
        Assert.True(face.FaceFound);
        Assert.InRange(face.Confidence, limits.MinFaceConfidence, 1d);
        Assert.True(mesh is { LandmarksFound: true, IsStable: true, MouthOccluded: false });
        Assert.InRange(Math.Abs(pose.YawDegrees), 0d, limits.MaxYawDegrees);
        Assert.InRange(Math.Abs(pose.PitchDegrees), 0d, limits.MaxPitchDegrees);
    }
}
