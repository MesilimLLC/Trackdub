using Microsoft.ML.OnnxRuntime;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Inference.Onnx.FaceAnalysis;
using Trackdub.Inference.Onnx.Pool;
using Detector = Trackdub.Inference.Onnx.FaceAnalysis.BlazeFaceOnnxFaceDetector;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class BlazeFaceOnnxFaceDetectorTests
{
    private const float VeryUnlikely = -20f;

    [Fact]
    public void BuildInput_centers_a_wide_frame_and_pads_with_black()
    {
        float[] tensor = Detector.BuildInput(SolidFrame(384, 192, 255, 0, 0));

        Assert.Equal(Detector.InputSize * Detector.InputSize * 3, tensor.Length);
        Assert.Equal([-1f, -1f, -1f], Pixel(tensor, 96, 10));
        Assert.Equal([1f, -1f, -1f], Pixel(tensor, 96, 96));
        Assert.Equal([-1f, -1f, -1f], Pixel(tensor, 96, 181));
    }

    [Theory]
    [InlineData(1920, 1080)]
    [InlineData(704, 1280)]
    [InlineData(100, 100)]
    public void ToSourceFrame_maps_the_input_center_to_the_frame_center(int width, int height)
    {
        var detection = new Detector.Detection(0.9f, 96, 96, 19.2f, 19.2f, 90, 90, 102, 90);

        FaceDetectionResult result = Detector.ToSourceFrame(detection, Detector.Letterbox.For(width, height));

        FaceRegion face = Assert.IsType<FaceRegion>(result.PrimaryFace);
        Assert.Equal(width / 2d, face.X + (face.Width / 2d), 2);
        Assert.Equal(height / 2d, face.Y + (face.Height / 2d), 2);
        Assert.Equal(Math.Max(width, height) / 10d, face.Width, 2);
        Assert.Equal(0d, result.EyeLineRollDegrees, 3);
    }

    [Fact]
    public void ToSourceFrame_reports_a_clockwise_tilt_as_positive_roll()
    {
        var detection = new Detector.Detection(0.9f, 96, 96, 20, 20, 90, 90, 100, 100);

        Assert.Equal(45d, Detector.ToSourceFrame(detection, Detector.Letterbox.For(192, 192)).EyeLineRollDegrees, 3);
    }

    [Fact]
    public void DecodePrimaryFace_picks_the_best_face_and_blends_only_its_overlaps()
    {
        (float[] regressors, float[] logits) = EmptyOutput();
        PutFace(regressors, logits, row: 10, column: 10, logit: 3f, size: 40f);
        PutFace(regressors, logits, row: 10, column: 11, logit: 3f, size: 40f);
        PutFace(regressors, logits, row: 40, column: 40, logit: 1f, size: 30f);

        Detector.Detection face = Assert.NotNull(Detector.DecodePrimaryFace(regressors, logits));

        Assert.Equal(Detector.Sigmoid(3f), face.Score, 5);
        Assert.Equal(44f, face.CenterX, 3);
        Assert.Equal(42f, face.CenterY, 3);
        Assert.Equal(40f, face.Width, 3);
        Assert.Equal(34f, face.LeftEyeX, 3);
        Assert.Equal(54f, face.RightEyeX, 3);
    }

    [Fact]
    public void Single_face_mode_rejects_a_second_confident_disjoint_face_but_accepts_overlap()
    {
        (float[] regressors, float[] logits) = EmptyOutput();
        PutFace(regressors, logits, row: 10, column: 10, logit: 3f, size: 40f);
        PutFace(regressors, logits, row: 10, column: 11, logit: 3f, size: 40f);
        Assert.NotNull(Detector.DecodePrimaryFace(regressors, logits, requireSingleFace: true));

        PutFace(regressors, logits, row: 40, column: 40, logit: 1f, size: 30f);
        Assert.Null(Detector.DecodePrimaryFace(regressors, logits, requireSingleFace: true));
        Assert.NotNull(Detector.DecodePrimaryFace(regressors, logits));
    }
    [Fact]
    public void DecodeCandidates_retains_distinct_faces_in_score_order()
    {
        var (regressors, logits) = EmptyOutput();
        PutFace(regressors, logits, 10, 10, 3f, 40f);
        PutFace(regressors, logits, 10, 11, 3f, 40f);
        PutFace(regressors, logits, 40, 40, 1f, 30f);
        var faces = Detector.DecodeCandidates(regressors, logits);
        Assert.Equal(2, faces.Count);
        Assert.Equal(44f, faces[0].CenterX, 3);
        Assert.Equal(162f, faces[1].CenterX, 3);
    }

    [Fact]
    public void DecodePrimaryFace_returns_null_without_a_confident_anchor()
    {
        (float[] regressors, float[] logits) = EmptyOutput();
        PutFace(regressors, logits, row: 5, column: 5, logit: -0.1f, size: 40f);
        logits[0] = float.NaN;

        Assert.Null(Detector.DecodePrimaryFace(regressors, logits));
    }

    [Fact]
    public void StrictCandidateDecodingDistinguishesInvalidModelOutputFromNoFaces()
    {
        (float[] regressors, float[] logits) = EmptyOutput();
        Assert.Empty(Detector.DecodeCandidates(regressors, logits, strictOutput: true));
        logits[0] = 3f;
        Assert.Empty(Detector.DecodeCandidates(regressors, logits));
        Assert.Throws<InvalidDataException>(() => Detector.DecodeCandidates(regressors, logits, strictOutput: true));
        logits[0] = float.NaN;
        Assert.Throws<InvalidDataException>(() => Detector.DecodeCandidates(regressors, logits, strictOutput: true));
    }

    [Fact]
    public void DecodePrimaryFace_rejects_an_unexpected_output_size() =>
        Assert.Throws<InvalidOperationException>(() => Detector.DecodePrimaryFace(new float[16], new float[1]));

    [Fact]
    public async Task DetectPrimaryFaceAsync_two_calls_create_only_one_pooled_session()
    {
        using var pool = new InferenceSessionPool(maxSessions: 2);
        using var model = new FaceAnalysisTestModel();
        int createCount = 0;
        var detector = new Detector(
            new FakeFrameExtractor(), () => model.Path, model.PooledLease(pool, "blazeface-test", () => createCount++));

        // The identity model has no BlazeFace outputs, so this checks session reuse, not detection.
        Assert.False((await detector.DetectPrimaryFaceAsync(FaceAnalysisTestModel.Request, TestContext.Current.CancellationToken)).FaceFound);
        Assert.False((await detector.DetectPrimaryFaceAsync(FaceAnalysisTestModel.Request, TestContext.Current.CancellationToken)).FaceFound);
        Assert.Equal(1, createCount);
    }

    [Fact]
    public async Task DetectFrameAsync_reuses_decoded_frames_without_seeking_or_reopening_sessions()
    {
        using var pool = new InferenceSessionPool(maxSessions: 2);
        using var model = new FaceAnalysisTestModel();
        var frames = new FakeFrameExtractor();
        int createCount = 0;
        var detector = new Detector(frames, () => model.Path, model.PooledLease(pool, "blazeface-frame-test", () => createCount++));
        TurnFrame frame = SolidFrame(4, 4, 1, 2, 3);
        Assert.False((await detector.DetectFrameAsync(frame, TestContext.Current.CancellationToken)).FaceFound);
        Assert.False((await detector.DetectFrameAsync(frame, TestContext.Current.CancellationToken)).FaceFound);
        Assert.Equal(0, frames.CallCount);
        Assert.Equal(1, createCount);
        Assert.False((await detector.DetectFrameAsync(new TurnFrame([], 4, 4), TestContext.Current.CancellationToken)).FaceFound);
    }

    [Fact]
    public async Task DetectPrimaryFaceAsync_propagates_session_lease_cancellation()
    {
        using var cancellation = new CancellationTokenSource();
        var detector = new Detector(new FakeFrameExtractor(), () => "unused.onnx", (_, token) =>
        {
            cancellation.Cancel();
            return Task.FromCanceled<OnnxExecutionSessionFactory.SingleSessionLease>(token);
        });

        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            () => detector.DetectPrimaryFaceAsync(FaceAnalysisTestModel.Request, cancellation.Token));
    }

    [Fact]
    public async Task Without_a_model_file_it_is_unavailable_and_reads_no_frame()
    {
        var frames = new FakeFrameExtractor();
        var detector = new Detector(frames, () => null, sessionLeaseFactory: null);

        Assert.False(detector.IsAvailable);
        Assert.False((await detector.DetectPrimaryFaceAsync(FaceAnalysisTestModel.Request, TestContext.Current.CancellationToken)).FaceFound);
        Assert.Equal(0, frames.CallCount);
    }

    private static (float[] Regressors, float[] Logits) EmptyOutput()
    {
        float[] logits = new float[Detector.AnchorCount];
        Array.Fill(logits, VeryUnlikely);
        return (new float[Detector.AnchorCount * Detector.ValuesPerAnchor], logits);
    }

    private static void PutFace(float[] regressors, float[] logits, int row, int column, float logit, float size)
    {
        int anchor = (row * Detector.GridSize) + column;
        logits[anchor] = logit;
        Span<float> values = regressors.AsSpan(anchor * Detector.ValuesPerAnchor, Detector.ValuesPerAnchor);
        values[2] = size;
        values[3] = size;
        values[4] = -10f;
        values[6] = 10f;
    }

    private static TurnFrame SolidFrame(int width, int height, byte r, byte g, byte b)
    {
        byte[] rgba = new byte[width * height * 4];
        for (int i = 0; i < rgba.Length; i += 4)
        {
            (rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]) = (r, g, b, 255);
        }

        return new TurnFrame(rgba, width, height);
    }

    private static float[] Pixel(float[] tensor, int x, int y) =>
        tensor.AsSpan(((y * Detector.InputSize) + x) * 3, 3).ToArray();
}

internal sealed class FakeFrameExtractor : IVideoFrameExtractor
{
    public int CallCount { get; private set; }

    public Task<FrameExtractionResult> ExtractTurnFramesAsync(
        string videoPath,
        double startSeconds,
        double endSeconds,
        string outputDirectory,
        CancellationToken cancellationToken)
    {
        CallCount++;
        Directory.CreateDirectory(outputDirectory);
        File.WriteAllBytes(Path.Join(outputDirectory, "frame_000001.rgba"), new byte[2 * 2 * 4]);
        return Task.FromResult(new FrameExtractionResult(outputDirectory, 2, 2, 1, 30d));
    }
}

/// <summary>A tiny identity ONNX model on disk, for tests about sessions rather than inference results.</summary>
internal sealed class FaceAnalysisTestModel : IDisposable
{
    private static readonly byte[] IdentityModel =
    [
        0x08, 0x07, 0x3A, 0x3A, 0x0A, 0x10, 0x0A, 0x01, 0x78, 0x12, 0x01, 0x79, 0x22, 0x08,
        0x49, 0x64, 0x65, 0x6E, 0x74, 0x69, 0x74, 0x79, 0x12, 0x04, 0x74, 0x65, 0x73, 0x74,
        0x5A, 0x0F, 0x0A, 0x01, 0x78, 0x12, 0x0A, 0x0A, 0x08, 0x08, 0x01, 0x12, 0x04, 0x0A,
        0x02, 0x08, 0x01, 0x62, 0x0F, 0x0A, 0x01, 0x79, 0x12, 0x0A, 0x0A, 0x08, 0x08, 0x01,
        0x12, 0x04, 0x0A, 0x02, 0x08, 0x01, 0x42, 0x04, 0x0A, 0x00, 0x10, 0x09,
    ];

    public FaceAnalysisTestModel() => File.WriteAllBytes(Path, IdentityModel);

    public static FaceAnalysisRequest Request { get; } = new("video.mp4", TimeSpan.Zero, TimeSpan.FromSeconds(2), null);

    public string Path { get; } = System.IO.Path.Join(System.IO.Path.GetTempPath(), $"face-{Guid.NewGuid():N}.onnx");

    public Func<string, CancellationToken, Task<OnnxExecutionSessionFactory.SingleSessionLease>> PooledLease(
        InferenceSessionPool pool,
        string engineFamily,
        Action onCreate) =>
        (path, cancellationToken) => OnnxExecutionSessionFactory.CreatePooledSingleAsync(
            new OnnxExecutionSessionFactory.PooledSessionRequest
            {
                EngineFamily = engineFamily,
                Provider = ExecutionProviderKind.Cpu,
                CancellationToken = cancellationToken,
                Pool = pool,
                SessionFactory = (_, _) =>
                {
                    onCreate();
                    return new InferenceSession(IdentityModel);
                },
            },
            path);

    public void Dispose() => File.Delete(Path);
}
