using System.Security.Cryptography;
using System.Text.Json;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Inference.Onnx.FaceAnalysis;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class CandidateFaceDecodersTests
{
    [Fact]
    public void Scrfd_UsesTwoCellAnchorsAndStrideScaledDistances()
    {
        float[] scores = new float[32];
        float[] distances = new float[128];
        scores[10] = .9f;
        distances[40] = 1;
        distances[41] = 2;
        distances[42] = 3;
        distances[43] = 4;
        var face = Assert.Single(CandidateFaceDecoders.DecodeScrfd(32, 32, 8, scores, distances, .5, .5));
        Assert.NotNull(face.PrimaryFace);
        Assert.Equal(0, face.PrimaryFace.X, 3);
        Assert.Equal(-16, face.PrimaryFace.Y, 3);
        Assert.Equal(64, face.PrimaryFace.Width, 3);
        Assert.Equal(96, face.PrimaryFace.Height, 3);
        Assert.Throws<InvalidDataException>(() => CandidateFaceDecoders.DecodeScrfd(32, 32, 8, [float.NaN], [], 1, 1));
    }

    [Fact]
    public void Scrfd_ScalesXAndYIndependently()
    {
        float[] scores = new float[32];
        float[] distances = new float[128];
        scores[10] = .9f;
        distances[40] = 1;
        distances[41] = 2;
        distances[42] = 3;
        distances[43] = 4;
        var face = Assert.Single(CandidateFaceDecoders.DecodeScrfd(32, 32, 8, scores, distances, 1, .5));
        Assert.NotNull(face.PrimaryFace);
        Assert.Equal(0, face.PrimaryFace.X, 3);
        Assert.Equal(-16, face.PrimaryFace.Y, 3);
        Assert.Equal(32, face.PrimaryFace.Width, 3);
        Assert.Equal(96, face.PrimaryFace.Height, 3);
    }

    [Fact]
    public void YuNet_UsesGeometricMeanAndExponentialBoxSize()
    {
        float[] classes = new float[16], objects = new float[16], boxes = new float[64], keypoints = new float[160];
        classes[5] = .99f;
        objects[5] = .99f;
        boxes[20] = .5f;
        boxes[21] = .5f;
        var face = Assert.Single(CandidateFaceDecoders.DecodeYuNet(32, 32, 8, classes, objects, boxes, keypoints, .5, .5));
        Assert.NotNull(face.PrimaryFace);
        Assert.Equal(16, face.PrimaryFace.X, 3);
        Assert.Equal(16, face.PrimaryFace.Y, 3);
        Assert.Equal(16, face.PrimaryFace.Width, 3);
        Assert.Equal(16, face.PrimaryFace.Height, 3);
        objects[5] = .5f;
        Assert.Empty(CandidateFaceDecoders.DecodeYuNet(32, 32, 8, classes, objects, boxes, keypoints, .5, .5));
    }

    [Fact]
    public void MetrikaSmall_UsesPointFiveScoreThresholdAndValidatesUnusedKeypoints()
    {
        float[] classes = new float[16], objects = new float[16], boxes = new float[64], keypoints = new float[160];
        classes[5] = .5f;
        objects[5] = .5f;
        boxes[20] = .5f;
        boxes[21] = .5f;
        var face = Assert.Single(CandidateFaceDecoders.DecodeYuNet(
            32, 32, 8, classes, objects, boxes, keypoints, 1, 1,
            CandidateFaceDecoders.YuNetDecodeProfile.MetrikaSmall));
        Assert.NotNull(face.PrimaryFace);
        Assert.Equal(8, face.PrimaryFace.X, 3);
        Assert.Equal(8, face.PrimaryFace.Y, 3);
        Assert.Equal(8, face.PrimaryFace.Width, 3);
        Assert.Equal(8, face.PrimaryFace.Height, 3);
        Assert.Empty(CandidateFaceDecoders.DecodeYuNet(
            32, 32, 8, classes, objects, boxes, keypoints, 1, 1,
            CandidateFaceDecoders.YuNetDecodeProfile.OpenCvYuNet));
        keypoints[50] = float.NaN;
        Assert.Throws<InvalidDataException>(() => CandidateFaceDecoders.DecodeYuNet(
            32, 32, 8, classes, objects, boxes, keypoints, 1, 1,
            CandidateFaceDecoders.YuNetDecodeProfile.MetrikaSmall));
    }

    [Fact]
    public void MetrikaSmall_MapsNonZeroStrideBoxesInSourcePixels()
    {
        float[] classes = new float[16], objects = new float[16], boxes = new float[64], keypoints = new float[160];
        classes[5] = .8f;
        objects[5] = .7f;
        boxes[20] = .25f;
        boxes[21] = .5f;
        var face = Assert.Single(CandidateFaceDecoders.DecodeYuNet(
            32, 32, 8, classes, objects, boxes, keypoints, 1, 1,
            CandidateFaceDecoders.YuNetDecodeProfile.MetrikaSmall));
        Assert.NotNull(face.PrimaryFace);
        Assert.Equal(6, face.PrimaryFace.X, 3);
        Assert.Equal(8, face.PrimaryFace.Y, 3);
        Assert.Equal(8, face.PrimaryFace.Width, 3);
        Assert.Equal(8, face.PrimaryFace.Height, 3);
    }

    [Fact]
    public void MetrikaSmall_InputPadsOriginalBgrFrameBottomAndRight()
    {
        const int width = 100, height = 70, paddedWidth = 128, paddedHeight = 96;
        byte[] rgba = new byte[width * height * 4];
        rgba[0] = 1;
        rgba[1] = 2;
        rgba[2] = 3;
        rgba[3] = 255;
        var input = CandidateOnnxFaceDetector.BuildInput(
            new TurnFrame(rgba, width, height), CandidateDetectorProfile.MetrikaYuNetPadded);
        int plane = paddedWidth * paddedHeight;
        Assert.Equal(paddedWidth, input.Width);
        Assert.Equal(paddedHeight, input.Height);
        Assert.Equal(1, input.ScaleX);
        Assert.Equal(1, input.ScaleY);
        Assert.Equal(3, input.Pixels[0]);
        Assert.Equal(2, input.Pixels[plane]);
        Assert.Equal(1, input.Pixels[2 * plane]);
        Assert.Equal(0, input.Pixels[100]);
        Assert.Equal(0, input.Pixels[70 * paddedWidth]);
        Assert.Equal(0, input.Pixels[plane + 100]);
    }

    [Fact]
    public void MetrikaSmall_SuppressionUsesTopKAndIntegerBoxIou()
    {
        var faces = new[]
        {
            new FaceDetectionResult(true, .9, new FaceRegion(0, 0, 10, 10)),
            new FaceDetectionResult(true, .8, new FaceRegion(5, 0, 10, 10)),
            new FaceDetectionResult(true, .7, new FaceRegion(100, 100, 10, 10)),
        };
        Assert.Single(CandidateFaceDecoders.Suppress(faces, .45, 1, false, 1, 1));
        Assert.Equal(3, CandidateFaceDecoders.Suppress(faces, .45, 5000, false, 1, 1).Count);
        Assert.Equal(2, CandidateFaceDecoders.Suppress(faces, .3, 5000, false, 1, 1).Count);
    }

    [Theory]
    [InlineData("metrika-scrfd", "scrfd", "metrika-labs/FaceDetector-medium/model.onnx", "e889c2c549dd275d81243a82b505db3ed4240ec3f2f3b1eb46eb847dcf3c3bdd")]
    [InlineData("opencv-yunet", "yunet", "opencv/yunet/face_detection_yunet_2023mar.onnx", "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4")]
    public async Task PinnedModel_ReferenceParity(string family, string referenceName, string relativeModel, string hash)
    {
        string? fixtures = Environment.GetEnvironmentVariable("TRACKDUB_TEST_FACE_PARITY_FIXTURES");
        string? modelCache = Environment.GetEnvironmentVariable("TRACKDUB_TEST_FACE_PARITY_CACHE");
        Assert.SkipWhen(string.IsNullOrEmpty(fixtures) || string.IsNullOrEmpty(modelCache), "Set both verified face parity paths.");
        string modelPath = Path.Join(modelCache, relativeModel);
        using (var model = File.OpenRead(modelPath))
            Assert.Equal(hash, Convert.ToHexString(SHA256.HashData(model)).ToLowerInvariant());
        using var doc = JsonDocument.Parse(File.ReadAllBytes(Path.Join(fixtures, "cases.json")));
        foreach (var row in doc.RootElement.EnumerateArray())
        {
            byte[] rgba = File.ReadAllBytes(Path.Join(fixtures, row.GetProperty("frame").GetString()!));
            Assert.Equal(row.GetProperty("sha256").GetString(), Convert.ToHexString(SHA256.HashData(rgba)).ToLowerInvariant());
            var actual = await CandidateOnnxFaceDetector.DetectAsync(new TurnFrame(rgba, row.GetProperty("width").GetInt32(), row.GetProperty("height").GetInt32()), modelPath, family, TestContext.Current.CancellationToken);
            var refs = row.GetProperty(referenceName).EnumerateArray().OrderByDescending(x => x.GetProperty("score").GetDouble()).ToArray();
            Assert.True(refs.Length == actual.Count, $"{family} {row.GetProperty("frame")} expected {refs.Length} got {actual.Count}");
            for (int i = 0; i < refs.Length; i++)
            {
                var expected = refs[i];
                var face = Assert.IsType<Trackdub.Domain.LipSynthesis.FaceRegion>(actual[i].PrimaryFace);
                double error = new[] { Math.Abs(face.X - expected.GetProperty("x").GetDouble()), Math.Abs(face.Y - expected.GetProperty("y").GetDouble()), Math.Abs(face.Width - expected.GetProperty("w").GetDouble()), Math.Abs(face.Height - expected.GetProperty("h").GetDouble()) }.Max();
                Assert.True(error <= 3.0, $"{family} {row.GetProperty("frame")} box error {error:F3} px");
                Assert.InRange(Math.Abs(actual[i].Confidence - expected.GetProperty("score").GetDouble()), 0, .025);
            }
        }
    }
}
