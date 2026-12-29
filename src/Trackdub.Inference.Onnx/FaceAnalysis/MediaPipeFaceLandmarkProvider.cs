using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Contracts.Diagnostics;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Domain.LipSynthesis;

namespace Trackdub.Inference.Onnx.FaceAnalysis;

/// <summary>
/// MediaPipe Face Landmarker mesh: 478 points with relative depth (Google, Apache-2.0).
/// Points are in source-frame pixels. IsAvailable is false until the model file is present.
/// </summary>
public sealed class MediaPipeFaceLandmarkProvider : IFaceLandmarkProvider
{
    internal const int InputSize = 256;
    internal const int LandmarkCount = 478;
    private const float RoiScale = 1.5f;
    private const float PresenceThreshold = 0.5f;
    private const float MinMeshSpan = 0.10f;
    private const float MinMouthToFaceWidth = 0.10f;
    private const string LandmarksOutput = "Identity";
    private const string PresenceOutput = "Identity_1";

    private readonly IFaceDetector faceDetector;
    private readonly IVideoFrameExtractor frameExtractor;
    private readonly Func<string?> modelPathProvider;
    private readonly Func<string, CancellationToken, Task<OnnxExecutionSessionFactory.SingleSessionLease>> sessionLeaseFactory;

    public MediaPipeFaceLandmarkProvider(
        IFaceDetector faceDetector,
        IVideoFrameExtractor frameExtractor,
        BenchmarkModelPathResolver modelPathResolver)
        : this(faceDetector, frameExtractor, () => FaceAnalysisModelPaths.ResolveLandmarks(modelPathResolver), sessionLeaseFactory: null)
    {
        ArgumentNullException.ThrowIfNull(modelPathResolver);
    }

    internal MediaPipeFaceLandmarkProvider(
        IFaceDetector faceDetector,
        IVideoFrameExtractor frameExtractor,
        Func<string?> modelPathProvider,
        Func<string, CancellationToken, Task<OnnxExecutionSessionFactory.SingleSessionLease>>? sessionLeaseFactory)
    {
        this.faceDetector = faceDetector ?? throw new ArgumentNullException(nameof(faceDetector));
        this.frameExtractor = frameExtractor ?? throw new ArgumentNullException(nameof(frameExtractor));
        this.modelPathProvider = modelPathProvider ?? throw new ArgumentNullException(nameof(modelPathProvider));
        this.sessionLeaseFactory = sessionLeaseFactory ?? CreatePooledSessionLeaseAsync;
    }

    public bool IsAvailable => FaceAnalysisModelPaths.IsPresent(modelPathProvider);

    public async Task<FaceLandmarkResult> DetectLandmarksAsync(
        FaceAnalysisRequest request,
        CancellationToken cancellationToken)
    {
        string? modelPath = modelPathProvider();
        if (modelPath is null)
        {
            return NoLandmarks;
        }

        FaceDetectionResult face = await faceDetector.DetectPrimaryFaceAsync(request, cancellationToken).ConfigureAwait(false);
        if (!face.FaceFound || face.PrimaryFace is not { Width: > 0, Height: > 0 } region)
        {
            return NoLandmarks;
        }

        try
        {
            TurnFrame? frame = await TurnFrame.ExtractMidpointAsync(frameExtractor, request, cancellationToken).ConfigureAwait(false);
            if (frame is null)
            {
                return NoLandmarks;
            }

            return await DetectFrameCoreAsync(frame, region, face.EyeLineRollDegrees, modelPath, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            return NoLandmarks;
        }
    }

    /// <summary>Analyze the same decoded frame and detection; avoid a second video seek or face detection.</summary>
    internal async Task<FaceLandmarkResult> DetectFrameAsync(
        TurnFrame frame, FaceDetectionResult face, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        string? modelPath = modelPathProvider();
        if (modelPath is null || !frame.HasValidPixels ||
            !face.FaceFound || face.PrimaryFace is not { Width: > 0, Height: > 0 } region)
            return NoLandmarks;
        try
        {
            return await DetectFrameCoreAsync(frame, region, face.EyeLineRollDegrees, modelPath, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            return NoLandmarks;
        }
    }

    internal async Task<FaceLandmarkResult> DetectFrameCoreAsync(
        TurnFrame frame, FaceRegion region, double eyeLineRollDegrees, string modelPath, CancellationToken cancellationToken)
    {
        if (!frame.HasValidPixels)
            return NoLandmarks;
        FaceCrop crop = FaceCrop.Around(region, eyeLineRollDegrees);
        using OnnxExecutionSessionFactory.SingleSessionLease lease =
            await sessionLeaseFactory(modelPath, cancellationToken).ConfigureAwait(false);
        var input = new DenseTensor<float>(BuildInput(frame, crop), [1, InputSize, InputSize, 3]);
        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> outputs = lease.Session.Run(
            [NamedOnnxValue.CreateFromTensor(lease.Session.InputMetadata.Keys.First(), input)],
            [LandmarksOutput, PresenceOutput]);
        ColdStartCapture.MarkInferenceCompleted("mediapipe:landmarks");

        return ToResult(
            outputs[0].AsEnumerable<float>().ToArray(),
            outputs[1].AsEnumerable<float>().Single(),
            crop);
    }

    internal static float[] BuildInput(TurnFrame frame, FaceCrop crop)
    {
        float[] tensor = new float[InputSize * InputSize * 3];
        Span<float> rgb = stackalloc float[3];
        int index = 0;
        for (int y = 0; y < InputSize; y++)
        {
            for (int x = 0; x < InputSize; x++)
            {
                (float sx, float sy) = crop.ToSource(x + 0.5f, y + 0.5f);
                frame.SampleRgb(sx, sy, rgb);
                tensor[index++] = rgb[0] / 255f;
                tensor[index++] = rgb[1] / 255f;
                tensor[index++] = rgb[2] / 255f;
            }
        }

        return tensor;
    }

    internal static FaceLandmarkResult ToResult(ReadOnlySpan<float> landmarks, float presenceLogit, FaceCrop crop)
    {
        if (landmarks.Length != LandmarkCount * 3)
        {
            throw new InvalidOperationException($"Unexpected face mesh output size: {landmarks.Length}.");
        }

        if (!(BlazeFaceOnnxFaceDetector.Sigmoid(presenceLogit) >= PresenceThreshold))
        {
            return NoLandmarks;
        }

        var points = new (float X, float Y)[LandmarkCount];
        float[] depths = new float[LandmarkCount];
        float minX = float.MaxValue, maxX = float.MinValue, minY = float.MaxValue, maxY = float.MinValue;
        for (int i = 0; i < LandmarkCount; i++)
        {
            float x = landmarks[i * 3];
            float y = landmarks[(i * 3) + 1];
            float z = landmarks[(i * 3) + 2];
            if (!float.IsFinite(x) || !float.IsFinite(y) || !float.IsFinite(z))
            {
                return NoLandmarks;
            }

            points[i] = crop.ToSource(x, y);
            depths[i] = z * crop.Side / InputSize;
            minX = Math.Min(minX, x);
            maxX = Math.Max(maxX, x);
            minY = Math.Min(minY, y);
            maxY = Math.Max(maxY, y);
        }

        float width = maxX - minX;
        float mouthWidth = MathF.Sqrt(
            Squared(landmarks, FaceMeshTopology.MouthCornerLeft, FaceMeshTopology.MouthCornerRight, 0)
            + Squared(landmarks, FaceMeshTopology.MouthCornerLeft, FaceMeshTopology.MouthCornerRight, 1));
        return new FaceLandmarkResult(
            LandmarksFound: true,
            IsStable: width > MinMeshSpan * InputSize && (maxY - minY) > MinMeshSpan * InputSize,
            // Catches a collapsed mouth only. The mesh infers a plausible mouth behind a hand or mask.
            MouthOccluded: mouthWidth < MinMouthToFaceWidth * width,
            LandmarkCount: LandmarkCount,
            LandmarkPoints: points,
            LandmarkDepths: depths);
    }

    private static float Squared(ReadOnlySpan<float> landmarks, int a, int b, int axis)
    {
        float delta = landmarks[(a * 3) + axis] - landmarks[(b * 3) + axis];
        return delta * delta;
    }

    private static Task<OnnxExecutionSessionFactory.SingleSessionLease> CreatePooledSessionLeaseAsync(
        string modelPath,
        CancellationToken cancellationToken) =>
        OnnxExecutionSessionFactory.CreatePooledSingleAsync(
            new OnnxExecutionSessionFactory.PooledSessionRequest
            {
                EngineFamily = FaceAnalysisModelPaths.LandmarkEngineFamily,
                Provider = ExecutionProviderKind.Cpu,
                CancellationToken = cancellationToken,
            },
            modelPath);

    private static FaceLandmarkResult NoLandmarks =>
        new(LandmarksFound: false, IsStable: false, MouthOccluded: false, LandmarkCount: 0);

    /// <summary>Square crop around a face, turned so the eyes are level, as the mesh model expects.</summary>
    internal readonly record struct FaceCrop(float CenterX, float CenterY, float Side, float RollRadians)
    {
        public static FaceCrop Around(FaceRegion region, double rollDegrees) => new(
            (float)(region.X + (region.Width / 2d)),
            (float)(region.Y + (region.Height / 2d)),
            RoiScale * (float)Math.Max(region.Width, region.Height),
            (float)(rollDegrees * Math.PI / 180d));

        public (float X, float Y) ToSource(float inputX, float inputY)
        {
            float x = ((inputX / InputSize) - 0.5f) * Side;
            float y = ((inputY / InputSize) - 0.5f) * Side;
            (float sin, float cos) = MathF.SinCos(RollRadians);
            return (CenterX + (x * cos) - (y * sin), CenterY + (x * sin) + (y * cos));
        }
    }
}
