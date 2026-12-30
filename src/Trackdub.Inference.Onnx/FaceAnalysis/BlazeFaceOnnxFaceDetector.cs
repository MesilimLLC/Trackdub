using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Contracts.Diagnostics;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Domain.LipSynthesis;

namespace Trackdub.Inference.Onnx.FaceAnalysis;

/// <summary>
/// MediaPipe BlazeFace full-range face detector (Google, Apache-2.0). Samples the middle frame of a
/// turn and reports the most confident face. IsAvailable is false until the model file is present.
/// </summary>
public sealed class BlazeFaceOnnxFaceDetector : IFaceDetector
{
    internal const int InputSize = 192;
    internal const int GridSize = 48;
    internal const int AnchorCount = GridSize * GridSize;
    internal const int ValuesPerAnchor = 16;
    private const int Stride = InputSize / GridSize;
    private const float ScoreThreshold = 0.5f;
    private const float NmsIouThreshold = 0.3f;
    private const string RegressorOutput = "reshaped_regressor_face_4";
    private const string ClassifierOutput = "reshaped_classifier_face_4";

    private readonly IVideoFrameExtractor frameExtractor;
    private readonly Func<string?> modelPathProvider;
    private readonly Func<string, CancellationToken, Task<OnnxExecutionSessionFactory.SingleSessionLease>> sessionLeaseFactory;

    public BlazeFaceOnnxFaceDetector(
        BenchmarkModelPathResolver modelPathResolver,
        IVideoFrameExtractor frameExtractor)
        : this(frameExtractor, () => FaceAnalysisModelPaths.ResolveDetector(modelPathResolver), sessionLeaseFactory: null)
    {
        ArgumentNullException.ThrowIfNull(modelPathResolver);
    }

    internal BlazeFaceOnnxFaceDetector(
        IVideoFrameExtractor frameExtractor,
        Func<string?> modelPathProvider,
        Func<string, CancellationToken, Task<OnnxExecutionSessionFactory.SingleSessionLease>>? sessionLeaseFactory)
    {
        this.frameExtractor = frameExtractor ?? throw new ArgumentNullException(nameof(frameExtractor));
        this.modelPathProvider = modelPathProvider ?? throw new ArgumentNullException(nameof(modelPathProvider));
        this.sessionLeaseFactory = sessionLeaseFactory ?? CreatePooledSessionLeaseAsync;
    }

    public bool IsAvailable => FaceAnalysisModelPaths.IsPresent(modelPathProvider);

    public async Task<FaceDetectionResult> DetectPrimaryFaceAsync(
        FaceAnalysisRequest request,
        CancellationToken cancellationToken)
    {
        string? modelPath = modelPathProvider();
        if (modelPath is null)
        {
            return NoFace;
        }

        try
        {
            TurnFrame? frame = await TurnFrame.ExtractMidpointAsync(frameExtractor, request, cancellationToken).ConfigureAwait(false);
            if (frame is null)
            {
                return NoFace;
            }

            return await DetectFrameCoreAsync(frame, modelPath, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            return NoFace;
        }
    }

    /// <summary>Analyze an already-decoded frame without launching FFmpeg again.</summary>
    internal async Task<FaceDetectionResult> DetectFrameAsync(TurnFrame frame, CancellationToken cancellationToken, bool requireSingleFace = false)
    {
        cancellationToken.ThrowIfCancellationRequested();
        string? modelPath = modelPathProvider();
        if (modelPath is null || !frame.HasValidPixels)
            return NoFace;
        try
        {
            return await DetectFrameCoreAsync(frame, modelPath, cancellationToken, requireSingleFace).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            return NoFace;
        }
    }

    private async Task<FaceDetectionResult> DetectFrameCoreAsync(TurnFrame frame, string modelPath, CancellationToken cancellationToken, bool requireSingleFace = false)
    {
        var faces = await DetectCandidatesCoreAsync(frame, modelPath, cancellationToken).ConfigureAwait(false);
        return faces.Count == 0 || (requireSingleFace && faces.Count != 1) ? NoFace : faces[0];
    }

    /// <summary>Distinct weighted-NMS candidates in source pixel coordinates; never selects a speaker.</summary>
    internal async Task<IReadOnlyList<FaceDetectionResult>> DetectCandidatesAsync(TurnFrame frame, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        string? modelPath = modelPathProvider();
        if (modelPath is null || !frame.HasValidPixels)
            return [];
        try
        {
            return await DetectCandidatesCoreAsync(frame, modelPath, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            return [];
        }
    }

    internal async Task<IReadOnlyList<FaceDetectionResult>> DetectCandidatesCoreAsync(
        TurnFrame frame, string modelPath, CancellationToken cancellationToken, bool strictOutput = false)
    {
        if (!frame.HasValidPixels)
            return [];
        using OnnxExecutionSessionFactory.SingleSessionLease lease =
            await sessionLeaseFactory(modelPath, cancellationToken).ConfigureAwait(false);
        var input = new DenseTensor<float>(BuildInput(frame), [1, InputSize, InputSize, 3]);
        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> outputs = lease.Session.Run(
            [NamedOnnxValue.CreateFromTensor(lease.Session.InputMetadata.Keys.First(), input)],
            [RegressorOutput, ClassifierOutput]);
        ColdStartCapture.MarkInferenceCompleted("blazeface:detect");

        var distinct = DecodeCandidates(outputs[0].AsEnumerable<float>().ToArray(),
            outputs[1].AsEnumerable<float>().ToArray(), strictOutput);
        Letterbox box = Letterbox.For(frame.Width, frame.Height);
        return distinct.Select(d => ToSourceFrame(d, box)).ToArray();
    }

    internal static float[] BuildInput(TurnFrame frame)
    {
        Letterbox box = Letterbox.For(frame.Width, frame.Height);
        float[] tensor = new float[InputSize * InputSize * 3];
        Span<float> rgb = stackalloc float[3];
        int index = 0;
        for (int y = 0; y < InputSize; y++)
        {
            for (int x = 0; x < InputSize; x++)
            {
                frame.SampleRgb(((x + 0.5f) * box.Scale) - box.OffsetX, ((y + 0.5f) * box.Scale) - box.OffsetY, rgb);
                tensor[index++] = (rgb[0] / 127.5f) - 1f;
                tensor[index++] = (rgb[1] / 127.5f) - 1f;
                tensor[index++] = (rgb[2] / 127.5f) - 1f;
            }
        }

        return tensor;
    }

    /// <summary>
    /// Decodes the one-anchor-per-cell grid and blends the detections that overlap the best one,
    /// weighted by score (MediaPipe's WEIGHTED non-max suppression). Coordinates are in input pixels.
    /// </summary>
    internal static Detection? DecodePrimaryFace(ReadOnlySpan<float> regressors, ReadOnlySpan<float> logits, bool requireSingleFace = false)
    {
        var faces = DecodeCandidates(regressors, logits);
        return faces.Count == 0 || (requireSingleFace && faces.Count != 1) ? null : faces[0];
    }

    internal static IReadOnlyList<Detection> DecodeCandidates(ReadOnlySpan<float> regressors, ReadOnlySpan<float> logits, bool strictOutput = false)
    {
        if (logits.Length != AnchorCount || regressors.Length != AnchorCount * ValuesPerAnchor)
        {
            throw new InvalidOperationException(
                $"Unexpected BlazeFace output sizes: {regressors.Length} regressors, {logits.Length} scores.");
        }

        var candidates = new List<Detection>();
        for (int i = 0; i < AnchorCount; i++)
        {
            if (strictOutput && !float.IsFinite(logits[i]))
            {
                throw new InvalidDataException("Face detector returned a non-finite classification logit.");
            }
            float score = Sigmoid(logits[i]);
            if (!(score >= ScoreThreshold))
            {
                continue;
            }

            float anchorX = ((i % GridSize) + 0.5f) * Stride;
            float anchorY = ((i / GridSize) + 0.5f) * Stride;
            ReadOnlySpan<float> v = regressors.Slice(i * ValuesPerAnchor, ValuesPerAnchor);
            var detection = new Detection(
                score, v[0] + anchorX, v[1] + anchorY, v[2], v[3],
                v[4] + anchorX, v[5] + anchorY, v[6] + anchorX, v[7] + anchorY);
            // Invalid confident candidates cannot establish a reliable face count.
            if (!float.IsFinite(detection.CenterX) || !float.IsFinite(detection.CenterY) ||
                !float.IsFinite(detection.Width) || !float.IsFinite(detection.Height) ||
                !float.IsFinite(detection.LeftEyeX) || !float.IsFinite(detection.LeftEyeY) ||
                !float.IsFinite(detection.RightEyeX) || !float.IsFinite(detection.RightEyeY) ||
                detection.Width <= 0 || detection.Height <= 0)
            {
                if (strictOutput)
                {
                    throw new InvalidDataException("Face detector returned an invalid confident candidate.");
                }
                return [];
            }
            candidates.Add(detection);
        }

        var remaining = candidates.OrderByDescending(d => d.Score).ToList();
        var distinct = new List<Detection>();
        while (remaining.Count != 0)
        {
            Detection top = remaining[0];
            remaining.RemoveAt(0);
            var cluster = remaining.Where(d => Iou(top, d) > NmsIouThreshold).Prepend(top).ToArray();
            remaining.RemoveAll(d => Iou(top, d) > NmsIouThreshold);
            float total = 0f, cx = 0f, cy = 0f, w = 0f, h = 0f, lx = 0f, ly = 0f, rx = 0f, ry = 0f;
            foreach (Detection d in cluster)
            {
                total += d.Score;
                cx += d.Score * d.CenterX;
                cy += d.Score * d.CenterY;
                w += d.Score * d.Width;
                h += d.Score * d.Height;
                lx += d.Score * d.LeftEyeX;
                ly += d.Score * d.LeftEyeY;
                rx += d.Score * d.RightEyeX;
                ry += d.Score * d.RightEyeY;
            }
            distinct.Add(new Detection(top.Score, cx / total, cy / total, w / total, h / total,
                lx / total, ly / total, rx / total, ry / total));
        }
        return distinct;
    }

    internal static FaceDetectionResult ToSourceFrame(Detection d, Letterbox box) => new(
        FaceFound: true,
        Confidence: d.Score,
        PrimaryFace: new FaceRegion(
            ((d.CenterX - (d.Width / 2f)) * box.Scale) - box.OffsetX,
            ((d.CenterY - (d.Height / 2f)) * box.Scale) - box.OffsetY,
            d.Width * box.Scale,
            d.Height * box.Scale),
        EyeLineRollDegrees: Math.Atan2(d.RightEyeY - d.LeftEyeY, d.RightEyeX - d.LeftEyeX) * (180d / Math.PI));

    internal static float Sigmoid(float logit) => 1f / (1f + MathF.Exp(-Math.Clamp(logit, -80f, 80f)));

    private static Task<OnnxExecutionSessionFactory.SingleSessionLease> CreatePooledSessionLeaseAsync(
        string modelPath,
        CancellationToken cancellationToken) =>
        OnnxExecutionSessionFactory.CreatePooledSingleAsync(
            new OnnxExecutionSessionFactory.PooledSessionRequest
            {
                EngineFamily = FaceAnalysisModelPaths.DetectorEngineFamily,
                Provider = ExecutionProviderKind.Cpu,
                CancellationToken = cancellationToken,
            },
            modelPath);

    private static float Iou(Detection a, Detection b)
    {
        float width = Math.Min(a.CenterX + (a.Width / 2f), b.CenterX + (b.Width / 2f))
            - Math.Max(a.CenterX - (a.Width / 2f), b.CenterX - (b.Width / 2f));
        float height = Math.Min(a.CenterY + (a.Height / 2f), b.CenterY + (b.Height / 2f))
            - Math.Max(a.CenterY - (a.Height / 2f), b.CenterY - (b.Height / 2f));
        float intersection = Math.Max(0f, width) * Math.Max(0f, height);
        float union = (a.Width * a.Height) + (b.Width * b.Height) - intersection;
        return union <= 0f ? 0f : intersection / union;
    }

    private static FaceDetectionResult NoFace => new(FaceFound: false, Confidence: 0d, PrimaryFace: null);

    /// <summary>Left and right are as seen in the image, not the subject's own sides.</summary>
    internal readonly record struct Detection(
        float Score, float CenterX, float CenterY, float Width, float Height,
        float LeftEyeX, float LeftEyeY, float RightEyeX, float RightEyeY);

    /// <summary>Maps input pixels to source pixels: source = (input * Scale) - Offset.</summary>
    internal readonly record struct Letterbox(float Scale, float OffsetX, float OffsetY)
    {
        public static Letterbox For(int width, int height)
        {
            float scale = (float)Math.Max(width, height) / InputSize;
            float side = scale * InputSize;
            return new Letterbox(scale, (side - width) / 2f, (side - height) / 2f);
        }
    }
}
