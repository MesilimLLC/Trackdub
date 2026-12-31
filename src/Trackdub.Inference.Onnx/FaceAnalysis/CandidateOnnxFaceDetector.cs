using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;

namespace Trackdub.Inference.Onnx.FaceAnalysis;

internal enum CandidateDetectorProfile
{
    MetrikaScrfd640,
    OpenCvYuNet640,
    MetrikaYuNetPadded,
}

/// <summary>CPU-only candidate detector for the pinned Metrika SCRFD/YuNet and OpenCV YuNet exports.</summary>
internal static class CandidateOnnxFaceDetector
{
    private const int LongestSide = 640;
    private static readonly int[] Strides = [8, 16, 32];

    internal static async Task<IReadOnlyList<FaceDetectionResult>> DetectAsync(TurnFrame frame, string path,
        string family, CancellationToken cancellationToken)
    {
        var profile = family switch
        {
            "metrika-scrfd" => CandidateDetectorProfile.MetrikaScrfd640,
            "opencv-yunet" => CandidateDetectorProfile.OpenCvYuNet640,
            "metrika-yunet" => CandidateDetectorProfile.MetrikaYuNetPadded,
            _ => throw new NotSupportedException("Unsupported face detector family."),
        };
        bool scrfd = profile == CandidateDetectorProfile.MetrikaScrfd640;
        if (!frame.HasValidPixels) throw new InvalidDataException("Invalid RGBA face detector frame.");
        var input = BuildInput(frame, profile);
        using var lease = await OnnxExecutionSessionFactory.CreatePooledSingleAsync(new OnnxExecutionSessionFactory.PooledSessionRequest
        { EngineFamily = family, Provider = ExecutionProviderKind.Cpu, CancellationToken = cancellationToken }, path).ConfigureAwait(false);
        cancellationToken.ThrowIfCancellationRequested();
        var tensor = new DenseTensor<float>(input.Pixels, [1, 3, input.Height, input.Width]);
        using var outputs = lease.Session.Run([NamedOnnxValue.CreateFromTensor(lease.Session.InputMetadata.Keys.Single(), tensor)]);
        cancellationToken.ThrowIfCancellationRequested();
        var graph = outputs.ToDictionary(x => x.Name, x => x.AsEnumerable<float>().ToArray(), StringComparer.Ordinal);
        if (graph.Count != (scrfd ? 6 : 12)) throw new InvalidDataException("Unexpected face detector output count.");
        var candidates = new List<FaceDetectionResult>();
        var yuNetProfile = profile == CandidateDetectorProfile.MetrikaYuNetPadded
            ? CandidateFaceDecoders.YuNetDecodeProfile.MetrikaSmall
            : CandidateFaceDecoders.YuNetDecodeProfile.OpenCvYuNet;
        foreach (int stride in Strides)
        {
            string s = stride.ToString(System.Globalization.CultureInfo.InvariantCulture);
            if (scrfd)
                candidates.AddRange(CandidateFaceDecoders.DecodeScrfd(input.Width, input.Height, stride,
                    graph["score_" + s], graph["bbox_" + s], input.ScaleX, input.ScaleY));
            else
                candidates.AddRange(CandidateFaceDecoders.DecodeYuNet(input.Width, input.Height, stride,
                    graph["cls_" + s], graph["obj_" + s], graph["bbox_" + s], graph["kps_" + s], input.ScaleX, input.ScaleY,
                    yuNetProfile));
        }
        return CandidateFaceDecoders.Suppress(candidates, scrfd ? .4 : yuNetProfile.NmsThreshold,
            scrfd ? candidates.Count : yuNetProfile.TopK, scrfd, input.ScaleX, input.ScaleY);
    }

    internal sealed record Input(float[] Pixels, int Width, int Height, double ScaleX, double ScaleY);

    internal static Input BuildInput(TurnFrame frame, bool scrfd)
        => BuildInput(frame, scrfd
            ? CandidateDetectorProfile.MetrikaScrfd640
            : CandidateDetectorProfile.OpenCvYuNet640);

    internal static Input BuildInput(TurnFrame frame, CandidateDetectorProfile profile)
    {
        if (!frame.HasValidPixels) throw new InvalidDataException("Invalid RGBA face detector frame.");
        if (profile == CandidateDetectorProfile.MetrikaYuNetPadded)
            return BuildMetrikaPaddedInput(frame);
        bool scrfd = profile == CandidateDetectorProfile.MetrikaScrfd640;
        double ratio = (double)LongestSide / Math.Max(frame.Width, frame.Height);
        int resizedWidth = Math.Max(1, scrfd ? (int)(frame.Width * ratio) : (int)Math.Round(frame.Width * ratio));
        int resizedHeight = Math.Max(1, scrfd ? (int)(frame.Height * ratio) : (int)Math.Round(frame.Height * ratio));
        // The pinned YuNet ONNX input is static 640x640 (OpenCV DNN can reshape it, ORT cannot).
        int width = LongestSide;
        int height = LongestSide;
        int plane = width * height;
        var tensor = new float[plane * 3];
        if (scrfd) Array.Fill(tensor, -127.5f / 128f);
        double stepX = (double)frame.Width / resizedWidth, stepY = (double)frame.Height / resizedHeight;
        Span<float> rgb = stackalloc float[3];
        for (int y = 0; y < resizedHeight; ++y)
        {
            for (int x = 0; x < resizedWidth; ++x)
            {
                if (!scrfd && stepX >= 1 && stepY >= 1)
                    AreaSample(frame, stepX, stepY, x, y, rgb);
                else
                    frame.SampleRgb((float)Math.Clamp((x + .5) * stepX, .5, frame.Width - .5),
                        (float)Math.Clamp((y + .5) * stepY, .5, frame.Height - .5), rgb);
                int i = (y * width) + x;
                for (int channel = 0; channel < 3; channel++)
                {
                    float pixel = Math.Clamp(MathF.Round(rgb[scrfd ? channel : 2 - channel]), 0, 255);
                    tensor[i + (channel * plane)] = scrfd ? (pixel - 127.5f) / 128f : pixel;
                }
            }
        }
        return new(tensor, width, height, 1 / stepX, 1 / stepY);
    }

    private static Input BuildMetrikaPaddedInput(TurnFrame frame)
    {
        int width = checked((frame.Width + 31) / 32 * 32);
        int height = checked((frame.Height + 31) / 32 * 32);
        int plane = checked(width * height);
        var tensor = new float[checked(plane * 3)];
        for (int y = 0; y < frame.Height; ++y)
        {
            for (int x = 0; x < frame.Width; ++x)
            {
                int source = ((y * frame.Width) + x) * 4;
                int target = (y * width) + x;
                tensor[target] = frame.Rgba[source + 2];
                tensor[plane + target] = frame.Rgba[source + 1];
                tensor[(2 * plane) + target] = frame.Rgba[source];
            }
        }
        return new(tensor, width, height, 1, 1);
    }

    private static void AreaSample(TurnFrame frame, double stepX, double stepY, int x, int y, Span<float> rgb)
    {
        double left = x * stepX, right = Math.Min(frame.Width, (x + 1) * stepX);
        double top = y * stepY, bottom = Math.Min(frame.Height, (y + 1) * stepY);
        double r = 0, g = 0, b = 0, weight = 0;
        for (int row = (int)Math.Floor(top); row < Math.Ceiling(bottom); ++row)
            for (int col = (int)Math.Floor(left); col < Math.Ceiling(right); ++col)
            {
                double overlap = (Math.Min(right, col + 1) - Math.Max(left, col)) * (Math.Min(bottom, row + 1) - Math.Max(top, row));
                int i = ((row * frame.Width) + col) * 4;
                r += frame.Rgba[i] * overlap; g += frame.Rgba[i + 1] * overlap; b += frame.Rgba[i + 2] * overlap; weight += overlap;
            }
        if (weight <= 0)
        {
            rgb[0] = rgb[1] = rgb[2] = 0;
            return;
        }
        rgb[0] = (float)(r / weight); rgb[1] = (float)(g / weight); rgb[2] = (float)(b / weight);
    }
}
