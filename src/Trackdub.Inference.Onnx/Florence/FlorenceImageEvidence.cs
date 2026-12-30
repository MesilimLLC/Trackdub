using System.Collections.Immutable;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.RegularExpressions;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.SemanticPrompts;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Inference.Onnx.Florence;

internal static partial class FlorenceImageEvidence
{
    internal const int ImageSize = 768;
    private const int MaxPixels = 4096 * 4096;

    internal static byte[] Snapshot(VisualSourceKey source, SourceRgbaFrame frame, string hash)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(frame);
        _ = source.SampleOffset(frame.Pts, 1);
        if (source.Rotation != 0 || source.SarNumerator != source.SarDenominator ||
            frame.Width != source.Width || frame.Height != source.Height ||
            frame.Width <= 0 || frame.Height <= 0 || (long)frame.Width * frame.Height > MaxPixels ||
            frame.Pixels is null || frame.Pixels.LongLength != (long)frame.Width * frame.Height * 4 ||
            hash is not { Length: 64 } || !hash.All(char.IsAsciiHexDigit))
            throw new ArgumentException("Source frame geometry or fingerprint is invalid.");
        byte[] pixels = frame.Pixels.ToArray();
        if (!string.Equals(Convert.ToHexString(SHA256.HashData(pixels)), hash, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Decoded source frame SHA-256 differs from the supplied fingerprint.");
        return pixels;
    }

    internal static (byte[] Rgba, int Width, int Height) Crop(SemanticPersonSeed seed, SourceRgbaFrame frame, byte[] pixels)
    {
        _ = SemanticPromptPlanner.DescribeSelectedTarget(seed, null, null);
        if (seed.SourcePts != frame.Pts || seed.FrameWidth != frame.Width || seed.FrameHeight != frame.Height)
            throw new ArgumentException("Selected target is not from this exact frame.");
        int left = checked((int)Math.Floor(seed.Left * frame.Width));
        int top = checked((int)Math.Floor(seed.Top * frame.Height));
        int right = checked((int)Math.Ceiling(seed.Right * frame.Width));
        int bottom = checked((int)Math.Ceiling(seed.Bottom * frame.Height));
        int w = right - left, h = bottom - top;
        if (left < 0 || top < 0 || right > frame.Width || bottom > frame.Height || w <= 0 || h <= 0)
            throw new ArgumentException("Selected target crop is outside the source frame.");
        byte[] crop = new byte[checked(w * h * 4)];
        for (int y = 0; y < h; y++)
            pixels.AsSpan((((top + y) * frame.Width) + left) * 4, w * 4).CopyTo(crop.AsSpan(y * w * 4));
        return (crop, w, h);
    }

    internal static float[] Preprocess(byte[] rgba, int width, int height, CancellationToken ct)
    {
        if (width <= 0 || height <= 0 || (long)width * height > MaxPixels ||
            rgba.LongLength != (long)width * height * 4)
            throw new ArgumentException("Invalid decoded RGBA image.");
        const int size = ImageSize;
        var result = new float[3 * size * size];
        var horizontal = Enumerable.Range(0, size).Select(x => Row(x, width)).ToArray();
        var vertical = Enumerable.Range(0, size).Select(y => Row(y, height)).ToArray();
        for (int y = 0; y < size; y++)
        {
            ct.ThrowIfCancellationRequested();
            var (iy, hyCount, hy) = vertical[y];
            for (int x = 0; x < size; x++)
            {
                var (ix, hxCount, hx) = horizontal[x];
                double r = 0, g = 0, b = 0;
                for (int dy = 0; dy < hyCount; dy++)
                {
                    int yy = Math.Clamp(iy + dy, 0, height - 1);
                    double wy = hy[dy];
                    int row = yy * width * 4;
                    for (int dx = 0; dx < hxCount; dx++)
                    {
                        int xx = Math.Clamp(ix + dx, 0, width - 1);
                        int i = row + (xx * 4);
                        double q = hx[dx] * wy;
                        r += q * rgba[i]; g += q * rgba[i + 1]; b += q * rgba[i + 2];
                    }
                }
                int at = (y * size) + x;
                result[at] = Norm(r, .485, .229);
                result[at + (size * size)] = Norm(g, .456, .224);
                result[at + (2 * size * size)] = Norm(b, .406, .225);
            }
        }
        return result;
    }

    private static float Norm(double x, double mean, double std) =>
        (float)(((Math.Clamp(Math.Round(x), 0, 255) / 255) - mean) / std);
    private static double Cubic(double x)
    {
        x = Math.Abs(x);
        return x <= 1 ? (1.5 * x * x * x) - (2.5 * x * x) + 1 :
            x < 2 ? (-.5 * x * x * x) + (2.5 * x * x) - (4 * x) + 2 : 0;
    }

    // Centered, antialiased bicubic sampling matching the pinned Pillow processor: width-scaled
    // filter support on downsampling preserves high-frequency detail and normalizes edge weights.
    private static (int Start, int Count, double[] Weights) Row(int i, int extent)
    {
        double scale = (double)extent / ImageSize;
        double filterscale = scale > 1 ? scale : 1;
        double support = 2 * filterscale;
        double center = ((i + 0.5) * scale) - 0.5;
        int left = Math.Max(0, (int)Math.Floor(center - support));
        int right = Math.Min(extent, (int)Math.Ceiling(center + support));
        int count = Math.Max(1, right - left);
        var weights = new double[count];
        double sum = 0;
        for (int k = 0; k < count; k++)
        {
            double w = Cubic(((left + k) - center) / filterscale);
            weights[k] = w;
            sum += w;
        }
        if (sum <= 0)
            return (Math.Clamp((int)Math.Floor(center), 0, extent - 1), 1, [1]);
        for (int k = 0; k < count; k++) weights[k] /= sum;
        return (left, count, weights);
    }

    [GeneratedRegex(@"([^<>]+)((?:<loc_\d{1,3}>){4,})", RegexOptions.CultureInvariant, 100)]
    private static partial Regex DetectionPattern();
    [GeneratedRegex(@"<loc_(\d{1,3})>", RegexOptions.CultureInvariant, 100)]
    private static partial Regex LocationPattern();

    internal static VisualSemanticEvidence Objects(string raw, VisualSourceKey source, SourceRgbaFrame frame,
        string frameHash, string model, string revision)
    {
        string clean = Clean(raw);
        var detections = ImmutableArray.CreateBuilder<SemanticDetection>();
        foreach (Match block in DetectionPattern().Matches(clean))
        {
            string label = block.Groups[1].Value.Trim();
            if (label.Length is 0 or > 128 || label.Any(char.IsControl)) continue;
            int[] coordinate = LocationPattern().Matches(block.Groups[2].Value)
                .Select(m => int.Parse(m.Groups[1].Value, System.Globalization.CultureInfo.InvariantCulture)).ToArray();
            if (coordinate.Length % 4 != 0) continue;
            for (int i = 0; i + 3 < coordinate.Length; i += 4)
            {
                if (coordinate[i] >= coordinate[i + 2] || coordinate[i + 1] >= coordinate[i + 3]) continue;
                if (detections.Count == 128) throw new InvalidDataException("Florence detection budget exceeded.");
                detections.Add(new(label, (coordinate[i] + .5) * frame.Width / 1000,
                    (coordinate[i + 1] + .5) * frame.Height / 1000,
                    (coordinate[i + 2] + .5) * frame.Width / 1000,
                    (coordinate[i + 3] + .5) * frame.Height / 1000));
            }
        }
        var items = detections.ToImmutable();
        var json = JsonSerializer.SerializeToUtf8Bytes(new Dictionary<string, object>
        {
            ["<OD>"] = new
            {
                labels = items.Select(x => x.Label),
                bboxes = items.Select(x =>
                new[] { x.Left, x.Top, x.Right, x.Bottom })
            }
        });
        var evidence = new VisualSemanticEvidence(source, frame.Pts, frameHash, frame.Width, frame.Height, items,
            new(model, revision, Convert.ToHexString(SHA256.HashData(json))));
        _ = SemanticPromptPlanner.Plan(source.Sha256, null, evidence);
        return evidence;
    }

    internal static SemanticTargetCaption Caption(string raw, SemanticPersonSeed seed, string cropHash,
        string model, string revision)
    {
        string clean = Clean(raw);
        if (clean.Length is 0 or > 4096 || clean.Any(char.IsControl) || clean.Contains('<') || clean.Contains('>'))
            throw new InvalidDataException("Florence caption did not return bounded plain text.");
        byte[] json = JsonSerializer.SerializeToUtf8Bytes(new Dictionary<string, string> { ["<MORE_DETAILED_CAPTION>"] = clean });
        var result = new SemanticTargetCaption(seed, cropHash, clean,
            new(model, revision, Convert.ToHexString(SHA256.HashData(json))));
        _ = SemanticPromptPlanner.DescribeSelectedTarget(seed, result, null);
        return result;
    }

    private static string Clean(string raw)
    {
        if (raw.Length > 8192) throw new InvalidDataException("Florence output exceeds text budget.");
        return raw.Replace("</s>", string.Empty, StringComparison.Ordinal).Replace("<s>", string.Empty, StringComparison.Ordinal).Trim();
    }
}
