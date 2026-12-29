using System.Diagnostics;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Trackdub.Inference.Onnx.FaceAnalysis;
using Trackdub.Inference.Onnx.LipSynthesis;

namespace Trackdub.Inference.Onnx.Tests;

/// <summary>Opt-in, private single-face development pilot. Never a production or holdout qualification.
/// The caller extracts a 16-frame, 25 fps RGBA group starting at one second and provides full audio.
/// All paths are supplied locally; tests neither fetch models nor publish artifacts.</summary>
public sealed class LatentSyncTrackedClipDevTests
{
    private const int Frames = 16;
    private const int Width = 1280;
    private const int Height = 720;
    private const int Resolution = 256;
    private const int Side = 32;
    private const int FrameBytes = Width * Height * 4;
    private const int LatentValues = 4 * Side * Side;
    private const int AudioValues = 50 * 384;

    [Fact]
    public async Task Prepare_private_single_face_clip()
    {
        if (Environment.GetEnvironmentVariable("TRACKDUB_LATENTSYNC_DEV_PHASE") != "prepare")
            Assert.Skip("Opt-in private tracked clip preparation.");
        string input = Required("TRACKDUB_LATENTSYNC_DEV_CLIP");
        string output = Required("TRACKDUB_LATENTSYNC_DEV_PREPARED");
        string bundle = Required("TRACKDUB_LATENTSYNC_DEV_BUNDLE");
        string detectorPath = Required("TRACKDUB_LATENTSYNC_DEV_DETECTOR");
        string landmarkPath = Required("TRACKDUB_LATENTSYNC_DEV_LANDMARKS");
        CancellationToken ct = TestContext.Current.CancellationToken;
        byte[] raw = File.ReadAllBytes(Path.Join(input, "source-rgba.bin"));
        Assert.Equal(Frames * FrameBytes, raw.Length);
        float[] keep = ReadKeepMask(input);
        Directory.CreateDirectory(output);
        var extractor = new FakeFrameExtractor();
        var detector = new BlazeFaceOnnxFaceDetector(extractor, () => detectorPath, null);
        var landmarker = new MediaPipeFaceLandmarkProvider(detector, extractor, () => landmarkPath, null);
        var transforms = new List<float[]>();
        var observations = new List<object>();
        var references = new List<float[]>();
        var masked = new List<float[]>();
        var masks = new float[Frames * Side * Side];
        var track = new LatentSyncTemporalFaceTrack();
        var sw = Stopwatch.StartNew();
        for (int i = 0; i < Frames; i++)
        {
            ct.ThrowIfCancellationRequested();
            byte[] pixels = raw.AsSpan(i * FrameBytes, FrameBytes).ToArray();
            var frame = new TurnFrame(pixels, Width, Height);
            var face = await detector.DetectFrameAsync(frame, ct, requireSingleFace: true);
            Assert.True(face.FaceFound && face.PrimaryFace is not null && face.Confidence >= 0.7,
                $"No confident detection at frame {i}: {face.Confidence}");
            var mesh = await landmarker.DetectFrameAsync(frame, face, ct);
            Assert.True(track.TryAccept(face, mesh, Resolution, keep, out var tracked, out string reason),
                $"Unsafe face at frame {i}: {reason}");
            Matrix3x2 transform = tracked.Transform;
            var prepared = LatentSyncFaceAlignment.Prepare(pixels, Width, Height, Resolution, Side, transform, keep);
            references.Add(prepared.Reference);
            masked.Add(prepared.Masked);
            prepared.LatentKeepMask.CopyTo(masks, i * Side * Side);
            transforms.Add([transform.M11, transform.M12, transform.M21, transform.M22, transform.M31, transform.M32]);
            observations.Add(new
            {
                frame = i,
                face.Confidence,
                iou = tracked.IntersectionOverUnion,
                yaw = tracked.Yaw,
                pitch = tracked.Pitch,
                roll = tracked.Roll,
                region = face.PrimaryFace,
                mouth = new[] { tracked.AlignedMouth.X, tracked.AlignedMouth.Y }
            });
            if (i == 0)
            {
                WritePpm(Path.Join(output, "aligned-source-first.ppm"), prepared.Reference);
                WritePpm(Path.Join(output, "aligned-masked-first.ppm"), prepared.Masked);
            }
        }
        Assert.Equal(0, extractor.CallCount);
        double trackingSeconds = sw.Elapsed.TotalSeconds;
        using var options = new SessionOptions { IntraOpNumThreads = 2, InterOpNumThreads = 1 };
        float[] samples = LatentSyncWavAudioReader.ReadMono16Khz(File.ReadAllBytes(Path.Join(input, "speech-16k.wav")));
        Assert.True(samples.Length >= 1.64 * 16000);
        var audio = new float[Frames * AudioValues];
        sw.Restart();
        using (var whisper = new InferenceSession(Path.Join(bundle, "whisper_encoder.onnx"), options))
        {
            float[] features = LatentSyncTemporalGraphRunner.EncodeWhisper(whisper,
                LatentSyncTensorPreprocessor.ComputeWhisperMelSpectrogram(samples), ct);
            int timestamps = Math.Min(1500, (samples.Length + 319) / 320);
            for (int i = 0; i < Frames; i++)
                LatentSyncWhisperConditioning.SliceFrame(features.AsSpan(0, timestamps * 5 * 384),
                    timestamps, 25 + i, 25).CopyTo(audio, i * AudioValues);
        }
        double whisperSeconds = sw.Elapsed.TotalSeconds;
        var referenceLatents = new float[Frames * LatentValues];
        var maskedLatents = new float[Frames * LatentValues];
        var rng = new Random(2026);
        sw.Restart();
        using (var encoder = new InferenceSession(Path.Join(bundle, "vae_encoder.onnx"), options))
            for (int i = 0; i < Frames; i++)
            {
                LatentSyncTemporalGraphRunner.EncodeFace(encoder, references[i], Noise(rng), Resolution, ct)
                    .CopyTo(referenceLatents, i * LatentValues);
                LatentSyncTemporalGraphRunner.EncodeFace(encoder, masked[i], Noise(rng), Resolution, ct)
                    .CopyTo(maskedLatents, i * LatentValues);
            }
        double vaeSeconds = sw.Elapsed.TotalSeconds;
        WriteFloats(Path.Join(output, "keep-latents.bin"), masks);
        WriteFloats(Path.Join(output, "masked-latents.bin"), maskedLatents);
        WriteFloats(Path.Join(output, "reference-latents.bin"), referenceLatents);
        WriteFloats(Path.Join(output, "audio-contexts.bin"), audio);
        WriteJson(Path.Join(output, "transforms.json"), transforms);
        WriteJson(Path.Join(output, "prepare-report.json"), new
        {
            scope = "private single-face pilot; not general tracking qualification",
            frames = Frames,
            trackingSeconds,
            whisperSeconds,
            vaeSeconds,
            observations
        });
    }

    [Fact]
    public void Compose_private_single_face_clip()
    {
        if (Environment.GetEnvironmentVariable("TRACKDUB_LATENTSYNC_DEV_PHASE") != "compose")
            Assert.Skip("Opt-in private tracked clip composition.");
        string input = Required("TRACKDUB_LATENTSYNC_DEV_CLIP");
        string prepared = Required("TRACKDUB_LATENTSYNC_DEV_PREPARED");
        string output = Required("TRACKDUB_LATENTSYNC_DEV_COMPOSED");
        string bundle = Required("TRACKDUB_LATENTSYNC_DEV_BUNDLE");
        string denoised = Required("TRACKDUB_LATENTSYNC_DEV_DENOISED");
        CancellationToken ct = TestContext.Current.CancellationToken;
        byte[] raw = File.ReadAllBytes(Path.Join(input, "source-rgba.bin"));
        Assert.Equal(Frames * FrameBytes, raw.Length);
        float[] keep = ReadKeepMask(input);
        float[] latent = MemoryMarshal.Cast<byte, float>(File.ReadAllBytes(denoised)).ToArray();
        Assert.Equal(Frames * LatentValues, latent.Length);
        float[][] transforms = JsonSerializer.Deserialize<float[][]>(File.ReadAllText(Path.Join(prepared, "transforms.json")))!;
        Assert.Equal(Frames, transforms.Length);
        Directory.CreateDirectory(output);
        using var options = new SessionOptions { IntraOpNumThreads = 2, InterOpNumThreads = 1 };
        var sw = Stopwatch.StartNew();
        using var decoder = new InferenceSession(Path.Join(bundle, "vae_decoder.onnx"), options);
        byte[] result = (byte[])raw.Clone();
        var observations = new List<object>();
        for (int i = 0; i < Frames; i++)
        {
            ct.ThrowIfCancellationRequested();
            float[] t = transforms[i];
            var transform = new Matrix3x2(t[0], t[1], t[2], t[3], t[4], t[5]);
            float[] rgb = LatentSyncTemporalGraphRunner.DecodeFace(decoder,
                latent.AsSpan(i * LatentValues, LatentValues).ToArray(), Resolution, ct);
            if (i == 0)
                WritePpm(Path.Join(output, "decoded-first.ppm"), rgb);
            Span<byte> frame = result.AsSpan(i * FrameBytes, FrameBytes);
            ReadOnlySpan<byte> original = raw.AsSpan(i * FrameBytes, FrameBytes);
            LatentSyncFaceComposite.Paste(frame, Width, Height, rgb, keep, Resolution, transform);
            int outside = 0, changed = 0, violations = 0, alphaChanged = 0;
            for (int y = 0; y < Height; y++)
                for (int x = 0; x < Width; x++)
                {
                    int offset = ((y * Width) + x) * 4;
                    Vector2 a = Vector2.Transform(new Vector2(x, y), transform);
                    bool protectedPixel = Protected(keep, a);
                    bool differs = !frame.Slice(offset, 3).SequenceEqual(original.Slice(offset, 3));
                    if (protectedPixel) outside++;
                    if (differs) changed++;
                    if (protectedPixel && differs) violations++;
                    if (frame[offset + 3] != original[offset + 3]) alphaChanged++;
                }
            Assert.Equal(0, violations);
            Assert.Equal(0, alphaChanged);
            Assert.True(changed > 0);
            observations.Add(new { frame = i, outside, changed, violations, alphaChanged });
        }
        using (var stream = new FileStream(Path.Join(output, "repaired-rgba.bin"), FileMode.CreateNew))
            stream.Write(result);
        WriteJson(Path.Join(output, "compose-report.json"), new
        {
            scope = "decoded repaired pixels before codec; not sync quality qualification",
            frames = Frames,
            seconds = sw.Elapsed.TotalSeconds,
            observations
        });
    }

    private static bool Protected(float[] mask, Vector2 a)
    {
        if (a.X < 0 || a.Y < 0 || a.X > Resolution - 1 || a.Y > Resolution - 1)
            return true;
        int x = (int)a.X, y = (int)a.Y;
        int right = Math.Min(x + 1, Resolution - 1), bottom = Math.Min(y + 1, Resolution - 1);
        // The keep mask is byte-derived and bounded to [0,1]. A threshold of exactly
        // 1 excludes every fractional alpha; an epsilon below 1 would broaden protection.
        return mask[(y * Resolution) + x] >= 1f && mask[(y * Resolution) + right] >= 1f &&
            mask[(bottom * Resolution) + x] >= 1f && mask[(bottom * Resolution) + right] >= 1f;
    }

    private static float[] Noise(Random rng) => Enumerable.Range(0, LatentValues).Select(_ =>
        (float)(Math.Sqrt(-2 * Math.Log(1 - rng.NextDouble())) * Math.Cos(2 * Math.PI * rng.NextDouble()))).ToArray();

    private static string Required(string variable) => Environment.GetEnvironmentVariable(variable) is { Length: > 0 } value
        ? value : throw new InvalidOperationException($"Set {variable} for the private pilot.");

    private static float[] ReadKeepMask(string input)
    {
        byte[] bytes = File.ReadAllBytes(Path.Join(input, "keep-mask.bin"));
        Assert.Equal(Resolution * Resolution, bytes.Length);
        return bytes.Select(x => x / 255f).ToArray();
    }

    private static void WriteFloats(string path, float[] values)
    {
        using var stream = new FileStream(path, FileMode.CreateNew);
        stream.Write(MemoryMarshal.AsBytes(values.AsSpan()));
    }

    private static void WriteJson<T>(string path, T value)
    {
        using var stream = new FileStream(path, FileMode.CreateNew);
        JsonSerializer.Serialize(stream, value, new JsonSerializerOptions { WriteIndented = true });
    }

    private static void WritePpm(string path, float[] rgb)
    {
        using var stream = new FileStream(path, FileMode.CreateNew);
        stream.Write(System.Text.Encoding.ASCII.GetBytes($"P6\n{Resolution} {Resolution}\n255\n"));
        int size = Resolution * Resolution;
        var bytes = new byte[3 * size];
        for (int i = 0; i < size; i++)
            for (int c = 0; c < 3; c++)
                bytes[(i * 3) + c] = (byte)Math.Clamp(MathF.Round((rgb[(c * size) + i] + 1) * 127.5f), 0, 255);
        stream.Write(bytes);
    }
}
