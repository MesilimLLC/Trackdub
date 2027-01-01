using System.Buffers.Binary;
using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using System.Text.RegularExpressions;
using Trackdub.Contracts.SemanticPrompts;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.VisualTracking;
using Trackdub.Media.Process;

namespace Trackdub.Media.Extraction;

/// <summary>Only direct, unrotated, zero-origin source clocks with reviewed square-pixel geometry. Raw pixel decode permits unspecified SAR only (no resize/transform). No seek or fps conversion.
/// The source is decoded from the beginning to avoid rounded timestamps, with a finite time budget.</summary>
public sealed partial class FfmpegSemanticSourceDecoder : ISemanticSourceDecoder, IRegionalSourceAudioDecoder, IRegionalSourceAudioProbe, IExactSourceFrameDecoder
{
    private const int Rate = 16000;
    private const int MaxAudioSamples = 60 * Rate;
    private const long ExactDoubleLimit = 1L << 53;
    private readonly IProcessRunner runner;
    private readonly IFfmpegToolResolver tools;
    private static readonly ProcessRunOptions Options = new(Timeout: TimeSpan.FromSeconds(90),
        MaxStandardOutputCharacters: 1024 * 1024, MaxStandardErrorCharacters: 2 * 1024 * 1024);

    public FfmpegSemanticSourceDecoder() : this(new ProcessRunner(), new FfmpegToolResolver()) { }
    internal FfmpegSemanticSourceDecoder(IProcessRunner runner, IFfmpegToolResolver tools)
    {
        this.runner = runner;
        this.tools = tools;
    }

    public async Task<SemanticSourceInputs> DecodeAsync(string sourcePath, VisualSourceKey source,
        long framePts, VisualInterval audioRange, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        ArgumentException.ThrowIfNullOrWhiteSpace(sourcePath);
        string path = Path.GetFullPath(sourcePath);
        long count = ValidateRequest(source, framePts, audioRange);
        string ffmpeg = tools.ResolveFfmpegPath(allowAutoDownload: false);
        string ffprobe = tools.ResolveFfprobePath(allowAutoDownload: false);
        await using var original = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 4096, FileOptions.Asynchronous);
        if (!string.Equals(Convert.ToHexString(await SHA256.HashDataAsync(original, cancellationToken).ConfigureAwait(false)),
            source.Sha256, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Source fingerprint changed before decode.");

        ProcessResult probe = await Run(ffprobe, ["-v", "error", "-show_streams", "-of", "json", path], cancellationToken).ConfigureAwait(false);
        int audioStream, audioRate;
        long audioStart, audioEnd;
        try
        {
            var audioFormat = ReadAudioFormat(probe.StandardOutput, source);
            audioStream = audioFormat.StreamIndex;
            audioRate = audioFormat.SampleRate;
            Int128 startNum = (Int128)audioFormat.StartPts * audioRate * audioFormat.TimeBaseNumerator;
            if (startNum % audioFormat.TimeBaseDenominator != 0)
            {
                throw new NotSupportedException("Container audio start PTS does not convert to an exact decoded audio sample.");
            }
            Int128 audioStartDecoded = startNum / audioFormat.TimeBaseDenominator;
            Int128 den = (Int128)audioFormat.TimeBaseDenominator * source.TimeBaseDenominator;
            Int128 nativeStart128 = (((Int128)audioRange.Start * source.TimeBaseNumerator * audioFormat.TimeBaseDenominator) -
                ((Int128)audioFormat.StartPts * audioFormat.TimeBaseNumerator * source.TimeBaseDenominator)) * audioRate;
            Int128 nativeEnd128 = (((Int128)audioRange.End * source.TimeBaseNumerator * audioFormat.TimeBaseDenominator) -
                ((Int128)audioFormat.StartPts * audioFormat.TimeBaseNumerator * source.TimeBaseDenominator)) * audioRate;
            if (nativeStart128 < 0 || nativeEnd128 <= nativeStart128 || nativeStart128 % den != 0 || nativeEnd128 % den != 0)
            {
                throw new NotSupportedException("Preview range does not intersect exact native/derivative sample boundaries.");
            }
            audioStart = checked((long)(audioStartDecoded + (nativeStart128 / den)));
            audioEnd = checked((long)(audioStartDecoded + (nativeEnd128 / den)));
        }
        catch (Exception ex) when (ex is KeyNotFoundException or FormatException or OverflowException or JsonException)
        { throw new InvalidDataException("Source stream clock metadata is missing or invalid.", ex); }
        int frameBytes = checked(source.Width * source.Height * 4);
        string temp = Path.Join(Path.GetTempPath(), "trackdub-semantic-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(temp);
        try
        {
            string rgba = Path.Join(temp, "selected.rgba"), pcm = Path.Join(temp, "mono.f32");
            string nonce = Guid.NewGuid().ToString("N");
            string frameMarker = "semanticframe" + nonce, sourceMarker = "semanticsource" + nonce, derivativeMarker = "semanticderivative" + nonce;
            string vf = FormattableString.Invariant($"select=gte(pts\\,{framePts}),format=rgba,showinfo@{frameMarker}");
            ProcessResult video = await Run(ffmpeg, ["-nostdin", "-hide_banner", "-loglevel", "info", "-nostats", "-xerror",
                "-copyts", "-filter_threads", "1", "-threads", "1", "-noautorotate", "-i", path, "-map", $"0:{source.StreamIndex}", "-an", "-sn", "-dn",
                "-vf", vf, "-frames:v", "2", "-fps_mode", "passthrough", "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgba", "-y", rgba], cancellationToken).ConfigureAwait(false);
            long size = new FileInfo(rgba).Length;
            if (size != frameBytes && size != 2L * frameBytes)
                throw new InvalidDataException("Exact source frame is missing or has unexpected size.");
            ValidateFrameLog(video.StandardError, frameMarker, source, framePts, (int)(size / frameBytes));
            byte[] bytes = new byte[frameBytes];
            await using (var file = File.OpenRead(rgba))
                await file.ReadExactlyAsync(bytes, cancellationToken).ConfigureAwait(false);

            // Native clock trimmed before resetting to derivative clock. Both pre- and post-resample
            // frame PTS/sample counts are checked; async resampling/padding/silence insertion is forbidden.
            string af = FormattableString.Invariant($"atrim=start_pts={audioStart}:end_pts={audioEnd},ashowinfo@{sourceMarker},asetpts=PTS-STARTPTS,aformat=channel_layouts=mono,aresample=16000:async=0,asettb=1/16000,ashowinfo@{derivativeMarker}");
            ProcessResult audio = await Run(ffmpeg, ["-nostdin", "-hide_banner", "-loglevel", "info", "-nostats", "-xerror",
                "-copyts", "-filter_threads", "1", "-threads", "1", "-i", path, "-map", $"0:{audioStream}", "-vn", "-sn", "-dn", "-af", af,
                "-c:a", "pcm_f32le", "-f", "f32le", "-fs", ((count * sizeof(float)) + 4096).ToString(CultureInfo.InvariantCulture), "-y", pcm], cancellationToken).ConfigureAwait(false);
            ValidateAudioLog(audio.StandardError, sourceMarker, audioStart, audioEnd, audioRate);
            ValidateAudioLog(audio.StandardError, derivativeMarker, 0, count, Rate);
            if (new FileInfo(pcm).Length != checked(count * sizeof(float)))
                throw new InvalidDataException("Decoded derivative length disagrees with exact source-clock range.");
            byte[] raw = await File.ReadAllBytesAsync(pcm, cancellationToken).ConfigureAwait(false);
            var (samples, audioHash, gain) = Normalize(raw);
            original.Position = 0;
            if (!string.Equals(Convert.ToHexString(await SHA256.HashDataAsync(original, cancellationToken).ConfigureAwait(false)),
                source.Sha256, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException("Source bytes changed during decode.");
            await using var current = File.OpenRead(path);
            if (!string.Equals(Convert.ToHexString(await SHA256.HashDataAsync(current, cancellationToken).ConfigureAwait(false)),
                source.Sha256, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException("Source pathname no longer points at the verified bytes.");
            return new(new(framePts, source.Width, source.Height, bytes), Convert.ToHexString(SHA256.HashData(bytes)),
                audioRange, samples, audioHash, gain);
        }
        finally { Directory.Delete(temp, recursive: true); }
    }

    private async Task<ProcessResult> Run(string tool, IReadOnlyList<string> args, CancellationToken ct)
    {
        ProcessResult result = await runner.RunAsync(tool, args, ct, Options).ConfigureAwait(false);
        if (result.ExitCode != 0 || result.StandardErrorTruncated || result.StandardOutputTruncated)
            throw new InvalidDataException("Exact semantic decode failed or emitted truncated proof.");
        return result;
    }

    internal static long ValidateRequest(VisualSourceKey source, long framePts, VisualInterval audioRange)
    {
        ArgumentNullException.ThrowIfNull(source);
        if (source.OriginPts != 0 || source.Rotation != 0 || source.SarNumerator != source.SarDenominator ||
            source.StreamIndex < 0 || (long)source.Width * source.Height > 4096L * 4096 || framePts < 0 || framePts >= ExactDoubleLimit ||
            !audioRange.Contains(new(framePts, checked(framePts + 1))))
            throw new NotSupportedException("Exact semantic decode requires zero-origin unrotated square-pixel source and frame within derivative.");
        source.SampleRangeCovering(audioRange, Rate); // domain range/source validation
        long count = ExactSample(source, audioRange.End, Rate) - ExactSample(source, audioRange.Start, Rate);
        if (count is <= 0 or > MaxAudioSamples)
            throw new ArgumentOutOfRangeException(nameof(audioRange), "Preview derivative must be at most 60 seconds.");
        return count;
    }

    private static long ExactSample(VisualSourceKey source, long pts, int rate)
    {
        Int128 scaled = (Int128)pts * source.TimeBaseNumerator * rate;
        if (scaled % source.TimeBaseDenominator != 0)
            throw new NotSupportedException("Preview range does not intersect exact native/derivative sample boundaries.");
        return checked((long)(scaled / source.TimeBaseDenominator));
    }

    internal static (int Stream, int Rate) ValidateProbe(string json, VisualSourceKey source)
    {
        var audio = ReadSourceStreams(json, source);
        return (audio.Stream, audio.Rate);
    }

    internal static RegionalSourceAudioFormat ReadAudioFormat(string json, VisualSourceKey source)
    {
        using var doc = JsonDocument.Parse(json);
        var streams = doc.RootElement.GetProperty("streams").EnumerateArray().ToArray();
        var video = streams.Single(v => Number(v, "index") == source.StreamIndex);
        ValidateVideoStream(video, source);
        var audios = streams.Where(v => Value(v, "codec_type") == "audio").ToArray();
        if (audios.Length != 1)
        {
            throw new NotSupportedException("Regional audio requires one unambiguous original audio stream.");
        }
        var audio = audios[0];
        if (!TryGetRequiredNumber(audio, "index", out long streamIndex) ||
            !TryGetRequiredNumber(audio, "sample_rate", out long rateLong) ||
            !TryGetRequiredNumber(audio, "channels", out long channelsLong) ||
            !TryGetRequiredNumber(audio, "start_pts", out long startPts) ||
            !audio.TryGetProperty("time_base", out var timeBaseElement) ||
            !TryParseRational(timeBaseElement.ToString(), out int tbNum, out int tbDen))
        {
            throw new NotSupportedException("Original audio stream metadata (sample_rate, channels, start_pts, time_base) is missing or invalid.");
        }
        int rate = checked((int)rateLong);
        int channels = checked((int)channelsLong);
        if (rate is < 8000 or > 192000 || channels is < 1 or > 64)
        {
            throw new NotSupportedException("Unsupported original audio sample rate or channel count.");
        }
        long? durationPts = null;
        if (audio.TryGetProperty("duration_ts", out var durationElement) &&
            durationElement.ValueKind != JsonValueKind.Null &&
            !string.IsNullOrWhiteSpace(durationElement.ToString()))
        {
            long parsedDuration = long.Parse(durationElement.ToString(), CultureInfo.InvariantCulture);
            if (parsedDuration <= 0)
            {
                throw new NotSupportedException("Original audio duration metadata is invalid.");
            }
            durationPts = parsedDuration;
        }
        var format = new RegionalSourceAudioFormat(
            checked((int)streamIndex), rate, channels, startPts, tbNum, tbDen, durationPts);
        format.Validate();
        return format;
    }

    private static bool TryGetRequiredNumber(JsonElement element, string name, out long value)
    {
        value = 0;
        return element.TryGetProperty(name, out var prop) &&
            prop.ValueKind != JsonValueKind.Null &&
            long.TryParse(prop.ToString(), NumberStyles.Integer, CultureInfo.InvariantCulture, out value);
    }

    private static bool TryParseRational(string value, out int numerator, out int denominator)
    {
        numerator = 0;
        denominator = 0;
        var parts = value.Split('/');
        return parts.Length == 2 &&
            int.TryParse(parts[0], NumberStyles.None, CultureInfo.InvariantCulture, out numerator) &&
            int.TryParse(parts[1], NumberStyles.None, CultureInfo.InvariantCulture, out denominator) &&
            numerator > 0 && denominator > 0;
    }

    private static (int Stream, int Rate, JsonElement Audio) ReadSourceStreams(string json, VisualSourceKey source)
    {
        using var doc = JsonDocument.Parse(json);
        var streams = doc.RootElement.GetProperty("streams").EnumerateArray().ToArray();
        var video = streams.Single(v => Number(v, "index") == source.StreamIndex);
        ValidateVideoStream(video, source);
        var audios = streams.Where(v => Value(v, "codec_type") == "audio").ToArray();
        if (audios.Length != 1) throw new NotSupportedException("Preview requires one unambiguous original audio stream.");
        var audio = audios[0];
        int rate = checked((int)Number(audio, "sample_rate"));
        if (rate is < 8000 or > 192000 || Number(audio, "start_pts") != 0 ||
            !SameRational(Value(audio, "time_base"), 1, rate))
            throw new NotSupportedException("Audio must have a zero-origin native sample clock.");
        return (checked((int)Number(audio, "index")), rate, audio.Clone());
    }

    private static string Value(JsonElement x, string name) => x.GetProperty(name).ToString();
    private static long Number(JsonElement x, string name) => long.Parse(Value(x, name), CultureInfo.InvariantCulture);
    private static bool SameRational(string value, int num, int den)
    {
        var parts = value.Split('/');
        return parts.Length == 2 && int.TryParse(parts[0], CultureInfo.InvariantCulture, out int a) &&
            int.TryParse(parts[1], CultureInfo.InvariantCulture, out int b) && a > 0 && b > 0 && (long)a * den == (long)b * num;
    }

    private static void ValidateVideoStream(JsonElement video, VisualSourceKey source)
    {
        bool durationMismatch = video.TryGetProperty("duration_ts", out var durationProp) &&
            durationProp.ValueKind != JsonValueKind.Null &&
            !string.IsNullOrWhiteSpace(durationProp.ToString()) &&
            long.Parse(durationProp.ToString(), CultureInfo.InvariantCulture) != source.DurationPts;
        if (Value(video, "codec_type") != "video" || Number(video, "start_pts") != 0 ||
            durationMismatch || Number(video, "width") != source.Width || Number(video, "height") != source.Height ||
            !SameRational(Value(video, "time_base"), source.TimeBaseNumerator, source.TimeBaseDenominator) ||
            (video.TryGetProperty("sample_aspect_ratio", out var sar) && sar.ToString() is not ("1:1" or "1/1" or "0:1" or "0/1")) ||
            (video.TryGetProperty("side_data_list", out var sides) && sides.EnumerateArray().Any(s =>
                s.TryGetProperty("rotation", out var rot) && rot.GetInt32() != 0)))
            throw new NotSupportedException("Video stream geometry or source clock differs from the reviewed map.");
        if (video.TryGetProperty("tags", out var tags) && tags.TryGetProperty("rotate", out var rotate) &&
            rotate.GetString() != "0")
            throw new NotSupportedException("Rotated source is not supported by exact semantic decode.");
    }

    internal static void ValidateFrameLog(string log, string marker, VisualSourceKey source, long pts, int written)
    {
        string[] lines = log.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries)
            .Where(l => l.StartsWith($"[showinfo@{marker} @ ", StringComparison.Ordinal)).ToArray();
        var configs = lines.Select(l => Regex.Match(l, @"config in time_base:\s*(\d+/\d+)")).Where(m => m.Success).ToArray();
        if (configs.Length != 1 || !SameRational(configs[0].Groups[1].Value, source.TimeBaseNumerator, source.TimeBaseDenominator))
            throw new InvalidDataException("Exact frame timebase proof missing.");
        var frames = lines.Select(l => Regex.Match(l, @"\bn:\s*(\d+)\s+pts:\s*(-?\d+).*?\bfmt:rgba\b.*?\bsar:[01]/1\b.*?\bs:(\d+)x(\d+)")).Where(m => m.Success).ToArray();
        if (frames.Length < written || written is not (1 or 2) ||
            N(frames[0], 1) != 0 || N(frames[0], 2) != pts || N(frames[0], 3) != source.Width || N(frames[0], 4) != source.Height ||
            (written == 2 && (N(frames[1], 1) != 1 || N(frames[1], 2) <= pts || N(frames[1], 3) != source.Width || N(frames[1], 4) != source.Height)))
            throw new InvalidDataException("Exact requested frame absent, ambiguous or geometry changed.");
    }

    internal static void ValidateAudioLog(string log, string marker, long start, long end, int rate,
        bool requireTimeBaseConfig = false)
    {
        string[] lines = log.Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries)
            .Where(l => l.StartsWith($"[ashowinfo@{marker} @ ", StringComparison.Ordinal))
            .ToArray();
        long next = start, expectedIndex = 0;
        foreach (string line in lines)
        {
            if (line.Contains("config in ", StringComparison.Ordinal))
            {
                continue;
            }
            Match m = Regex.Match(line,
                @"\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?).*?\brate:(\d+)\s+nb_samples:(\d+)");
            if (!m.Success)
            {
                // Support legacy unit-test synthetic log lines that omit pts_time when timebase proof is not requested.
                if (requireTimeBaseConfig)
                {
                    throw new InvalidDataException("Decoded audio timebase proof (pts_time at 1/sample_rate) is missing.");
                }
                m = Regex.Match(line, @"\bn:\s*(\d+)\s+pts:\s*(-?\d+).*?\brate:(\d+)\s+nb_samples:(\d+)");
                if (!m.Success || N(m, 1) != expectedIndex++ || N(m, 2) != next || N(m, 3) != rate || N(m, 4) <= 0)
                    throw new InvalidDataException("Audio timestamp or native sample continuity cannot be established.");
                next = checked(next + N(m, 4));
                continue;
            }

            long pts = N(m, 2);
            long frameIndex = N(m, 1);
            long frameRate = N(m, 4);
            long sampleCount = N(m, 5);
            if (frameIndex != expectedIndex++ || pts != next || frameRate != rate || sampleCount <= 0)
                throw new InvalidDataException(
                    $"Audio timestamp or native sample continuity cannot be established (expected n:{expectedIndex - 1} pts:{next} rate:{rate}, got: {line.Trim()}).");
            if (requireTimeBaseConfig)
            {
                double ptsTime = double.Parse(m.Groups[3].Value, CultureInfo.InvariantCulture);
                double expectedSeconds = pts / (double)rate;
                double tolerance = Math.Max(1e-5, Math.Abs(expectedSeconds) * 1e-4);
                if (!double.IsFinite(ptsTime) || Math.Abs(ptsTime - expectedSeconds) > tolerance)
                {
                    throw new InvalidDataException("Decoded audio timebase does not match 1/sample_rate.");
                }
            }
            next = checked(next + sampleCount);
        }
        if (expectedIndex == 0 || next != end) throw new InvalidDataException("Audio proof does not cover exact requested range.");
    }

    private static long N(Match m, int group) => long.Parse(m.Groups[group].Value, CultureInfo.InvariantCulture);

    private static (float[] Samples, string Hash, double Gain) Normalize(byte[] raw)
    {
        float[] samples = new float[raw.Length / sizeof(float)];
        double peak = 0;
        for (int i = 0; i < samples.Length; i++)
        {
            float v = BinaryPrimitives.ReadSingleLittleEndian(raw.AsSpan(i * sizeof(float)));
            if (!float.IsFinite(v)) throw new InvalidDataException("Non-finite derivative audio.");
            samples[i] = v;
            peak = Math.Max(peak, Math.Abs(v));
        }
        double gain = peak > 1 ? 1 / peak : 1;
        for (int i = 0; i < samples.Length; i++)
        {
            samples[i] = (float)(samples[i] * gain);
            BinaryPrimitives.WriteSingleLittleEndian(raw.AsSpan(i * sizeof(float)), samples[i]);
        }
        return (samples, Convert.ToHexString(SHA256.HashData(raw)), gain);
    }
}
