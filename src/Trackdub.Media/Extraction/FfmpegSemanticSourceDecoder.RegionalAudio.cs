using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using Trackdub.Contracts.SemanticPrompts;
using Trackdub.Domain.VisualTracking;
using Trackdub.Media.Process;
using Trackdub.Media.Waveforms;

namespace Trackdub.Media.Extraction;

public sealed partial class FfmpegSemanticSourceDecoder
{
    private const int SamAudioSampleRate = 48000;
    private const int MaxRegionSamples = 60 * SamAudioSampleRate;

    public async Task<RegionalSourceAudioFormat> ProbeAsync(string sourcePath, VisualSourceKey source,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(source);
        new VisualMap(source, [], [], [], []).Validate();
        string path = Path.GetFullPath(sourcePath);
        await using var original = File.OpenRead(path);
        await RequireOriginalHashAsync(original, source.Sha256, cancellationToken).ConfigureAwait(false);
        var probe = await Run(tools.ResolveFfprobePath(allowAutoDownload: false),
            ["-v", "error", "-show_streams", "-of", "json", path], cancellationToken).ConfigureAwait(false);
        try
        {
            return ReadAudioFormat(probe.StandardOutput, source);
        }
        catch (Exception ex) when (ex is KeyNotFoundException or FormatException or OverflowException or JsonException)
        {
            throw new InvalidDataException("Original audio stream metadata is missing or invalid.", ex);
        }
    }

    public async Task<RegionalSourceAudioReceipt> DecodeRegionAsync(string sourcePath, VisualSourceKey source,
        RegionalSourceAudioFormat audioFormat, RegionalAudioTrimPlan trimPlan, string inputWavePath,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(audioFormat);
        ArgumentNullException.ThrowIfNull(trimPlan);
        if (audioFormat != trimPlan.AudioFormat)
        {
            throw new ArgumentException("Audio format does not match the trim plan.", nameof(audioFormat));
        }
        if (trimPlan.IsBlocked || trimPlan.EffectiveRange is not { } effective)
        {
            throw new InvalidOperationException(trimPlan.BlockedReason ?? "Audio trim plan is blocked.");
        }
        new VisualMap(source, [], [], [], []).Validate();
        if (source.OriginPts != 0 || source.Rotation != 0 || source.SarNumerator != source.SarDenominator ||
            source.StreamIndex < 0 || (long)source.Width * source.Height > 4096L * 4096 ||
            effective.Start < 0 || effective.End <= effective.Start)
        {
            throw new NotSupportedException("Regional audio decode requires a zero-origin unrotated square-pixel source.");
        }

        long count = checked(trimPlan.EndSample48Khz - trimPlan.StartSample48Khz);
        long nativeCount = checked(trimPlan.NativeEndSample - trimPlan.NativeStartSample);
        if (count is <= 0 or > MaxRegionSamples ||
            (Int128)count * trimPlan.AudioFormat.SampleRate != (Int128)nativeCount * SamAudioSampleRate)
        {
            throw new ArgumentOutOfRangeException(nameof(trimPlan),
                "Unsupported SAM-Audio region length or native/48 kHz sample count mismatch.");
        }

        string path = Path.GetFullPath(sourcePath);
        var probed = await ProbeAsync(path, source, cancellationToken).ConfigureAwait(false);
        if (probed != trimPlan.AudioFormat)
        {
            throw new InvalidDataException("Original audio stream format changed after trim planning.");
        }

        string nonce = Guid.NewGuid().ToString("N");
        string nativeMarker = "samaudiosource" + nonce;
        string monoMarker = "samaudiomono" + nonce;
        string filter = CreateRegionAudioFilter(probed.Channels, trimPlan.AudioStreamStartPts,
            trimPlan.AudioStreamEndPts, nativeMarker, monoMarker);
        string rawPath = Path.Join(Path.GetDirectoryName(inputWavePath), $"sam-audio-{nonce}.f32");
        try
        {
            ProcessResult audio = await Run(tools.ResolveFfmpegPath(allowAutoDownload: false),
                ["-nostdin", "-hide_banner", "-loglevel", "info", "-nostats", "-xerror", "-copyts", "-filter_threads", "1",
                 "-threads", "1", "-i", path, "-map", FormattableString.Invariant($"0:{probed.StreamIndex}"), "-vn", "-sn", "-dn",
                 "-af", filter, "-c:a", "pcm_f32le", "-f", "f32le", "-fs",
                 ((count * sizeof(float)) + 4096).ToString(CultureInfo.InvariantCulture), "-n", rawPath],
                cancellationToken).ConfigureAwait(false);
            ValidateAudioLog(audio.StandardError, nativeMarker, trimPlan.AudioStreamStartPts,
                trimPlan.AudioStreamEndPts, probed.SampleRate, requireTimeBaseConfig: true);
            ValidateAudioLog(audio.StandardError, monoMarker, 0, count, SamAudioSampleRate,
                requireTimeBaseConfig: true);
            if (new FileInfo(rawPath).Length != count * sizeof(float))
                throw new InvalidDataException("SAM-Audio input disagrees with the exact source-clock sample count.");

            byte[] raw = await File.ReadAllBytesAsync(rawPath, cancellationToken).ConfigureAwait(false);
            var (samples, _, gain) = Normalize(raw);
            await using var current = File.OpenRead(path);
            await RequireOriginalHashAsync(current, source.Sha256, cancellationToken).ConfigureAwait(false);
            await WavePcm16.WriteMonoAsync(inputWavePath, samples, SamAudioSampleRate, cancellationToken).ConfigureAwait(false);
            string hash = await VerifyRegionWaveAsync(inputWavePath, count, cancellationToken).ConfigureAwait(false);
            return new(probed.StreamIndex, probed.SampleRate, probed.Channels,
                trimPlan.NativeStartSample, trimPlan.NativeEndSample,
                trimPlan.StartSample48Khz, trimPlan.EndSample48Khz, gain, hash);
        }
        finally { File.Delete(rawPath); }
    }

    public async Task<RegionalSourceAudioReceipt> DecodeRegionAsync(string sourcePath, VisualSourceKey source,
        VisualInterval range, string inputWavePath, CancellationToken cancellationToken)
    {
        ValidateRequest(source, range.Start, range);
        long start48 = ExactSample(source, range.Start, SamAudioSampleRate);
        long end48 = ExactSample(source, range.End, SamAudioSampleRate);
        long count = end48 - start48;
        if (count is <= 0 or > MaxRegionSamples)
            throw new ArgumentOutOfRangeException(nameof(range), "Unsupported SAM-Audio region length.");

        string path = Path.GetFullPath(sourcePath);
        await using var original = File.OpenRead(path);
        await RequireOriginalHashAsync(original, source.Sha256, cancellationToken).ConfigureAwait(false);
        var probe = await Run(tools.ResolveFfprobePath(allowAutoDownload: false),
            ["-v", "error", "-show_streams", "-of", "json", path], cancellationToken).ConfigureAwait(false);
        int streamIndex, rate, channels;
        try
        {
            var stream = ReadSourceStreams(probe.StandardOutput, source);
            (streamIndex, rate) = (stream.Stream, stream.Rate);
            channels = checked((int)Number(stream.Audio, "channels"));
        }
        catch (Exception ex) when (ex is KeyNotFoundException or FormatException or OverflowException or JsonException)
        {
            throw new InvalidDataException("Original audio stream metadata is missing or invalid.", ex);
        }

        long nativeStart = ExactSample(source, range.Start, rate);
        long nativeEnd = ExactSample(source, range.End, rate);
        string nonce = Guid.NewGuid().ToString("N");
        string nativeMarker = "samaudiosource" + nonce;
        string monoMarker = "samaudiomono" + nonce;
        string filter = CreateRegionAudioFilter(channels, nativeStart, nativeEnd, nativeMarker, monoMarker);
        string rawPath = Path.Join(Path.GetDirectoryName(inputWavePath), $"sam-audio-{nonce}.f32");
        try
        {
            ProcessResult audio = await Run(tools.ResolveFfmpegPath(allowAutoDownload: false),
                ["-nostdin", "-hide_banner", "-loglevel", "info", "-nostats", "-xerror", "-copyts", "-filter_threads", "1",
                 "-threads", "1", "-i", path, "-map", FormattableString.Invariant($"0:{streamIndex}"), "-vn", "-sn", "-dn",
                 "-af", filter, "-c:a", "pcm_f32le", "-f", "f32le", "-fs",
                 ((count * sizeof(float)) + 4096).ToString(CultureInfo.InvariantCulture), "-n", rawPath],
                cancellationToken).ConfigureAwait(false);
            ValidateAudioLog(audio.StandardError, nativeMarker, nativeStart, nativeEnd, rate);
            ValidateAudioLog(audio.StandardError, monoMarker, 0, count, SamAudioSampleRate);
            if (new FileInfo(rawPath).Length != count * sizeof(float))
                throw new InvalidDataException("SAM-Audio input disagrees with the exact source-clock sample count.");

            byte[] raw = await File.ReadAllBytesAsync(rawPath, cancellationToken).ConfigureAwait(false);
            var (samples, _, gain) = Normalize(raw);
            await using var current = File.OpenRead(path);
            await RequireOriginalHashAsync(current, source.Sha256, cancellationToken).ConfigureAwait(false);
            await WavePcm16.WriteMonoAsync(inputWavePath, samples, SamAudioSampleRate, cancellationToken).ConfigureAwait(false);
            string hash = await VerifyRegionWaveAsync(inputWavePath, count, cancellationToken).ConfigureAwait(false);
            return new(streamIndex, rate, channels, nativeStart, nativeEnd, start48, end48, gain, hash);
        }
        finally { File.Delete(rawPath); }
    }

    internal static string CreateRegionAudioFilter(int channels, long start, long end, string nativeMarker, string monoMarker)
    {
        if (channels is < 1 or > 64)
            throw new NotSupportedException("Unsupported original audio channel count.");
        string mean = string.Join("+", Enumerable.Range(0, channels)
            .Select(channel => FormattableString.Invariant($"1*c{channel}")));
        // pan normalizes the equal weights with the '<' operator. A float path preserves headroom.
        return FormattableString.Invariant($"atrim=start_pts={start}:end_pts={end},ashowinfo@{nativeMarker},asetpts=PTS-STARTPTS,aformat=sample_fmts=flt,pan=mono|c0<{mean},aresample=48000:async=0,asettb=1/48000,ashowinfo@{monoMarker}");
    }

    public Task<string> VerifyRegionWaveAsync(string wavePath, long sampleCount48Khz, CancellationToken cancellationToken) =>
        VerifyCandidateWaveAsync(wavePath, SamAudioSampleRate, sampleCount48Khz, cancellationToken);

    public async Task<string> VerifyCandidateWaveAsync(string wavePath, int sampleRate, long sampleCount, CancellationToken cancellationToken)
    {
        if (sampleRate is not (8000 or 16000 or 48000) || sampleCount <= 0)
            throw new ArgumentException("Unsupported candidate sample clock.");
        await using var wave = File.OpenRead(wavePath);
        var info = await WavePcm16.ReadInfoAsync(wave, cancellationToken).ConfigureAwait(false);
        if (info.SampleRate != sampleRate || info.ChannelCount != 1 || info.SampleFrames != sampleCount)
            throw new InvalidDataException("Expected mono PCM16 on the exact requested regional sample clock.");
        wave.Position = 0;
        return Convert.ToHexString(await SHA256.HashDataAsync(wave, cancellationToken).ConfigureAwait(false));
    }

    private static async Task RequireOriginalHashAsync(Stream source, string expected, CancellationToken cancellationToken)
    {
        string actual = Convert.ToHexString(await SHA256.HashDataAsync(source, cancellationToken).ConfigureAwait(false));
        if (!string.Equals(actual, expected, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Original source bytes differ from the reviewed map.");
    }
}
