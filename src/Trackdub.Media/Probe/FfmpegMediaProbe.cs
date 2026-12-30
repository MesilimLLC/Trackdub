using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;
using Trackdub.Contracts;
using Trackdub.Domain.Media;
using Trackdub.Media.Process;

namespace Trackdub.Media.Probe;

public sealed class FfmpegMediaProbe : IMediaProbe
{
    private const int ProbeMaxStandardOutputCharacters = 128 * 1024 * 1024;
    private const double OpenEndedReadHorizonSeconds = 86_400_000d;
    private const double MaxFfprobeIntervalSeconds = 9_000_000_000_000d;
    private static readonly ProcessRunOptions ProbeProcessOptions = new(
        Timeout: TimeSpan.FromSeconds(30),
        MaxStandardOutputCharacters: ProbeMaxStandardOutputCharacters);

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNameCaseInsensitive = true
    };

    private const int MaxCachedSnapshots = 128;
    private static readonly object SnapshotCacheLock = new();
    private static readonly Dictionary<string, CachedSnapshot> SnapshotCache = new(
        OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal);
    private sealed record CachedSnapshot(long Length, long WriteTicks, MediaProbeSnapshot Snapshot, long AccessSequence);
    private static long snapshotAccessSequence;

    private readonly record struct ProbeCacheKey(string Value);

    private readonly record struct VideoPacket(double Start, double Decoded, double Duration, bool IsKeyframe);

    private sealed record VideoTail(
        double LastFrameSeconds,
        double ConfirmedEndSeconds,
        double EstimatedEndSeconds,
        bool IsEndCertain);

    private readonly record struct FfprobeCommand(string FfprobePath, string SourcePath);

    private readonly record struct SourceFingerprint(long Length, long WriteTicks)
    {
        public static SourceFingerprint From(FileInfo info) =>
            new(info.Length, info.LastWriteTimeUtc.Ticks);

        public static bool TryRefresh(FileInfo info, out SourceFingerprint fingerprint)
        {
            try
            {
                info.Refresh();
                if (!info.Exists)
                {
                    fingerprint = default;
                    return false;
                }

                fingerprint = From(info);
                return true;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                fingerprint = default;
                return false;
            }
        }
    }

    private readonly IProcessRunner processRunner;
    private readonly IFfmpegToolResolver toolResolver;

    public FfmpegMediaProbe(string? ffmpegPath = null, string? ffprobePath = null)
        : this(new ProcessRunner(), ffmpegPath, ffprobePath)
    {
    }

    internal FfmpegMediaProbe(IProcessRunner processRunner, string? ffmpegPath = null, string? ffprobePath = null)
        : this(processRunner, new FfmpegToolResolver(ffmpegPath, ffprobePath))
    {
    }

    internal FfmpegMediaProbe(IProcessRunner processRunner, IFfmpegToolResolver toolResolver)
    {
        this.processRunner = processRunner;
        this.toolResolver = toolResolver;
    }

    public async Task<MediaProbeSnapshot> ProbeAsync(string sourcePath, CancellationToken cancellationToken)
    {
        string fullSourcePath = Path.GetFullPath(sourcePath);
        if (!File.Exists(fullSourcePath))
        {
            throw new FileNotFoundException("Source media file was not found.", fullSourcePath);
        }

        var sourceInfo = new FileInfo(fullSourcePath);
        SourceFingerprint fingerprint = SourceFingerprint.From(sourceInfo);
        string ffprobePath = toolResolver.ResolveFfprobePath();
        // Key on the resolved binary as well as the file: two probe instances can be pointed at
        // different ffprobe builds that report different metadata for the same file.
        var cacheKey = new ProbeCacheKey(ffprobePath + '\0' + fullSourcePath);

        if (TryGetCachedSnapshot(cacheKey, fingerprint, out MediaProbeSnapshot? cachedSnapshot))
        {
            return cachedSnapshot;
        }

        var command = new FfprobeCommand(ffprobePath, fullSourcePath);
        ProcessResult result = await RunFfprobeAsync(command, cancellationToken).ConfigureAwait(false);
        FfprobePayload payload = ParsePayload(result);
        MediaProbeSnapshot snapshot = await ConfirmVideoEndAsync(command, payload, CreateSnapshot(payload), cancellationToken)
            .ConfigureAwait(false);

        // Only cache the snapshot under metadata that still describes the probed bytes; if the
        // file changed while ffprobe ran, the key would no longer match its contents.
        if (!SourceFingerprint.TryRefresh(sourceInfo, out SourceFingerprint updated))
        {
            return snapshot;
        }

        if (updated == fingerprint)
        {
            StoreSnapshot(cacheKey, fingerprint, snapshot);
        }

        return snapshot;
    }

    public async Task<bool> HasVideoFramesBetweenAsync(
        string sourcePath,
        double fromSeconds,
        double toSeconds,
        CancellationToken cancellationToken)
    {
        var command = new FfprobeCommand(toolResolver.ResolveFfprobePath(), Path.GetFullPath(sourcePath));
        FfprobePayload payload = ParsePayload(await RunFfprobeAsync(command, cancellationToken).ConfigureAwait(false));
        MediaVideoStream? video = CreateSnapshot(payload).VideoStreams.FirstOrDefault();
        if (video is null)
        {
            return false;
        }

        double fileStartSeconds = ParseOrDefault(payload.Format!.StartTime, 0d);
        double from = fromSeconds + fileStartSeconds;
        double to = toSeconds + fileStartSeconds;
        // ffprobe can start reading after the requested time (mostly in MPEG-TS and FLV), and it stops at the first packet
        // shown after the end time, which can be stored before a reordered frame inside the window. So read a wider part,
        // and rule frames out only if that part covers the window: frames stored before a keyframe are shown before it, and
        // no packet is shown before it is decoded.
        const double marginSeconds = 10d;
        (double? From, double? To)[] reads = [(from - marginSeconds, to + marginSeconds), (from - marginSeconds, null), (null, null)];
        foreach ((double? readFrom, double? readTo) in reads)
        {
            VideoPacket[]? packets = await ReadPacketsAsync(command, video, readFrom, readTo, cancellationToken).ConfigureAwait(false);
            if (packets is null ||
                packets.Any(packet => !double.IsFinite(packet.Start) || (packet.Start >= from && packet.Start < to)))
            {
                return true;
            }

            bool coversStart = readFrom is null || packets.Any(packet => packet.IsKeyframe && packet.Start <= from);
            bool coversEnd = readTo is null || packets.Any(packet => packet.Decoded >= to);
            if (coversStart && coversEnd)
            {
                return false;
            }
        }

        return false;
    }

    private static bool TryGetCachedSnapshot(
        ProbeCacheKey cacheKey,
        SourceFingerprint fingerprint,
        [System.Diagnostics.CodeAnalysis.NotNullWhen(true)] out MediaProbeSnapshot? snapshot)
    {
        lock (SnapshotCacheLock)
        {
            return TryGetCachedSnapshotCore(cacheKey, fingerprint, out snapshot);
        }
    }

    private static bool TryGetCachedSnapshotCore(
        ProbeCacheKey cacheKey,
        SourceFingerprint fingerprint,
        [System.Diagnostics.CodeAnalysis.NotNullWhen(true)] out MediaProbeSnapshot? snapshot)
    {
        if (!SnapshotCache.TryGetValue(cacheKey.Value, out CachedSnapshot? cached))
        {
            snapshot = null;
            return false;
        }

        if (cached.Length != fingerprint.Length)
        {
            SnapshotCache.Remove(cacheKey.Value);
            snapshot = null;
            return false;
        }

        if (cached.WriteTicks != fingerprint.WriteTicks)
        {
            SnapshotCache.Remove(cacheKey.Value);
            snapshot = null;
            return false;
        }

        SnapshotCache[cacheKey.Value] = cached with { AccessSequence = ++snapshotAccessSequence };
        snapshot = cached.Snapshot;
        return true;
    }

    private static void StoreSnapshot(
        ProbeCacheKey cacheKey,
        SourceFingerprint fingerprint,
        MediaProbeSnapshot snapshot)
    {
        lock (SnapshotCacheLock)
        {
            EvictIfNeeded(cacheKey);
            SnapshotCache[cacheKey.Value] = new CachedSnapshot(
                fingerprint.Length,
                fingerprint.WriteTicks,
                snapshot,
                ++snapshotAccessSequence);
        }
    }

    private static void EvictIfNeeded(ProbeCacheKey cacheKey)
    {
        if (SnapshotCache.Count < MaxCachedSnapshots)
        {
            return;
        }

        if (SnapshotCache.ContainsKey(cacheKey.Value))
        {
            return;
        }

        string oldest = SnapshotCache.OrderBy(static pair => pair.Value.AccessSequence).First().Key;
        SnapshotCache.Remove(oldest);
    }

    private async Task<ProcessResult> RunFfprobeAsync(
        FfprobeCommand command,
        CancellationToken cancellationToken)
    {
        try
        {
            ProcessResult result = await processRunner.RunAsync(
                command.FfprobePath,
                [
                    "-v", "quiet",
                    "-print_format", "json",
                    "-show_format",
                    "-show_streams",
                    command.SourcePath
                ],
                cancellationToken,
                ProbeProcessOptions).ConfigureAwait(false);

            if (result.ExitCode != 0)
            {
                throw new InvalidOperationException(
                    $"ffprobe failed with exit code {result.ExitCode}: {result.StandardError}".Trim());
            }

            return result;
        }
        catch (Exception ex) when (ex is System.ComponentModel.Win32Exception or FileNotFoundException or DirectoryNotFoundException)
        {
            toolResolver.InvalidateResolvedPaths();
            throw;
        }
    }

    private static FfprobePayload ParsePayload(ProcessResult result)
    {
        FfprobePayload? payload = JsonSerializer.Deserialize<FfprobePayload>(
            result.StandardOutput,
            JsonOptions);

        if (payload?.Format is null)
        {
            throw new InvalidOperationException("ffprobe did not return format metadata.");
        }

        return payload;
    }

    private static MediaProbeSnapshot CreateSnapshot(FfprobePayload payload)
    {
        FfprobeFormat format = payload.Format!;
        IReadOnlyList<MediaAudioStream> audioStreams = payload.Streams
            .Where(static stream => string.Equals(stream.CodecType, "audio", StringComparison.OrdinalIgnoreCase))
            .Select(stream => new MediaAudioStream(
                stream.Index,
                stream.CodecName ?? "unknown",
                stream.Channels ?? 0,
                ParseOrDefault(stream.SampleRate, 0),
                ParseOrDefault(stream.Duration, 0d),
                ResolveEndSeconds(stream, format)))
            .ToArray();

        IReadOnlyList<MediaVideoStream> videoStreams = payload.Streams
            .Where(static stream => string.Equals(stream.CodecType, "video", StringComparison.OrdinalIgnoreCase))
            .Select(stream => new MediaVideoStream(
                stream.Index,
                stream.CodecName ?? "unknown",
                stream.Width ?? 0,
                stream.Height ?? 0,
                ParseFrameRate(stream.AverageFrameRate),
                ParseOrDefault(stream.Duration, 0d),
                stream.PixelFormat,
                stream.ColorSpace,
                stream.ColorTransfer,
                stream.ColorPrimaries,
                ResolveEndSeconds(stream, format)))
            .ToArray();

        IReadOnlyList<MediaSubtitleStream> subtitleStreams = payload.Streams
            .Where(static stream => string.Equals(stream.CodecType, "subtitle", StringComparison.OrdinalIgnoreCase))
            .Select(static stream => new MediaSubtitleStream(
                stream.Index,
                stream.CodecName ?? "unknown",
                stream.Language))
            .ToArray();

        return new MediaProbeSnapshot(
            format.FormatName ?? "unknown",
            format.FormatLongName,
            ParseOrDefault(format.Duration, 0d),
            ParseNullableLong(format.BitRate),
            audioStreams,
            videoStreams,
            subtitleStreams);
    }

    private static double? ResolveEndSeconds(FfprobeStream stream, FfprobeFormat format)
    {
        double fileStartSeconds = ParseOrDefault(format.StartTime, 0d);
        double streamStartSeconds = ParseOrDefault(stream.StartTime, fileStartSeconds) - fileStartSeconds;
        double durationSeconds = ParseOrDefault(stream.Duration, 0d);
        if (double.IsFinite(durationSeconds) && durationSeconds > 0d)
        {
            return streamStartSeconds + durationSeconds;
        }

        if (!TryParseDurationTag(stream.Tags?.Duration, out double tagSeconds))
        {
            return null;
        }

        double? endSeconds = ResolveDurationTagMeaning(stream, format) switch
        {
            DurationTagMeaning.EndTimestamp => tagSeconds - fileStartSeconds,
            DurationTagMeaning.TrackLength => streamStartSeconds + tagSeconds,
            _ => null
        };
        // A track cannot end before it starts, so such a tag is wrong and the packets have to be read.
        return endSeconds > streamStartSeconds ? endSeconds : null;
    }

    // Matroska has no per-track duration, only the DURATION tag. ffmpeg writes the track's end timestamp to it and
    // mkvmerge the track's length. mkvmerge's _STATISTICS tags survive an ffmpeg remux, so they cannot tell which;
    // the container's encoder can, unless someone edited it.
    private static DurationTagMeaning ResolveDurationTagMeaning(FfprobeStream stream, FfprobeFormat format)
    {
        string encoder = format.Tags?.Encoder ?? string.Empty;
        if (encoder.StartsWith("Lavf", StringComparison.Ordinal))
        {
            return DurationTagMeaning.EndTimestamp;
        }

        if (encoder.StartsWith("libebml", StringComparison.Ordinal))
        {
            return DurationTagMeaning.TrackLength;
        }

        // The two readings differ by the track's start timestamp, so for a track that starts at zero either will do.
        const double negligibleStartSeconds = 0.1d;
        return Math.Abs(ParseOrDefault(stream.StartTime, ParseOrDefault(format.StartTime, 0d))) <= negligibleStartSeconds
            ? DurationTagMeaning.EndTimestamp
            : DurationTagMeaning.Unknown;
    }

    private async Task<MediaProbeSnapshot> ConfirmVideoEndAsync(
        FfprobeCommand command,
        FfprobePayload payload,
        MediaProbeSnapshot snapshot,
        CancellationToken cancellationToken)
    {
        if (snapshot.VideoStreams.Count == 0)
        {
            return snapshot;
        }

        MediaVideoStream video = snapshot.VideoStreams[0];
        FfprobeStream stream = payload.Streams.First(candidate => candidate.Index == video.Index);
        double fileStartSeconds = ParseOrDefault(payload.Format!.StartTime, 0d);
        DurationTagMeaning tagMeaning = ResolveDurationTagMeaning(stream, payload.Format!);
        double? endSeconds = video.EndSeconds is double reportedEndSeconds
            ? await ConfirmReportedEndAsync(command, video, stream, reportedEndSeconds, fileStartSeconds, snapshot.DurationSeconds, cancellationToken)
                .ConfigureAwait(false)
            : await ResolveAmbiguousTagEndAsync(
                command,
                video,
                stream,
                fileStartSeconds,
                snapshot.DurationSeconds,
                tagMeaning,
                cancellationToken).ConfigureAwait(false);
        return endSeconds == video.EndSeconds
            ? snapshot
            : snapshot with
            {
                VideoStreams = [video with { EndSeconds = endSeconds }, .. snapshot.VideoStreams.Skip(1)]
            };
    }

    // An MP4 track's duration adds up decode-order packet durations, so with reordered variable-rate frames it can end
    // seconds before the last frame is shown. If the video is the longest track, the file's duration is short as well.
    private async Task<double> ConfirmReportedEndAsync(
        FfprobeCommand command,
        MediaVideoStream video,
        FfprobeStream stream,
        double reportedEndSeconds,
        double fileStartSeconds,
        double fileDurationSeconds,
        CancellationToken cancellationToken)
    {
        const double suspiciousGapSeconds = 0.5d;
        bool mayEndLater = stream.ReorderedFrames > 0 || fileDurationSeconds - reportedEndSeconds > suspiciousGapSeconds;
        if (video.DurationSeconds <= 0d || !mayEndLater)
        {
            return reportedEndSeconds;
        }

        VideoTail? tail = await ReadVideoTailAsync(command, video, reportedEndSeconds + fileStartSeconds, cancellationToken)
            .ConfigureAwait(false);
        if (tail is null)
        {
            return reportedEndSeconds;
        }

        return Math.Max(reportedEndSeconds, tail.ConfirmedEndSeconds - fileStartSeconds);
    }

    private async Task<double?> ResolveAmbiguousTagEndAsync(
        FfprobeCommand command,
        MediaVideoStream video,
        FfprobeStream stream,
        double fileStartSeconds,
        double fileDurationSeconds,
        DurationTagMeaning tagMeaning,
        CancellationToken cancellationToken)
    {
        if (!TryParseDurationTag(stream.Tags?.Duration, out double tagSeconds))
        {
            return null;
        }

        // Only the tail has to be read, from the earliest end the tag allows. A tag before the start can only be a length,
        // which makes the track shorter than its start time, so then read all of it.
        double startSeconds = ParseOrDefault(stream.StartTime, fileStartSeconds);
        double lengthEndSeconds = startSeconds + tagSeconds;
        double earliestEndSeconds = tagSeconds > startSeconds ? Math.Min(tagSeconds, lengthEndSeconds) : startSeconds;
        VideoTail? tail = await ReadVideoTailAsync(command, video, earliestEndSeconds, cancellationToken).ConfigureAwait(false);
        if (tail is null)
        {
            return tagMeaning == DurationTagMeaning.Unknown
                ? ResolveTagOnlyEndWithoutPacketTail(
                    fileStartSeconds,
                    fileDurationSeconds,
                    tagSeconds,
                    startSeconds,
                    lengthEndSeconds)
                : null;
        }

        if (tail.IsEndCertain)
        {
            return tail.ConfirmedEndSeconds - fileStartSeconds;
        }

        // The last frame's hold or time is unknown, but the right reading of the tag cannot end before a known frame.
        foreach (double candidateSeconds in new[] { tagSeconds, lengthEndSeconds })
        {
            if (candidateSeconds > tail.LastFrameSeconds && candidateSeconds >= tail.ConfirmedEndSeconds)
            {
                return candidateSeconds - fileStartSeconds;
            }
        }

        return tail.EstimatedEndSeconds - fileStartSeconds;
    }

    private static double? ResolveTagOnlyEndWithoutPacketTail(
        double fileStartSeconds,
        double fileDurationSeconds,
        double tagSeconds,
        double startSeconds,
        double lengthEndSeconds)
    {
        double streamStartSeconds = startSeconds - fileStartSeconds;
        double endTimestampCandidate = tagSeconds - fileStartSeconds;
        double trackLengthCandidate = lengthEndSeconds - fileStartSeconds;

        bool endTimestampIsPossible = endTimestampCandidate > streamStartSeconds &&
            IsWithinContainerDuration(endTimestampCandidate, fileDurationSeconds);
        bool trackLengthIsPossible = trackLengthCandidate > streamStartSeconds &&
            IsWithinContainerDuration(trackLengthCandidate, fileDurationSeconds);

        if (endTimestampIsPossible && !trackLengthIsPossible)
        {
            return endTimestampCandidate;
        }

        if (trackLengthIsPossible && !endTimestampIsPossible)
        {
            return trackLengthCandidate;
        }

        return null;
    }

    private static bool IsWithinContainerDuration(double endSeconds, double fileDurationSeconds) =>
        fileDurationSeconds <= 0d || endSeconds <= fileDurationSeconds + 0.5d;

    private async Task<VideoTail?> ReadVideoTailAsync(
        FfprobeCommand command,
        MediaVideoStream video,
        double nearSeconds,
        CancellationToken cancellationToken)
    {
        VideoPacket[] allPackets = await ReadPacketsAsync(command, video, nearSeconds - 1d, null, cancellationToken).ConfigureAwait(false) ?? [];
        VideoPacket[] packets = [.. allPackets.Where(static packet => double.IsFinite(packet.Start)).OrderBy(static packet => packet.Start)];
        if (packets.Length == 0)
        {
            return null;
        }

        // Matroska packets carry no duration unless the writer set one.
        double frameSeconds = double.IsFinite(video.FrameRate) && video.FrameRate > 0d ? 1d / video.FrameRate : 0d;
        return new VideoTail(
            packets[^1].Start,
            packets.Max(static packet => packet.Start + (double.IsFinite(packet.Duration) ? packet.Duration : 0d)),
            packets.Max(packet => packet.Start + (double.IsFinite(packet.Duration) ? packet.Duration : frameSeconds)),
            packets.Length == allPackets.Length && double.IsFinite(packets[^1].Duration));
    }

    // Returns null when the packets cannot be read. A time that ffprobe does not know is NaN.
    private async Task<VideoPacket[]?> ReadPacketsAsync(
        FfprobeCommand command,
        MediaVideoStream video,
        double? fromSeconds,
        double? toSeconds,
        CancellationToken cancellationToken)
    {
        static string Format(double seconds) =>
            Math.Max(0d, seconds).ToString("0.###", CultureInfo.InvariantCulture);

        List<string> arguments =
        [
            "-v", "quiet",
            "-print_format", "json",
            "-select_streams", video.Index.ToString(CultureInfo.InvariantCulture)
        ];

        // FFmpeg <= 9.1 allocates ReadInterval via av_malloc_array without zero-initialization,
        // leaving end_is_offset, duration_frames, and end uninitialized whenever the upper bound
        // after '%' is empty (fixed upstream in FFmpeg commit 53ea3dddae). Omit -read_intervals
        // when reading the full stream and supply a finite upper bound when only a start is given.
        if (fromSeconds is not null || toSeconds is not null)
        {
            string start = fromSeconds is double from ? Format(from) : string.Empty;
            double? effectiveTo = toSeconds ?? (fromSeconds is double boundedFrom && double.IsFinite(boundedFrom)
                ? Math.Min(Math.Max(0d, boundedFrom) + OpenEndedReadHorizonSeconds, MaxFfprobeIntervalSeconds)
                : null);
            string end = effectiveTo is double to ? Format(to) : string.Empty;
            arguments.Add("-read_intervals");
            arguments.Add($"{start}%{end}");
        }

        arguments.AddRange([
            "-show_entries", "packet=pts_time,dts_time,duration_time,flags",
            command.SourcePath
        ]);

        ProcessResult result;
        try
        {
            result = await processRunner.RunAsync(
                command.FfprobePath,
                arguments,
                cancellationToken,
                ProbeProcessOptions).ConfigureAwait(false);
        }
        catch (TimeoutException)
        {
            return null;
        }

        if (result.ExitCode != 0 || result.StandardOutputTruncated)
        {
            return null;
        }

        FfprobePacketPayload? payload;
        try
        {
            payload = JsonSerializer.Deserialize<FfprobePacketPayload>(result.StandardOutput, JsonOptions);
        }
        catch (JsonException)
        {
            return null;
        }

        return (payload?.Packets ?? [])
            .Select(static packet => new VideoPacket(
                ParseOrDefault(packet.PresentationTime, double.NaN),
                ParseOrDefault(packet.DecodeTime, double.NaN),
                ParseOrDefault(packet.Duration, double.NaN),
                packet.Flags?.StartsWith('K') == true))
            .ToArray();
    }

    // The tag has nanosecond digits, which TimeSpan cannot parse.
    private static bool TryParseDurationTag(string? value, out double seconds)
    {
        seconds = 0d;
        string[] parts = value?.Split(':') ?? [];
        if (parts.Length != 3 ||
            !int.TryParse(parts[0], NumberStyles.None, CultureInfo.InvariantCulture, out int hours) ||
            !int.TryParse(parts[1], NumberStyles.None, CultureInfo.InvariantCulture, out int minutes) ||
            !double.TryParse(parts[2], NumberStyles.AllowDecimalPoint, CultureInfo.InvariantCulture, out double remainder) ||
            minutes >= 60 ||
            remainder >= 60d)
        {
            return false;
        }

        seconds = (hours * 3600d) + (minutes * 60d) + remainder;
        return seconds > 0d;
    }

    private static T ParseOrDefault<T>(string? value, T fallback)
        where T : struct, IParsable<T> =>
        T.TryParse(value, CultureInfo.InvariantCulture, out T parsed) ? parsed : fallback;

    private static long? ParseNullableLong(string? value) =>
        long.TryParse(value, out long parsed) ? parsed : null;

    private static double ParseFrameRate(string? value)
    {
        if (string.IsNullOrWhiteSpace(value))
        {
            return 0d;
        }

        string[] parts = value.Split('/');
        if (TryParseFrameRateRatio(parts, out double frameRate))
        {
            return frameRate;
        }

        return ParseOrDefault(value, 0d);
    }

    private static bool TryParseFrameRateRatio(string[] parts, out double frameRate)
    {
        frameRate = 0d;
        if (parts.Length != 2)
        {
            return false;
        }

        if (!double.TryParse(parts[0], out double numerator))
        {
            return false;
        }

        if (!double.TryParse(parts[1], out double denominator))
        {
            return false;
        }

        const double frameRateDenominatorMin = 1e-9;
        if (Math.Abs(denominator) <= frameRateDenominatorMin)
        {
            return false;
        }

        double result = numerator / denominator;
        if (!double.IsFinite(result))
        {
            return false;
        }

        frameRate = result;
        return true;
    }

    private enum DurationTagMeaning
    {
        Unknown,
        EndTimestamp,
        TrackLength
    }

    private sealed record FfprobePacketPayload(
        [property: JsonPropertyName("packets")] IReadOnlyList<FfprobePacket>? Packets);

    private sealed record FfprobePacket(
        [property: JsonPropertyName("pts_time")] string? PresentationTime,
        [property: JsonPropertyName("dts_time")] string? DecodeTime,
        [property: JsonPropertyName("duration_time")] string? Duration,
        [property: JsonPropertyName("flags")] string? Flags);

    private sealed record FfprobePayload(
        [property: JsonPropertyName("format")] FfprobeFormat? Format,
        [property: JsonPropertyName("streams")] IReadOnlyList<FfprobeStream> Streams)
    {
        public FfprobePayload()
            : this(null, [])
        {
        }
    }

    private sealed record FfprobeFormat(
        [property: JsonPropertyName("format_name")] string? FormatName,
        [property: JsonPropertyName("format_long_name")] string? FormatLongName,
        [property: JsonPropertyName("start_time")] string? StartTime,
        [property: JsonPropertyName("duration")] string? Duration,
        [property: JsonPropertyName("bit_rate")] string? BitRate,
        [property: JsonPropertyName("tags")] FfprobeFormatTags? Tags);

    private sealed record FfprobeFormatTags(
        [property: JsonPropertyName("encoder")] string? Encoder);

    private sealed record FfprobeStream(
        [property: JsonPropertyName("index")] int Index,
        [property: JsonPropertyName("codec_type")] string? CodecType,
        [property: JsonPropertyName("codec_name")] string? CodecName,
        [property: JsonPropertyName("sample_rate")] string? SampleRate,
        [property: JsonPropertyName("channels")] int? Channels,
        [property: JsonPropertyName("start_time")] string? StartTime,
        [property: JsonPropertyName("duration")] string? Duration,
        [property: JsonPropertyName("avg_frame_rate")] string? AverageFrameRate,
        [property: JsonPropertyName("has_b_frames")] int? ReorderedFrames,
        [property: JsonPropertyName("width")] int? Width,
        [property: JsonPropertyName("height")] int? Height,
        [property: JsonPropertyName("pix_fmt")] string? PixelFormat,
        [property: JsonPropertyName("color_space")] string? ColorSpace,
        [property: JsonPropertyName("color_transfer")] string? ColorTransfer,
        [property: JsonPropertyName("color_primaries")] string? ColorPrimaries,
        [property: JsonPropertyName("tags")] FfprobeTags? Tags)
    {
        public string? Language => Tags?.Language;
    }

    private sealed record FfprobeTags(
        [property: JsonPropertyName("language")] string? Language,
        [property: JsonPropertyName("DURATION")] string? Duration);
}
