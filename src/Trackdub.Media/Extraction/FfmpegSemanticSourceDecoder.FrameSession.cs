using System.Buffers;
using System.Buffers.Binary;
using System.Collections.Immutable;
using System.Globalization;
using System.Runtime.CompilerServices;
using System.Security.Cryptography;
using System.Text.Json;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.VisualTracking;
using Trackdub.Media.Process;

namespace Trackdub.Media.Extraction;

public sealed partial class FfmpegSemanticSourceDecoder
{
    internal const int MaxFrameTimelineEntries = 200_000;
    internal const int MaxSessionFrames = ExactSourceFrameLimits.MaxFramesPerRequest;
    internal const long MaxSessionDecodedBytes = ExactSourceFrameLimits.MaxDecodedBytesPerRequest;
    internal const long MaxSessionExportBytes = 4L * 1024 * 1024 * 1024;
    // Large select OR-chains fail during FFmpeg filter initialization even when
    // loaded from a file. Bound each invocation and seek each bounded range.
    private const int MaxSelectTermsPerInvocation = 64;
    private static readonly TimeSpan DisposeGateTimeout = TimeSpan.FromSeconds(1);

    private static readonly ProcessRunOptions SessionOptions = new(
        Timeout: TimeSpan.FromMinutes(10),
        MaxStandardOutputCharacters: 32 * 1024 * 1024,
        MaxStandardErrorCharacters: 8 * 1024 * 1024);

    public async Task<IExactSourceFrameSession> OpenSessionAsync(
        string sourcePath, VisualSourceKey source, CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(sourcePath);
        ArgumentNullException.ThrowIfNull(source);
        new VisualMap(source, [], [], [], []).Validate();
        if (source.OriginPts != 0 || source.Rotation != 0 || source.SarNumerator != source.SarDenominator ||
            source.StreamIndex < 0 || (long)source.Width * source.Height > 4096L * 4096)
        {
            throw new ArgumentException("Exact frame session requires zero-origin unrotated square-pixel geometry.");
        }
        cancellationToken.ThrowIfCancellationRequested();
        string path = Path.GetFullPath(sourcePath);
        string ffmpeg = tools.ResolveFfmpegPath(allowAutoDownload: false);
        string ffprobe = tools.ResolveFfprobePath(allowAutoDownload: false);
        await using (var original = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read,
            4096, FileOptions.Asynchronous | FileOptions.SequentialScan))
        {
            await VerifySourceAsync(original, source, cancellationToken).ConfigureAwait(false);
        }
        ProcessResult probe = await Run(ffprobe,
            ["-v", "error", "-show_streams", "-of", "json", path], cancellationToken).ConfigureAwait(false);
        using (var doc = JsonDocument.Parse(probe.StandardOutput))
        {
            var video = doc.RootElement.GetProperty("streams").EnumerateArray()
                .Single(v => Number(v, "index") == source.StreamIndex);
            ValidateVideoStream(video, source);
        }
        return new FrameSession(this, path, source, ffmpeg, ffprobe);
    }

    private async Task<ProcessResult> RunSessionAsync(
        string tool, IReadOnlyList<string> args, CancellationToken cancellationToken)
    {
        ProcessResult result = await runner.RunAsync(tool, args, cancellationToken, SessionOptions).ConfigureAwait(false);
        if (result.ExitCode != 0 || result.StandardErrorTruncated || result.StandardOutputTruncated)
        {
            throw new InvalidDataException("Exact frame session failed or emitted truncated proof.");
        }
        return result;
    }

    private static int CountSelectTerms(IReadOnlyList<long> framePts, long[] timeline)
    {
        int terms = 0;
        int previousIndex = -1;
        foreach (long pts in framePts)
        {
            int index = Array.BinarySearch(timeline, pts);
            if (index < 0)
            {
                throw new InvalidDataException("Requested frame PTS is not on the enumerated source timeline.");
            }
            if (terms == 0 || index != previousIndex + 1)
            {
                terms++;
            }
            previousIndex = index;
        }
        return terms;
    }

    private static string SelectFilter(IReadOnlyList<long> framePts, long[] timeline, string marker)
    {
        var terms = new List<string>();
        int start = 0;
        while (start < framePts.Count)
        {
            int startIndex = Array.BinarySearch(timeline, framePts[start]);
            int end = start;
            while (end + 1 < framePts.Count)
            {
                int nextIndex = Array.BinarySearch(timeline, framePts[end + 1]);
                if (nextIndex != startIndex + (end - start + 1))
                {
                    break;
                }
                end++;
            }
            terms.Add(start == end
                ? FormattableString.Invariant($"eq(pts\\,{framePts[start]})")
                : FormattableString.Invariant($"between(pts\\,{framePts[start]}\\,{framePts[end]})"));
            start = end + 1;
        }
        string selection = string.Join("+", terms);
        return FormattableString.Invariant($"select={selection},format=rgba,showinfo@{marker}");
    }

    private static string SeekSeconds(VisualSourceKey source, long firstPts)
    {
        double seconds = (double)(firstPts - source.OriginPts) * source.TimeBaseNumerator /
            source.TimeBaseDenominator;
        if (seconds <= 1d)
        {
            return string.Empty;
        }
        return (seconds - 1d).ToString("0.#########", CultureInfo.InvariantCulture);
    }

    private static void AddDecodeArguments(List<string> args, VisualSourceKey source, string path,
        string filter, string workingDirectory, int frameCount, string? seekSeconds, string output, bool png)
    {
        // FFmpeg 7+ reads an option value from a file when the option name is
        // prefixed with '/'. This avoids the Windows 32,767-character command
        // line limit for large exact-PTS selections. The pinned FFmpeg 8.1.2
        // supports this form; -filter_script is deprecated and removed in 9.x.
        string filterDirectory = Directory.CreateDirectory(Path.Join(workingDirectory, "filters")).FullName;
        string filterPath = Path.Join(filterDirectory, "select.graph");
        File.WriteAllText(filterPath, filter);
        args.AddRange(["-nostdin", "-hide_banner", "-loglevel", "info", "-nostats", "-xerror", "-copyts"]);
        if (seekSeconds is not null)
        {
            args.AddRange(["-ss", seekSeconds]);
        }
        args.AddRange(["-filter_threads", "1", "-threads", "1", "-noautorotate", "-i", path,
            "-map", FormattableString.Invariant($"0:{source.StreamIndex}"), "-an", "-sn", "-dn",
            "-/filter:v", filterPath, "-frames:v", frameCount.ToString(CultureInfo.InvariantCulture),
            "-fps_mode", "passthrough", "-threads", "1"]);
        if (png)
        {
            args.AddRange(["-f", "image2", "-c:v", "png", "-pix_fmt", "rgba", "-start_number", "0", "-y", output]);
        }
        else
        {
            args.AddRange(["-f", "rawvideo", "-pix_fmt", "rgba", "-y", output]);
        }
    }

    internal static long[] ParseFramePts(string output, VisualSourceKey source)
    {
        string[] lines = output.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);
        if (lines.Length == 0 || lines.Length > MaxFrameTimelineEntries)
        {
            throw new InvalidDataException("Frame timeline is empty or exceeds the documented bound.");
        }
        var result = new long[lines.Length];
        long? previous = null;
        for (int index = 0; index < lines.Length; index++)
        {
            string value = lines[index];
            // ffprobe compact output appends frame side data after '|' even when only
            // frame=pts was requested (for example HDR/SEI metadata). PTS is the first field.
            int sideData = value.IndexOf('|');
            if (sideData >= 0)
            {
                value = value[..sideData];
            }
            int equals = value.IndexOf('=');
            if (equals >= 0)
            {
                if (!value.AsSpan(0, equals).Trim().SequenceEqual("pts"))
                {
                    throw new InvalidDataException("Unexpected ffprobe frame timeline field.");
                }
                value = value[(equals + 1)..].Trim();
            }
            if (!long.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out long pts) ||
                pts < source.OriginPts || (Int128)pts - source.OriginPts >= source.DurationPts ||
                (previous.HasValue && pts <= previous.Value))
            {
                throw new InvalidDataException("Source frame PTS must be strictly ordered and inside the source.");
            }
            result[index] = pts;
            previous = pts;
        }
        return result;
    }

    internal static void ValidateFramePtsLog(string log, string marker, VisualSourceKey source,
        IReadOnlyList<long> expectedPts)
    {
        string[] lines = log.Split('\n')
            .Where(l => l.StartsWith($"[showinfo@{marker} @ ", StringComparison.Ordinal)).ToArray();
        var configs = lines.Select(l => System.Text.RegularExpressions.Regex.Match(
            l, @"config in time_base:\s*(\d+/\d+)")).Where(m => m.Success).ToArray();
        if (configs.Length != 1 || !SameRational(configs[0].Groups[1].Value,
            source.TimeBaseNumerator, source.TimeBaseDenominator))
        {
            throw new InvalidDataException("Exact frame timebase proof missing.");
        }
        var frames = lines.Select(l => System.Text.RegularExpressions.Regex.Match(l,
            @"\bn:\s*(\d+)\s+pts:\s*(-?\d+).*?\bfmt:rgba\b.*?\bsar:[01]/1\b.*?\bs:(\d+)x(\d+)"))
            .Where(m => m.Success).ToArray();
        if (frames.Length != expectedPts.Count)
        {
            throw new InvalidDataException("Exact requested frame count differs from the decoded timeline.");
        }
        for (int index = 0; index < frames.Length; index++)
        {
            if (N(frames[index], 1) != index || N(frames[index], 2) != expectedPts[index] ||
                N(frames[index], 3) != source.Width || N(frames[index], 4) != source.Height)
            {
                throw new InvalidDataException("Exact requested frame absent, duplicated or geometry changed.");
            }
        }
    }

    private static void ValidateRequestedFramePts(IReadOnlyList<long> framePts, long[] timeline)
    {
        ArgumentNullException.ThrowIfNull(framePts);
        if (framePts.Count == 0 || framePts.Count > MaxSessionFrames)
        {
            throw new ArgumentException("Exact frame request is empty or exceeds the documented bound.", nameof(framePts));
        }
        long? previous = null;
        foreach (long pts in framePts)
        {
            if ((previous.HasValue && pts <= previous.Value) || Array.BinarySearch(timeline, pts) < 0)
            {
                throw new InvalidDataException("Requested frame PTS is not on the enumerated source timeline.");
            }
            previous = pts;
        }
    }

    internal static void ValidateDecodedWorkingSet(VisualSourceKey source, int frameCount)
    {
        long frameBytes = checked((long)source.Width * source.Height * 4);
        long total = checked(frameBytes * frameCount);
        if (total > MaxSessionDecodedBytes)
        {
            throw new InvalidDataException("Exact frame working set exceeds the documented byte bound.");
        }
    }

    private static (int Width, int Height, long Length, string Sha256) ReadAndHashPng(string path)
    {
        Span<byte> header = stackalloc byte[24];
        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read,
            81920, FileOptions.Asynchronous | FileOptions.SequentialScan);
        stream.ReadExactly(header);
        ReadOnlySpan<byte> signature = [137, 80, 78, 71, 13, 10, 26, 10];
        if (!header[..8].SequenceEqual(signature) || BinaryPrimitives.ReadInt32BigEndian(header[8..12]) != 13 ||
            !header[12..16].SequenceEqual("IHDR"u8))
        {
            throw new InvalidDataException("Exported frame is not a PNG image.");
        }

        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        hash.AppendData(header);
        long length = header.Length;
        byte[] buffer = ArrayPool<byte>.Shared.Rent(81920);
        try
        {
            int read;
            while ((read = stream.Read(buffer, 0, buffer.Length)) > 0)
            {
                hash.AppendData(buffer, 0, read);
                length = checked(length + read);
            }
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buffer);
        }
        return (BinaryPrimitives.ReadInt32BigEndian(header[16..20]),
            BinaryPrimitives.ReadInt32BigEndian(header[20..24]), length,
            Convert.ToHexString(hash.GetHashAndReset()).ToLowerInvariant());
    }

    private sealed class FrameSession(
        FfmpegSemanticSourceDecoder owner, string sourcePath, VisualSourceKey source,
        string ffmpeg, string ffprobe) : IExactSourceFrameSession
    {
        private readonly SemaphoreSlim gate = new(1, 1);
        private long[]? timeline;
        private bool completed;
        private bool disposed;
        private int disposeState;

        public async Task<IReadOnlyList<long>> EnumerateFramePtsAsync(CancellationToken cancellationToken)
        {
            await gate.WaitAsync(cancellationToken).ConfigureAwait(false);
            try
            {
                EnsureOpen();
                if (timeline is { } cached)
                {
                    return cached;
                }
                ProcessResult result = await owner.RunSessionAsync(ffprobe,
                    ["-v", "error", "-select_streams", source.StreamIndex.ToString(CultureInfo.InvariantCulture),
                        "-show_frames", "-show_entries", "frame=pts", "-of", "compact=p=0:nk=1", sourcePath],
                    cancellationToken).ConfigureAwait(false);
                timeline = ParseFramePts(result.StandardOutput, source);
                return timeline;
            }
            finally
            {
                gate.Release();
            }
        }

        public async IAsyncEnumerable<SourceRgbaFrame> DecodeFramesAsync(
            IReadOnlyList<long> framePts, [EnumeratorCancellation] CancellationToken cancellationToken)
        {
            long[] sourceTimeline = (long[])await EnumerateFramePtsAsync(cancellationToken).ConfigureAwait(false);
            ValidateRequestedFramePts(framePts, sourceTimeline);
            ValidateDecodedWorkingSet(source, framePts.Count);
            await gate.WaitAsync(cancellationToken).ConfigureAwait(false);
            string? temp = null;
            try
            {
                temp = Directory.CreateTempSubdirectory("trackdub-frame-session-").FullName;
                EnsureOpen();
                long frameBytes = checked((long)source.Width * source.Height * 4);
                int selectTerms = CountSelectTerms(framePts, sourceTimeline);
                int chunkSize = selectTerms <= MaxSelectTermsPerInvocation
                    ? framePts.Count
                    : MaxSelectTermsPerInvocation;
                int chunkIndex = 0;
                for (int offset = 0; offset < framePts.Count; offset += chunkSize)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    int count = Math.Min(chunkSize, framePts.Count - offset);
                    long[] chunk = new long[count];
                    for (int index = 0; index < count; index++)
                    {
                        chunk[index] = framePts[offset + index];
                    }

                    string output = Path.Join(temp, FormattableString.Invariant($"selected-{chunkIndex:D4}.rgba"));
                    string marker = "sessionframe" + Guid.NewGuid().ToString("N");
                    string seek = SeekSeconds(source, chunk[0]);
                    var args = new List<string>();
                    AddDecodeArguments(args, source, sourcePath, SelectFilter(chunk, sourceTimeline, marker), temp,
                        count, seek.Length == 0 ? null : seek, output, png: false);
                    ProcessResult decodeResult = await owner.RunSessionAsync(ffmpeg, args, cancellationToken)
                        .ConfigureAwait(false);
                    ValidateFramePtsLog(decodeResult.StandardError, marker, source, chunk);
                    if (new FileInfo(output).Length != checked(frameBytes * count))
                    {
                        throw new InvalidDataException("Decoded frame bytes do not match the requested timeline.");
                    }
                    await using var stream = new FileStream(output, FileMode.Open, FileAccess.Read, FileShare.Read,
                        81920, FileOptions.Asynchronous | FileOptions.SequentialScan);
                    byte[] buffer = new byte[checked((int)frameBytes)];
                    foreach (long pts in chunk)
                    {
                        await stream.ReadExactlyAsync(buffer, cancellationToken).ConfigureAwait(false);
                        byte[] pixels = new byte[buffer.Length];
                        Buffer.BlockCopy(buffer, 0, pixels, 0, buffer.Length);
                        yield return new SourceRgbaFrame(pts, source.Width, source.Height, pixels);
                    }
                    if (stream.ReadByte() != -1)
                    {
                        throw new InvalidDataException("Decoded frame output contains extra frames.");
                    }
                    chunkIndex++;
                }
            }
            finally
            {
                try
                {
                    DeleteTemporaryDirectory(temp);
                }
                finally
                {
                    // Release independently of cleanup, including if cleanup fails.
                    gate.Release();
                }
            }
        }

        public async Task<IReadOnlyList<ExactSourceFrameFile>> ExportFramesAsync(
            IReadOnlyList<long> framePts, string destinationDirectory, CancellationToken cancellationToken)
        {
            ArgumentException.ThrowIfNullOrWhiteSpace(destinationDirectory);
            long[] sourceTimeline = (long[])await EnumerateFramePtsAsync(cancellationToken).ConfigureAwait(false);
            ValidateRequestedFramePts(framePts, sourceTimeline);
            ValidateDecodedWorkingSet(source, framePts.Count);
            await gate.WaitAsync(cancellationToken).ConfigureAwait(false);
            string? temp = null;
            var moved = new List<string>();
            var staged = new List<string>(framePts.Count);
            try
            {
                temp = Directory.CreateTempSubdirectory("trackdub-frame-export-").FullName;
                EnsureOpen();
                string destination = Directory.CreateDirectory(destinationDirectory).FullName;
                int selectTerms = CountSelectTerms(framePts, sourceTimeline);
                int chunkSize = selectTerms <= MaxSelectTermsPerInvocation
                    ? framePts.Count
                    : MaxSelectTermsPerInvocation;
                int chunkIndex = 0;
                for (int offset = 0; offset < framePts.Count; offset += chunkSize)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    int count = Math.Min(chunkSize, framePts.Count - offset);
                    long[] chunk = new long[count];
                    for (int index = 0; index < count; index++)
                    {
                        chunk[index] = framePts[offset + index];
                    }

                    string chunkDirectory = Directory.CreateDirectory(
                        Path.Join(temp, FormattableString.Invariant($"chunk-{chunkIndex:D4}"))).FullName;
                    string pattern = Path.Join(chunkDirectory, "%08d.png");
                    string marker = "sessionexport" + Guid.NewGuid().ToString("N");
                    string seek = SeekSeconds(source, chunk[0]);
                    var args = new List<string>();
                    AddDecodeArguments(args, source, sourcePath, SelectFilter(chunk, sourceTimeline, marker), chunkDirectory,
                        count, seek.Length == 0 ? null : seek, pattern, png: true);
                    ProcessResult result = await owner.RunSessionAsync(ffmpeg, args, cancellationToken)
                        .ConfigureAwait(false);
                    ValidateFramePtsLog(result.StandardError, marker, source, chunk);
                    if (Directory.GetFiles(chunkDirectory).Length != count)
                    {
                        throw new InvalidDataException("Exact PNG export contains unexpected files.");
                    }
                    for (int index = 0; index < count; index++)
                    {
                        staged.Add(Path.Join(chunkDirectory,
                            index.ToString("D8", CultureInfo.InvariantCulture) + ".png"));
                    }
                    chunkIndex++;
                }

                string nonce = Guid.NewGuid().ToString("N");
                var files = ImmutableArray.CreateBuilder<ExactSourceFrameFile>(framePts.Count);
                long exportedBytes = 0;
                for (int index = 0; index < framePts.Count; index++)
                {
                    string exported = staged[index];
                    if (!File.Exists(exported))
                    {
                        throw new InvalidDataException("Exact PNG export is incomplete.");
                    }
                    long declaredLength = new FileInfo(exported).Length;
                    if (checked(exportedBytes + declaredLength) > MaxSessionExportBytes)
                    {
                        throw new InvalidDataException("Exact PNG export exceeds the documented byte bound.");
                    }
                    var (width, height, length, hash) = ReadAndHashPng(exported);
                    if (width != source.Width || height != source.Height)
                    {
                        throw new InvalidDataException("Exact PNG geometry differs from the reviewed source.");
                    }
                    if (length != declaredLength)
                    {
                        throw new InvalidDataException("Exact PNG export changed while it was hashed.");
                    }
                    exportedBytes = checked(exportedBytes + length);
                    string fileName = FormattableString.Invariant($"frame-{nonce}-{index:D7}.png");
                    string finalPath = Path.Join(destination, fileName);
                    files.Add(new(framePts[index], finalPath, hash, width, height));
                }

                var manifest = new
                {
                    sourceSha256 = source.Sha256,
                    source.StreamIndex,
                    source.TimeBaseNumerator,
                    source.TimeBaseDenominator,
                    frames = files.Select(f => new
                    {
                        sourcePts = f.SourcePts,
                        file = Path.GetFileName(f.Path),
                        sha256 = f.Sha256,
                        width = f.Width,
                        height = f.Height,
                    }).ToArray(),
                };
                string manifestTemp = Path.Join(temp, "manifest.json");
                await File.WriteAllTextAsync(manifestTemp, JsonSerializer.Serialize(manifest,
                    new JsonSerializerOptions { WriteIndented = true }), cancellationToken).ConfigureAwait(false);
                for (int index = 0; index < files.Count; index++)
                {
                    File.Move(staged[index], files[index].Path);
                    moved.Add(files[index].Path);
                }
                File.Move(manifestTemp, Path.Join(destination, FormattableString.Invariant($"manifest-{nonce}.json")));
                return files.ToImmutable();
            }
            catch
            {
                foreach (string path in moved)
                {
                    DeleteFileBestEffort(path);
                }
                throw;
            }
            finally
            {
                try
                {
                    DeleteTemporaryDirectory(temp);
                }
                finally
                {
                    // Release independently of cleanup, including if cleanup fails.
                    gate.Release();
                }
            }
        }

        public async Task CompleteAsync(CancellationToken cancellationToken)
        {
            await gate.WaitAsync(cancellationToken).ConfigureAwait(false);
            try
            {
                EnsureOpen();
                await using var current = new FileStream(sourcePath, FileMode.Open, FileAccess.Read,
                    FileShare.Read, 4096, FileOptions.Asynchronous | FileOptions.SequentialScan);
                await VerifySourceAsync(current, source, cancellationToken).ConfigureAwait(false);
                completed = true;
            }
            finally
            {
                gate.Release();
            }
        }

        public async ValueTask DisposeAsync()
        {
            if (Interlocked.Exchange(ref disposeState, 1) != 0)
            {
                return;
            }
            if (!await gate.WaitAsync(DisposeGateTimeout).ConfigureAwait(false))
            {
                // A decode/export caller may still be inside its bounded FFmpeg operation.
                // Leave the gate alive for that caller and make future session use fail closed.
                Volatile.Write(ref disposed, true);
                return;
            }
            try
            {
                Volatile.Write(ref disposed, true);
            }
            finally
            {
                gate.Release();
                gate.Dispose();
            }
        }

        private static void DeleteTemporaryDirectory(string? directory)
        {
            if (directory is null)
            {
                return;
            }
            try
            {
                Directory.Delete(directory, recursive: true);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                System.Diagnostics.Trace.TraceWarning(
                    $"Failed to delete exact-frame temporary directory '{directory}': {ex.Message}");
            }
        }

        private static void DeleteFileBestEffort(string path)
        {
            try
            {
                File.Delete(path);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                System.Diagnostics.Trace.TraceWarning(
                    $"Failed to roll back exported frame '{path}': {ex.Message}");
            }
        }

        private void EnsureOpen()
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref disposed), this);
            if (completed)
            {
                throw new InvalidOperationException("Exact frame session is already complete.");
            }
        }
    }
}
