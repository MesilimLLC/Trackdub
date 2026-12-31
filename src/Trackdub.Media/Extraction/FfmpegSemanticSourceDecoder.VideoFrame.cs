using System.Security.Cryptography;
using System.Text.Json;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.VisualTracking;
using Trackdub.Media.Process;

namespace Trackdub.Media.Extraction;

public sealed partial class FfmpegSemanticSourceDecoder
{
    public async Task<SourceRgbaFrame> DecodeFrameAsync(string sourcePath, VisualSourceKey source, long framePts, CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(sourcePath);
        ArgumentNullException.ThrowIfNull(source);
        new VisualMap(source, [], [], [], []).Validate();
        if (source.OriginPts != 0 || source.Rotation != 0 || source.SarNumerator != source.SarDenominator ||
            source.StreamIndex < 0 || (long)source.Width * source.Height > 4096L * 4096 || framePts < 0 ||
            framePts >= ExactDoubleLimit || framePts >= source.DurationPts)
            throw new ArgumentException("Exact frame decode requires zero-origin unrotated square-pixel geometry and a valid original PTS.");
        cancellationToken.ThrowIfCancellationRequested();
        string path = Path.GetFullPath(sourcePath);
        string ffmpeg = tools.ResolveFfmpegPath(allowAutoDownload: false), ffprobe = tools.ResolveFfprobePath(allowAutoDownload: false);
        await using var original = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 4096, FileOptions.Asynchronous);
        await VerifySourceAsync(original, source, cancellationToken).ConfigureAwait(false);
        ProcessResult probe = await Run(ffprobe, ["-v", "error", "-show_streams", "-of", "json", path], cancellationToken).ConfigureAwait(false);
        using (var doc = JsonDocument.Parse(probe.StandardOutput))
        {
            var video = doc.RootElement.GetProperty("streams").EnumerateArray().Single(v => Number(v, "index") == source.StreamIndex);
            ValidateVideoStream(video, source);
        }
        string temp = Path.Join(Path.GetTempPath(), "trackdub-exact-frame-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(temp);
        try
        {
            string rgba = Path.Join(temp, "selected.rgba");
            string marker = "exactframe" + Guid.NewGuid().ToString("N");
            string vf = FormattableString.Invariant($"select=gte(pts\\,{framePts}),format=rgba,showinfo@{marker}");
            ProcessResult video = await Run(ffmpeg, ["-nostdin", "-hide_banner", "-loglevel", "info", "-nostats", "-xerror",
                "-copyts", "-filter_threads", "1", "-threads", "1", "-noautorotate", "-i", path, "-map", $"0:{source.StreamIndex}", "-an", "-sn", "-dn",
                "-vf", vf, "-frames:v", "2", "-fps_mode", "passthrough", "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgba", "-y", rgba], cancellationToken).ConfigureAwait(false);
            int frameBytes = checked(source.Width * source.Height * 4);
            long size = new FileInfo(rgba).Length;
            if (size != frameBytes && size != 2L * frameBytes)
                throw new InvalidDataException("Exact source frame is missing or has unexpected size.");
            ValidateFrameLog(video.StandardError, marker, source, framePts, (int)(size / frameBytes));
            byte[] pixels = new byte[frameBytes];
            await using (var file = File.OpenRead(rgba))
                await file.ReadExactlyAsync(pixels, cancellationToken).ConfigureAwait(false);
            original.Position = 0;
            await VerifySourceAsync(original, source, cancellationToken).ConfigureAwait(false);
            await using var current = File.OpenRead(path);
            await VerifySourceAsync(current, source, cancellationToken).ConfigureAwait(false);
            return new(framePts, source.Width, source.Height, pixels);
        }
        finally { Directory.Delete(temp, recursive: true); }
    }

    private static async Task VerifySourceAsync(Stream original, VisualSourceKey source, CancellationToken token)
    {
        if (!string.Equals(Convert.ToHexString(await SHA256.HashDataAsync(original, token).ConfigureAwait(false)), source.Sha256, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Original source fingerprint changed during exact frame decode.");
    }
}
