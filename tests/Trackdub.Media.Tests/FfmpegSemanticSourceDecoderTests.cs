using Trackdub.Domain.VisualTracking;
using Trackdub.Media.Extraction;
using Trackdub.Media.Waveforms;
using System.Security.Cryptography;

namespace Trackdub.Media.Tests;

public sealed class FfmpegSemanticSourceDecoderTests
{
    private static readonly VisualSourceKey Source = new(Guid.NewGuid(), Guid.NewGuid(), new string('a', 64),
        0, 1, 16000, 0, 16000, 64, 64, 0, 1, 1, "display-v1");
    private const string Marker = "freshmarker";
    private static string FrameLog(long pts, long next) =>
        $"[showinfo@{Marker} @ 0001] config in time_base: 1/16000, frame_rate: 25/1\n" +
        $"[showinfo@{Marker} @ 0001] n:   0 pts: {pts} pts_time:0.25 fmt:rgba sar:1/1 s:64x64\n" +
        $"[showinfo@{Marker} @ 0001] n:   1 pts: {next} pts_time:0.27 fmt:rgba sar:1/1 s:64x64\n";
    private const string Probe = """
        {"streams":[{"index":0,"codec_type":"video","start_pts":0,"duration_ts":16000,
        "width":64,"height":64,"time_base":"1/16000","sample_aspect_ratio":"1:1"},
        {"index":1,"codec_type":"audio","sample_rate":"48000","start_pts":0,"time_base":"1/48000"}]}
        """;

    [Fact]
    public void Original_exact_pts_and_native_derivative_range_are_accepted()
    {
        Assert.Equal(4000L, FfmpegSemanticSourceDecoder.ValidateRequest(Source, 5000, new(4000, 8000)));
        Assert.Equal((1, 48000), FfmpegSemanticSourceDecoder.ValidateProbe(Probe, Source));
        FfmpegSemanticSourceDecoder.ValidateFrameLog(FrameLog(5000, 5333), Marker, Source, 5000, 2);
    }

    [Fact]
    public void Missing_approximate_duplicate_and_stale_frame_pts_are_rejected()
    {
        Assert.Throws<InvalidDataException>(() => FfmpegSemanticSourceDecoder.ValidateFrameLog(FrameLog(5001, 5333), Marker, Source, 5000, 2));
        Assert.Throws<InvalidDataException>(() => FfmpegSemanticSourceDecoder.ValidateFrameLog(FrameLog(5000, 5000), Marker, Source, 5000, 2));
        Assert.Throws<InvalidDataException>(() => FfmpegSemanticSourceDecoder.ValidateFrameLog(FrameLog(5000, 5333), "othermarker", Source, 5000, 2));
        Assert.Throws<InvalidDataException>(() => FfmpegSemanticSourceDecoder.ValidateFrameLog(FrameLog(5000, 5333).Replace("sar:1/1", "sar:2/1"), Marker, Source, 5000, 2));
    }

    [Fact]
    public void Unsupported_origin_rotation_sar_or_unaligned_clip_boundaries_fail_closed()
    {
        Assert.Throws<NotSupportedException>(() => FfmpegSemanticSourceDecoder.ValidateRequest(Source with { OriginPts = 1 }, 5000, new(4000, 8000)));
        Assert.Throws<NotSupportedException>(() => FfmpegSemanticSourceDecoder.ValidateRequest(Source with { Rotation = 90 }, 5000, new(4000, 8000)));
        Assert.Throws<NotSupportedException>(() => FfmpegSemanticSourceDecoder.ValidateRequest(Source with { SarNumerator = 2 }, 5000, new(4000, 8000)));
        Assert.Throws<NotSupportedException>(() => FfmpegSemanticSourceDecoder.ValidateRequest(Source with { StreamIndex = -1 }, 5000, new(4000, 8000)));
        Assert.Throws<NotSupportedException>(() => FfmpegSemanticSourceDecoder.ValidateRequest(Source, 1000, new(4000, 8000)));
        Assert.Throws<NotSupportedException>(() => FfmpegSemanticSourceDecoder.ValidateRequest(Source with { TimeBaseDenominator = 1001 }, 3, new(2, 8)));
        Assert.Throws<NotSupportedException>(() => FfmpegSemanticSourceDecoder.ValidateProbe(Probe.Replace("\"start_pts\":0,\"time_base\":\"1/48000\"", "\"start_pts\":1,\"time_base\":\"1/48000\""), Source));
        Assert.Throws<NotSupportedException>(() => FfmpegSemanticSourceDecoder.ValidateProbe(Probe.Replace("\"sample_aspect_ratio\":\"1:1\"", "\"sample_aspect_ratio\":\"1:1\",\"side_data_list\":[{\"rotation\":90}]"), Source));
    }

    [Fact]
    public void Audio_proof_requires_exact_contiguous_sample_count_rate_and_origin()
    {
        string valid = $"[ashowinfo@{Marker} @ 0002] n:0 pts:12000 pts_time:0.25 rate:48000 nb_samples:3000\n" +
            $"[ashowinfo@{Marker} @ 0002] n:1 pts:15000 pts_time:0.3125 rate:48000 nb_samples:9000\n";
        FfmpegSemanticSourceDecoder.ValidateAudioLog(valid, Marker, 12000, 24000, 48000);
        Assert.Throws<InvalidDataException>(() => FfmpegSemanticSourceDecoder.ValidateAudioLog(valid, Marker, 12000, 24001, 48000));
        Assert.Throws<InvalidDataException>(() => FfmpegSemanticSourceDecoder.ValidateAudioLog(valid, Marker, 12000, 24000, 16000));
        Assert.Throws<InvalidDataException>(() => FfmpegSemanticSourceDecoder.ValidateAudioLog(valid.Replace("pts:15000", "pts:15001"), Marker, 12000, 24000, 48000));
        Assert.Throws<InvalidDataException>(() => FfmpegSemanticSourceDecoder.ValidateAudioLog(valid, "othermarker", 12000, 24000, 48000));
    }
    [Fact]
    public void Regional_filter_trims_native_clock_before_averaging_and_resampling()
    {
        Assert.Equal("atrim=start_pts=96000:end_pts=144000,ashowinfo@native,asetpts=PTS-STARTPTS,aformat=sample_fmts=flt," +
            "pan=mono|c0<1*c0+1*c1,aresample=48000:async=0,asettb=1/48000,ashowinfo@output",
            FfmpegSemanticSourceDecoder.CreateRegionAudioFilter(2, 96000, 144000, "native", "output"));
        Assert.Throws<NotSupportedException>(() =>
            FfmpegSemanticSourceDecoder.CreateRegionAudioFilter(0, 96000, 144000, "native", "output"));
    }

    [Fact]
    public async Task Output_candidate_requires_native_rate_and_exact_mono_sample_count()
    {
        var directory = Directory.CreateTempSubdirectory("regional-candidate-test-");
        try
        {
            string path = Path.Join(directory.FullName, "candidate.wav");
            var decoder = new FfmpegSemanticSourceDecoder();
            var token = TestContext.Current.CancellationToken;
            await WavePcm16.WriteMonoAsync(path, new float[1600], 16000, token);
            await using (var sample = File.OpenRead(path))
            {
                string sha = Convert.ToHexString(await SHA256.HashDataAsync(sample, token));
                Assert.Equal(sha, await decoder.VerifyCandidateWaveAsync(path, 16000, 1600, token));
            }
            await Assert.ThrowsAsync<InvalidDataException>(() => decoder.VerifyCandidateWaveAsync(path, 16000, 1599, token));
            await Assert.ThrowsAsync<InvalidDataException>(() => decoder.VerifyCandidateWaveAsync(path, 48000, 1600, token));
            await Assert.ThrowsAsync<ArgumentException>(() => decoder.VerifyCandidateWaveAsync(path, 44100, 1600, token));
            await WavePcm16.WriteSamplesAsync(path, new float[3200], 16000, 2, token);
            await Assert.ThrowsAsync<InvalidDataException>(() => decoder.VerifyCandidateWaveAsync(path, 16000, 1600, token));
        }
        finally { directory.Delete(recursive: true); }
    }

    [Fact]
    public async Task OptIn_original_dev_source_produces_exact_48k_region()
    {
        string? path = Environment.GetEnvironmentVariable("TRACKDUB_SEMANTIC_DECODE_DEV_FIXTURE");
        string? sourceSha256 = Environment.GetEnvironmentVariable("TRACKDUB_SEMANTIC_DECODE_DEV_SOURCE_SHA256");
        Assert.SkipWhen(string.IsNullOrWhiteSpace(path) || string.IsNullOrWhiteSpace(sourceSha256),
            "Explicit independently verified dev fixture and source hash required.");
        var source = new VisualSourceKey(Guid.NewGuid(), Guid.NewGuid(), sourceSha256!,
            0, 1, 12288, 0, 122880, 1280, 720, 0, 1, 1, "display-v1");
        var directory = Directory.CreateTempSubdirectory("regional-source-test-");
        try
        {
            string destination = Path.Join(directory.FullName, "input.wav");
            var decoder = new FfmpegSemanticSourceDecoder();
            var token = TestContext.Current.CancellationToken;
            var receipt = await decoder.DecodeRegionAsync(path!, source, new(24576, 36864), destination, token);
            Assert.Equal(96000L, receipt.StartSample48Khz);
            Assert.Equal(144000L, receipt.EndSample48Khz);
            Assert.Equal(48000L, receipt.SampleCount48Khz);
            Assert.Equal(receipt.Sha256, await decoder.VerifyRegionWaveAsync(destination, 48000, token));
            await Assert.ThrowsAsync<InvalidDataException>(() => decoder.VerifyRegionWaveAsync(destination, 47999, token));
        }
        finally { directory.Delete(recursive: true); }
    }

    [Fact]
    public async Task OptIn_original_dev_source_decodes_exactly()
    {
        string? path = Environment.GetEnvironmentVariable("TRACKDUB_SEMANTIC_DECODE_DEV_FIXTURE");
        string? sourceSha256 = Environment.GetEnvironmentVariable("TRACKDUB_SEMANTIC_DECODE_DEV_SOURCE_SHA256");
        string? frameSha256 = Environment.GetEnvironmentVariable("TRACKDUB_SEMANTIC_DECODE_DEV_FRAME_SHA256");
        Assert.SkipWhen(string.IsNullOrWhiteSpace(path) || string.IsNullOrWhiteSpace(sourceSha256) ||
            string.IsNullOrWhiteSpace(frameSha256), "Explicit independently verified dev fixture and hashes required.");
        var source = new VisualSourceKey(Guid.NewGuid(), Guid.NewGuid(),
            sourceSha256!,
            0, 1, 12288, 0, 122880, 1280, 720, 0, 1, 1, "display-v1");
        var input = await new FfmpegSemanticSourceDecoder().DecodeAsync(path!, source, 24576,
            new(0, 98304), TestContext.Current.CancellationToken);
        Assert.Equal(24576L, input.Frame.Pts);
        Assert.Equal(128000, input.Mono16Khz.Length);
        Assert.Equal(frameSha256!.ToLowerInvariant(),
            input.FrameSha256.ToLowerInvariant());
        Assert.All(input.Mono16Khz, sample => Assert.InRange(sample, -1f, 1f));
        var frame = await new FfmpegSemanticSourceDecoder().DecodeFrameAsync(path!, source, 24576,
            TestContext.Current.CancellationToken);
        Assert.Equal(24576L, frame.Pts);
        Assert.Equal(source.Width * source.Height * 4, frame.Pixels.Length);
        Assert.Equal(frameSha256!.ToLowerInvariant(), Convert.ToHexString(SHA256.HashData(frame.Pixels)).ToLowerInvariant());
        await Assert.ThrowsAsync<InvalidDataException>(() => new FfmpegSemanticSourceDecoder().DecodeFrameAsync(
            path!, source, 24577, TestContext.Current.CancellationToken));
    }
}
