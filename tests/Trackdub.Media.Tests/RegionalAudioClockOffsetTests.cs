using System.Buffers.Binary;
using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using Trackdub.Domain.VisualTracking;
using Trackdub.Media.Extraction;
using Trackdub.Media.Process;
using Trackdub.Media.Waveforms;

namespace Trackdub.Media.Tests;

public sealed class RegionalAudioClockOffsetTests
{
    private const int SampleRate = 48000;

    [Fact]
    public async Task DelayedAudioStartOffsetsDecodeExactImpulsePositionsInExported48KhzWav()
    {
        var tools = new FfmpegToolResolver();
        string ffmpeg = tools.ResolveFfmpegPath(allowAutoDownload: false);
        string ffprobe = tools.ResolveFfprobePath(allowAutoDownload: false);
        var runner = new ProcessRunner();
        string temp = Directory.CreateTempSubdirectory("trackdub-audio-offset-delayed-").FullName;
        try
        {
            string mkvPath = await CreateOffsetFixtureAsync(runner, ffmpeg, temp, "0.100", [4800, 9600]);
            var (source, probedAudio) = await BuildSourceAndProbeAsync(runner, ffprobe, mkvPath);

            Assert.Equal(100, probedAudio.StartPts);
            Assert.Equal(1, probedAudio.TimeBaseNumerator);
            Assert.Equal(1000, probedAudio.TimeBaseDenominator);
            Assert.Equal(SampleRate, probedAudio.SampleRate);

            var decoder = new FfmpegSemanticSourceDecoder(runner, tools);
            var format = await decoder.ProbeAsync(mkvPath, source, CancellationToken.None);
            Assert.Equal(probedAudio, format);

            var trimPlan = RegionalAudioTrim.Plan(source, new(200, 400), format, RegionalAudioTrimMode.Exact);
            Assert.False(trimPlan.IsBlocked);
            Assert.Equal(new RationalValue(1, 10), trimPlan.AudioStartOffsetFromVideoOrigin);
            Assert.Equal(4800, trimPlan.NativeStartSample);
            Assert.Equal(14400, trimPlan.NativeEndSample);
            Assert.Equal(9600, trimPlan.AudioStreamStartPts);
            Assert.Equal(19200, trimPlan.AudioStreamEndPts);
            Assert.Equal(9600, trimPlan.SampleCount48Khz);

            string outWav = Path.Join(temp, "delayed-out.wav");
            var receipt = await decoder.DecodeRegionAsync(mkvPath, source, format, trimPlan, outWav, CancellationToken.None);
            Assert.Equal(9600, receipt.SampleCount48Khz);
            Assert.Equal(4800, receipt.NativeStartSample);
            Assert.Equal(14400, receipt.NativeEndSample);

            short[] pcm = await ReadPcm16MonoSamplesAsync(outWav);
            Assert.Equal(9600, pcm.Length);
            AssertExactImpulses(pcm, [0, 4800]);
        }
        finally
        {
            Directory.Delete(temp, recursive: true);
        }
    }

    [Fact]
    public async Task NegativeAudioStartOffsetsDecodeExactImpulsePositionsInExported48KhzWav()
    {
        var tools = new FfmpegToolResolver();
        string ffmpeg = tools.ResolveFfmpegPath(allowAutoDownload: false);
        string ffprobe = tools.ResolveFfprobePath(allowAutoDownload: false);
        var runner = new ProcessRunner();
        string temp = Directory.CreateTempSubdirectory("trackdub-audio-offset-negative-").FullName;
        try
        {
            string mkvPath = await CreateOffsetFixtureAsync(runner, ffmpeg, temp, "-0.040", [4800, 9600]);
            var (source, probedAudio) = await BuildSourceAndProbeAsync(runner, ffprobe, mkvPath);

            Assert.Equal(-40, probedAudio.StartPts);
            Assert.Equal(1, probedAudio.TimeBaseNumerator);
            Assert.Equal(1000, probedAudio.TimeBaseDenominator);
            Assert.Equal(SampleRate, probedAudio.SampleRate);

            var decoder = new FfmpegSemanticSourceDecoder(runner, tools);
            var format = await decoder.ProbeAsync(mkvPath, source, CancellationToken.None);
            Assert.Equal(probedAudio, format);

            var trimPlan = RegionalAudioTrim.Plan(source, new(60, 260), format, RegionalAudioTrimMode.Exact);
            Assert.False(trimPlan.IsBlocked);
            Assert.Equal(new RationalValue(-1, 25), trimPlan.AudioStartOffsetFromVideoOrigin);
            Assert.Equal(4800, trimPlan.NativeStartSample);
            Assert.Equal(14400, trimPlan.NativeEndSample);
            Assert.Equal(2880, trimPlan.AudioStreamStartPts);
            Assert.Equal(12480, trimPlan.AudioStreamEndPts);
            Assert.Equal(9600, trimPlan.SampleCount48Khz);

            string outWav = Path.Join(temp, "negative-out.wav");
            var receipt = await decoder.DecodeRegionAsync(mkvPath, source, format, trimPlan, outWav, CancellationToken.None);
            Assert.Equal(9600, receipt.SampleCount48Khz);
            Assert.Equal(4800, receipt.NativeStartSample);
            Assert.Equal(14400, receipt.NativeEndSample);

            short[] pcm = await ReadPcm16MonoSamplesAsync(outWav);
            Assert.Equal(9600, pcm.Length);
            AssertExactImpulses(pcm, [0, 4800]);
        }
        finally
        {
            Directory.Delete(temp, recursive: true);
        }
    }

    [Fact]
    public void ReadAudioFormatAcceptsNonZeroStartsAndRejectsMissingMetadata()
    {
        var source = new VisualSourceKey(Guid.NewGuid(), Guid.NewGuid(), new string('a', 64),
            0, 1, 1000, 0, 1000, 64, 64, 0, 1, 1, "test");
        string json = """
        {
          "streams": [
            { "index": 0, "codec_type": "video", "start_pts": 0, "duration_ts": 1000, "width": 64, "height": 64, "time_base": "1/1000", "sample_aspect_ratio": "1:1" },
            { "index": 1, "codec_type": "audio", "sample_rate": "48000", "channels": 2, "start_pts": -40, "time_base": "1/1000", "duration_ts": 1000 }
          ]
        }
        """;

        var format = FfmpegSemanticSourceDecoder.ReadAudioFormat(json, source);
        Assert.Equal(new RegionalSourceAudioFormat(1, 48000, 2, -40, 1, 1000, 1000), format);

        string missingStart = """
        {
          "streams": [
            { "index": 0, "codec_type": "video", "start_pts": 0, "duration_ts": 1000, "width": 64, "height": 64, "time_base": "1/1000", "sample_aspect_ratio": "1:1" },
            { "index": 1, "codec_type": "audio", "sample_rate": "48000", "channels": 2, "time_base": "1/1000" }
          ]
        }
        """;
        Assert.Throws<NotSupportedException>(() => FfmpegSemanticSourceDecoder.ReadAudioFormat(missingStart, source));
    }

    [Fact]
    public async Task FractionalContainerStartBlocksWithoutRounding()
    {
        var source = new VisualSourceKey(Guid.NewGuid(), Guid.NewGuid(), new string('a', 64),
            0, 1, 1000, 0, 1000, 64, 64, 0, 1, 1, "test");
        var fractionalFormat = new RegionalSourceAudioFormat(1, 48000, 1, 1, 1, 90000, null);
        var plan = RegionalAudioTrim.Plan(source, new(100, 300), fractionalFormat, RegionalAudioTrimMode.InwardContained, 20);
        Assert.True(plan.IsBlocked);

        var decoder = new FfmpegSemanticSourceDecoder();
        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            decoder.DecodeRegionAsync("unused.mkv", source, fractionalFormat, plan, "unused.wav", CancellationToken.None));
    }

    private static async Task<string> CreateOffsetFixtureAsync(
        ProcessRunner runner, string ffmpeg, string tempDir, string itsOffsetSeconds, int[] impulseIndices)
    {
        string wavPath = Path.Join(tempDir, "impulse.wav");
        float[] samples = new float[SampleRate]; // 1.0 s mono 48 kHz
        foreach (int idx in impulseIndices)
        {
            samples[idx] = 0.75f;
        }
        await WavePcm16.WriteMonoAsync(wavPath, samples, SampleRate, CancellationToken.None);

        string mkvPath = Path.Join(tempDir, "fixture.mkv");
        var result = await runner.RunAsync(ffmpeg,
            ["-nostdin", "-hide_banner", "-loglevel", "error", "-y",
             "-f", "lavfi", "-i", "testsrc2=size=64x64:rate=25:duration=1",
             "-itsoffset", itsOffsetSeconds, "-i", wavPath,
             "-map", "0:v:0", "-map", "1:a:0",
             "-c:v", "ffv1", "-c:a", "pcm_s16le",
             "-avoid_negative_ts", "disabled",
             mkvPath],
            CancellationToken.None,
            new ProcessRunOptions(Timeout: TimeSpan.FromSeconds(30)));
        Assert.Equal(0, result.ExitCode);
        return mkvPath;
    }

    private static async Task<(VisualSourceKey Source, RegionalSourceAudioFormat Audio)> BuildSourceAndProbeAsync(
        ProcessRunner runner, string ffprobe, string mkvPath)
    {
        string sha256;
        await using (var fs = File.OpenRead(mkvPath))
        {
            sha256 = Convert.ToHexString(await SHA256.HashDataAsync(fs)).ToLowerInvariant();
        }

        var probe = await runner.RunAsync(ffprobe,
            ["-v", "error", "-show_streams", "-of", "json", mkvPath],
            CancellationToken.None,
            new ProcessRunOptions(Timeout: TimeSpan.FromSeconds(30)));
        Assert.Equal(0, probe.ExitCode);

        using var doc = JsonDocument.Parse(probe.StandardOutput);
        var streams = doc.RootElement.GetProperty("streams").EnumerateArray().ToArray();
        var video = streams.Single(s => s.GetProperty("codec_type").GetString() == "video");
        Assert.Equal(0, long.Parse(video.GetProperty("start_pts").ToString(), CultureInfo.InvariantCulture));

        string[] vtb = video.GetProperty("time_base").GetString()!.Split('/');
        long vDuration = video.TryGetProperty("duration_ts", out var vd) && vd.ValueKind != JsonValueKind.Null
            ? long.Parse(vd.ToString(), CultureInfo.InvariantCulture)
            : 1000;
        var source = new VisualSourceKey(
            Guid.NewGuid(), Guid.NewGuid(), sha256,
            video.GetProperty("index").GetInt32(),
            int.Parse(vtb[0], CultureInfo.InvariantCulture),
            int.Parse(vtb[1], CultureInfo.InvariantCulture),
            0, vDuration,
            video.GetProperty("width").GetInt32(),
            video.GetProperty("height").GetInt32(),
            0, 1, 1, "test-mkv");

        var audio = FfmpegSemanticSourceDecoder.ReadAudioFormat(probe.StandardOutput, source);
        return (source, audio);
    }

    private static async Task<short[]> ReadPcm16MonoSamplesAsync(string wavPath)
    {
        byte[] bytes = await File.ReadAllBytesAsync(wavPath);
        // Find "data" chunk in PCM16 WAV.
        int offset = 12;
        while (offset + 8 <= bytes.Length)
        {
            string id = System.Text.Encoding.ASCII.GetString(bytes, offset, 4);
            int size = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(offset + 4, 4));
            offset += 8;
            if (id == "data")
            {
                short[] pcm = new short[size / 2];
                for (int i = 0; i < pcm.Length; i++)
                {
                    pcm[i] = BinaryPrimitives.ReadInt16LittleEndian(bytes.AsSpan(offset + (i * 2), 2));
                }
                return pcm;
            }
            offset += size;
        }
        throw new InvalidDataException("Missing WAV data chunk.");
    }

    private static void AssertExactImpulses(short[] pcm, int[] expectedIndices)
    {
        var expectedSet = expectedIndices.ToHashSet();
        foreach (int idx in expectedIndices)
        {
            Assert.True(pcm[idx] > 20_000, $"Expected impulse at sample {idx}, found {pcm[idx]}.");
        }
        for (int i = 0; i < pcm.Length; i++)
        {
            if (!expectedSet.Contains(i))
            {
                Assert.Equal(0, pcm[i]);
            }
        }
    }
}
