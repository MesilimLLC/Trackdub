using Trackdub.Domain.Media;
using Trackdub.Media.Process;
using Trackdub.Media.Probe;

namespace Trackdub.Media.Tests;

public sealed class FfmpegMediaProbeTests
{
    [RequiresFfmpegAndFfprobeFact]
    public async Task ProbeAsync_reads_fixture_media_metadata()
    {
        string tempDirectory = Path.Join(Path.GetTempPath(), "Trackdub.Media.Tests", Guid.NewGuid().ToString("N"));
        string sourcePath = await MediaFixtureFactory.CreateSampleVideoAsync(tempDirectory);
        var probe = new FfmpegMediaProbe();

        var result = await probe.ProbeAsync(sourcePath, TestContext.Current.CancellationToken);

        Assert.Equal("mov,mp4,m4a,3gp,3g2,mj2", result.FormatName);
        Assert.True(result.DurationSeconds > 1d);
        Assert.NotEmpty(result.AudioStreams);
        Assert.NotEmpty(result.VideoStreams);
        Assert.True(result.AudioStreams[0].SampleRate > 0);
        Assert.True(result.VideoStreams[0].Width > 0);
    }

    [Fact]
    public async Task ProbeAsync_reuses_snapshot_for_unchanged_file()
    {
        await WithProbeAsync("trackdub-probe-cache-", async (probe, source, runner) =>
        {
            MediaProbeSnapshot first = await probe.ProbeAsync(source, TestContext.Current.CancellationToken);
            MediaProbeSnapshot second = await probe.ProbeAsync(source, TestContext.Current.CancellationToken);

            Assert.Equal(first, second);
            Assert.Equal(1, runner.Calls);
        });
    }

    [Theory]
    [InlineData("""{"start_time":"0.000000","duration":"10.0"}""", """ "start_time":"2.000000","duration":"6.000000" """, 8d)]
    [InlineData("""{"start_time":"5.000000","duration":"10.0"}""", """ "start_time":"7.000000","duration":"6.000000" """, 8d)]
    [InlineData("""{"start_time":"-0.023000","duration":"10.023","tags":{"ENCODER":"Lavf60.16.100"}}""", """ "start_time":"2.000000","tags":{"DURATION":"00:00:08.000000000"} """, 8.023d)]
    [InlineData("""{"start_time":"1.977000","duration":"12.023","tags":{"ENCODER":"Lavf60.16.100"}}""", """ "start_time":"2.000000","tags":{"DURATION":"00:00:08.000000000"} """, 6.023d)]
    [InlineData("""{"start_time":"0.000000","duration":"10.0","tags":{"encoder":"libebml v1.4.5 + libmatroska v1.7.1"}}""", """ "start_time":"2.000000","tags":{"DURATION":"00:00:06.000000000","_STATISTICS_WRITING_APP":"mkvmerge v82.0"} """, 8d)]
    [InlineData("""{"start_time":"0.000000","duration":"10.0","tags":{"ENCODER":"Lavf60.16.100"}}""", """ "start_time":"2.000000","tags":{"DURATION":"00:00:08.000000000","_STATISTICS_WRITING_APP":"mkvmerge v82.0"} """, 8d)]
    [InlineData("""{"duration":"4000"}""", """ "tags":{"DURATION":"01:02:03.500000000"} """, 3723.5d)]
    [InlineData("""{"duration":"10.0"}""", """ "tags":{"DURATION":"unknown"} """, null)]
    [InlineData("""{"duration":"10.0"}""", """ "codec_name":"h264" """, null)]
    [InlineData("""{"duration":"10.0"}""", """ "tags":{"DURATION":"00:99:00.000000000"} """, null)]
    [InlineData("""{"duration":"10.0"}""", """ "tags":{"DURATION":"00:00:60.000000000"} """, null)]
    [InlineData("""{"duration":"10.0","tags":{"ENCODER":"Lavf60"}}""", """ "start_time":"2.000000","tags":{"DURATION":"00:00:01.000000000"} """, null)]
    [InlineData("""{"start_time":"5.000000","duration":"10.0"}""", """ "tags":{"DURATION":"00:00:08.000000000"} """, null)]
    public async Task ProbeAsync_reports_when_the_video_track_ends(string format, string timing, double? expectedEndSeconds)
    {
        string payload = $$$"""{"format":{{{format}}},"streams":[{"index":0,"codec_type":"video",{{{timing}}}}]}""";
        await WithProbeAsync("trackdub-probe-end-", async (probe, source, _) =>
        {
            MediaProbeSnapshot snapshot = await probe.ProbeAsync(source, TestContext.Current.CancellationToken);

            double? endSeconds = Assert.Single(snapshot.VideoStreams).EndSeconds;
            Assert.Equal(expectedEndSeconds.HasValue, endSeconds.HasValue);
            Assert.Equal(expectedEndSeconds ?? 0d, endSeconds ?? 0d, 6);
        }, payload);
    }

    // ffmpeg stamps "encoder" itself, so writing the file with a custom one takes a patch of the finished bytes.
    [RequiresFfmpegAndFfprobeFact]
    public async Task ProbeAsync_reads_packets_when_the_matroska_writer_is_unknown()
    {
        string root = Directory.CreateTempSubdirectory("trackdub-probe-writer-").FullName;
        try
        {
            string sample = await MediaFixtureFactory.CreateSampleVideoAsync(root, TestContext.Current.CancellationToken);
            string source = Path.Join(root, "edited.mkv");
            string ffmpeg = new FfmpegToolResolver().ResolveFfmpegPath();
            ProcessResult mux = await new ProcessRunner().RunAsync(
                ffmpeg,
                ["-y", "-v", "error", "-itsoffset", "2", "-i", sample, "-i", sample, "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", source],
                TestContext.Current.CancellationToken);
            Assert.True(mux.ExitCode == 0, mux.StandardError);
            ReplaceAscii(source, "Lavf", "Edit");

            MediaProbeSnapshot snapshot = await new FfmpegMediaProbe().ProbeAsync(source, TestContext.Current.CancellationToken);

            // 1.25 s of video starting at 2 s.
            Assert.InRange(Assert.Single(snapshot.VideoStreams).EndSeconds ?? 0d, 3.15d, 3.4d);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    private static void ReplaceAscii(string path, string oldText, string newText)
    {
        byte[] bytes = File.ReadAllBytes(path);
        byte[] oldBytes = System.Text.Encoding.ASCII.GetBytes(oldText);
        byte[] newBytes = System.Text.Encoding.ASCII.GetBytes(newText);
        Assert.Equal(oldBytes.Length, newBytes.Length);
        int replaced = 0;
        for (int offset = bytes.AsSpan().IndexOf(oldBytes); offset >= 0; offset = bytes.AsSpan().IndexOf(oldBytes))
        {
            newBytes.CopyTo(bytes, offset);
            replaced++;
        }

        Assert.True(replaced > 0);
        File.WriteAllBytes(path, bytes);
    }

    [Theory]
    [InlineData("""{"pts_time":"5.000000"},{"pts_time":"6.000000"}""", 7d)]
    [InlineData("""{"pts_time":"6.000000","duration_time":"N/A"},{"pts_time":"N/A"}""", 7d)]
    [InlineData("""{"pts_time":"N/A"}""", null)]
    [InlineData("""{"pts_time":"5.000000","duration_time":"1.000000"},{"pts_time":"6.000000","duration_time":"0.500000"}""", 6.5d)]
    [InlineData("""{"pts_time":"5.800000","duration_time":"0.500000"},{"pts_time":"N/A"}""", 7d)]
    [InlineData("""{"pts_time":"4.000000","duration_time":"1.500000"},{"pts_time":"4.800000"}""", 7d)]
    public async Task ProbeAsync_ends_an_unknown_writers_video_after_its_last_packet(string packets, double? expectedEndSeconds)
    {
        const string Metadata = """{"format":{"start_time":"0.0","duration":"12.0"},"streams":[{"index":3,"codec_type":"video","avg_frame_rate":"1/1","start_time":"2.0","tags":{"DURATION":"00:00:05.000000000"}}]}""";
        await WithProbeAsync("trackdub-probe-packets-", async (probe, source, runner) =>
        {
            MediaProbeSnapshot snapshot = await probe.ProbeAsync(source, TestContext.Current.CancellationToken);

            Assert.Equal(2, runner.Calls);
            string packetCommand = string.Join(' ', runner.PacketArguments);
            Assert.Contains("-select_streams 3 -read_intervals 4%86400004 -show_entries packet=pts_time,dts_time,duration_time", packetCommand, StringComparison.Ordinal);
            Assert.Equal(expectedEndSeconds, Assert.Single(snapshot.VideoStreams).EndSeconds);
        }, Metadata, $$"""{"packets":[{{packets}}]}""");
    }

    [Theory]
    [InlineData("00:00:09.000000000", 9d)]
    [InlineData("00:00:05.000000000", 7d)]
    [InlineData("00:00:03.000000000", 7d)]
    public async Task ProbeAsync_picks_the_tag_reading_that_covers_the_last_frame(string tag, double expectedEndSeconds)
    {
        string payload = $$$"""{"format":{"start_time":"0.0","duration":"12.0"},"streams":[{"index":0,"codec_type":"video","avg_frame_rate":"1/1","start_time":"2.0","tags":{"DURATION":"{{{tag}}}"}}],"packets":[{"pts_time":"5.0"},{"pts_time":"6.0"}]}""";
        await WithProbeAsync("trackdub-probe-held-", async (probe, source, _) =>
        {
            MediaProbeSnapshot snapshot = await probe.ProbeAsync(source, TestContext.Current.CancellationToken);

            Assert.Equal(expectedEndSeconds, Assert.Single(snapshot.VideoStreams).EndSeconds ?? 0d, 6);
        }, payload);
    }

    [RequiresFfmpegAndFfprobeFact]
    public async Task ProbeAsync_finds_the_last_shown_frame_of_a_variable_rate_mp4()
    {
        await WithVariableRateMp4Async("lt(t,8)+not(mod(n,30))", 3, async source =>
        {
            var probe = new FfmpegMediaProbe();
            MediaProbeSnapshot snapshot = await probe.ProbeAsync(source, TestContext.Current.CancellationToken);

            // The last frame is shown at 12 s; the MP4 track duration alone ends well before that.
            MediaVideoStream video = Assert.Single(snapshot.VideoStreams);
            Assert.True(video.DurationSeconds < 12d, $"Track duration was {video.DurationSeconds}.");
            Assert.InRange(video.EndSeconds ?? 0d, 12d, 13.1d);
            Assert.True(await probe.HasVideoFramesBetweenAsync(source, 10.5d, 11.5d, TestContext.Current.CancellationToken));
            Assert.False(await probe.HasVideoFramesBetweenAsync(source, 11.1d, 11.9d, TestContext.Current.CancellationToken));
        });
    }

    [Fact]
    public async Task ProbeAsync_reads_the_whole_track_when_the_tag_is_before_its_start()
    {
        const string Metadata = """{"format":{"start_time":"0.0","duration":"20.0"},"streams":[{"index":0,"codec_type":"video","start_time":"10.0","tags":{"DURATION":"00:00:05.000000000"}}]}""";
        await WithProbeAsync("trackdub-probe-early-tag-", async (probe, source, runner) =>
        {
            MediaProbeSnapshot snapshot = await probe.ProbeAsync(source, TestContext.Current.CancellationToken);

            Assert.Equal(12.5d, Assert.Single(snapshot.VideoStreams).EndSeconds);
            Assert.Contains("9%86400009", runner.PacketArguments);
        },
            Metadata,
            """{"packets":[{"pts_time":"12.0","duration_time":"0.5"}]}""");
    }

    [RequiresFfmpegAndFfprobeFact]
    public async Task HasVideoFramesBetweenAsync_finds_a_frame_stored_after_a_later_one()
    {
        await WithVariableRateMp4Async("lt(t,4)+not(mod(n,60))", 3, async source =>
        {
            var probe = new FfmpegMediaProbe();

            Assert.True(await probe.HasVideoFramesBetweenAsync(source, 6.1d, 8.25d, TestContext.Current.CancellationToken));
            Assert.False(await probe.HasVideoFramesBetweenAsync(source, 6.1d, 7.9d, TestContext.Current.CancellationToken));
        });
    }

    [Theory]
    [InlineData("""{"pts_time":"7.0"},{"pts_time":"9.0"}""", false)]
    [InlineData("""{"pts_time":"7.0"},{"pts_time":"8.2"}""", true)]
    [InlineData("""{"pts_time":"7.0"},{"dts_time":"8.2"}""", true)]
    public async Task HasVideoFramesBetweenAsync_only_rules_out_frames_with_known_times(string packets, bool expected)
    {
        const string Metadata = """{"format":{"duration":"12.0"},"streams":[{"index":0,"codec_type":"video"}]}""";
        await WithProbeAsync("trackdub-probe-between-", async (probe, source, _) =>
            Assert.Equal(expected, await probe.HasVideoFramesBetweenAsync(source, 8d, 8.5d, TestContext.Current.CancellationToken)),
            Metadata,
            $$"""{"packets":[{{packets}}]}""");
    }

    [Theory]
    [InlineData("""{"pts_time":"17.0","flags":"K__"},{"pts_time":"19.0","dts_time":"18.6"}""", "8%28.5", 2)]
    [InlineData("""{"pts_time":"17.0","flags":"K__"},{"pts_time":"19.0","dts_time":"17.9"}""", "8%86400008", 3)]
    [InlineData("""{"pts_time":"17.0","flags":"K__"},{"pts_time":"19.0"}""", "8%86400008", 3)]
    [InlineData("""{"pts_time":"17.0","flags":"___"},{"pts_time":"19.0","dts_time":"18.6"}""", null, 4)]
    [InlineData("""{"pts_time":"19.0","dts_time":"18.6","flags":"K__"}""", null, 4)]
    [InlineData("", null, 4)]
    public async Task HasVideoFramesBetweenAsync_reads_more_until_the_packets_cover_the_window(string packets, string? lastInterval, int expectedCalls)
    {
        const string Metadata = """{"format":{"duration":"30.0"},"streams":[{"index":0,"codec_type":"video"}]}""";
        await WithProbeAsync("trackdub-probe-window-", async (probe, source, runner) =>
        {
            Assert.False(await probe.HasVideoFramesBetweenAsync(source, 18d, 18.5d, TestContext.Current.CancellationToken));
            Assert.Equal(expectedCalls, runner.Calls);
            if (lastInterval is null)
            {
                Assert.DoesNotContain("-read_intervals", runner.PacketArguments);
            }
            else
            {
                Assert.Contains(lastInterval, runner.PacketArguments);
            }
        },
            Metadata,
            $$"""{"packets":[{{packets}}]}""");
    }

    [Fact]
    public async Task ReadPacketsAsync_bounds_open_ended_intervals_even_at_epoch_timestamps()
    {
        const string Metadata = """{"format":{"start_time":"0.0","duration":"1700000010.0"},"streams":[{"index":0,"codec_type":"video","start_time":"1700000000.0","tags":{"DURATION":"00:00:05.000000000"}}]}""";
        await WithProbeAsync("trackdub-probe-epoch-", async (probe, source, runner) =>
        {
            MediaProbeSnapshot snapshot = await probe.ProbeAsync(source, TestContext.Current.CancellationToken);

            Assert.Equal(1700000008d, Assert.Single(snapshot.VideoStreams).EndSeconds);
            Assert.Contains("1699999999%1786399999", runner.PacketArguments);
            Assert.DoesNotContain(runner.PacketArguments, static argument => argument.EndsWith('%'));
        },
            Metadata,
            """{"packets":[{"pts_time":"1700000007.5","duration_time":"0.5"}]}""");
    }

    [RequiresFfmpegAndFfprobeFact]
    public async Task HasVideoFramesBetweenAsync_rules_out_frames_after_thousands_of_packets()
    {
        string root = Directory.CreateTempSubdirectory("trackdub-probe-dense-").FullName;
        try
        {
            string source = Path.Join(root, "source.mp4");
            ProcessResult run = await new ProcessRunner().RunAsync(
                new FfmpegToolResolver().ResolveFfmpegPath(),
                ["-y", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:r=240:d=42", "-vf", "select='lt(t,33.8)+gte(t,40)'", "-fps_mode", "passthrough", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-g", "2880", source],
                TestContext.Current.CancellationToken);
            Assert.True(run.ExitCode == 0, run.StandardError);
            var probe = new FfmpegMediaProbe();

            Assert.False(await probe.HasVideoFramesBetweenAsync(source, 33.9d, 36.5d, TestContext.Current.CancellationToken));
            Assert.True(await probe.HasVideoFramesBetweenAsync(source, 33.9d, 40.1d, TestContext.Current.CancellationToken));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [RequiresFfmpegAndFfprobeFact]
    public async Task HasVideoFramesBetweenAsync_finds_every_frame_of_a_transport_stream()
    {
        string root = Directory.CreateTempSubdirectory("trackdub-probe-ts-").FullName;
        try
        {
            string source = Path.Join(root, "source.ts");
            ProcessResult run = await new ProcessRunner().RunAsync(
                new FfmpegToolResolver().ResolveFfmpegPath(),
                ["-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=160x90:r=2:d=16", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-bf", "3", "-g", "6", source],
                TestContext.Current.CancellationToken);
            Assert.True(run.ExitCode == 0, run.StandardError);
            var probe = new FfmpegMediaProbe();

            for (double frame = 11d; frame < 15d; frame += 0.5d)
            {
                Assert.True(await probe.HasVideoFramesBetweenAsync(source, frame - 0.01d, frame + 0.1d, TestContext.Current.CancellationToken), $"Missed the frame at {frame} s.");
                Assert.False(await probe.HasVideoFramesBetweenAsync(source, frame + 0.1d, frame + 0.4d, TestContext.Current.CancellationToken), $"Found a frame after {frame} s.");
            }
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [RequiresFfmpegAndFfprobeFact]
    public async Task HasVideoFramesBetweenAsync_finds_frames_stored_before_the_part_it_reads()
    {
        string root = Directory.CreateTempSubdirectory("trackdub-probe-sparse-").FullName;
        try
        {
            // One frame every 6 s, stored out of presentation order. Keep a later frame after 30 s
            // so the 30 s probe is not also testing the platform-specific end-of-file boundary.
            string source = Path.Join(root, "source.ts");
            ProcessResult run = await new ProcessRunner().RunAsync(
                new FfmpegToolResolver().ResolveFfmpegPath(),
                ["-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=160x90:r=5:d=37", "-vf", "select='not(mod(n,30))'", "-fps_mode", "passthrough", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-bf", "2", "-b_strategy", "0", "-sc_threshold", "0", "-threads", "1", source],
                TestContext.Current.CancellationToken);
            Assert.True(run.ExitCode == 0, run.StandardError);
            var probe = new FfmpegMediaProbe();

            for (double frame = 0d; frame <= 30d; frame += 6d)
            {
                Assert.True(await probe.HasVideoFramesBetweenAsync(source, frame - 0.1d, frame + 0.1d, TestContext.Current.CancellationToken), $"Missed the frame at {frame} s.");
                Assert.False(await probe.HasVideoFramesBetweenAsync(source, frame + 0.1d, frame + 5.9d, TestContext.Current.CancellationToken), $"Found a frame after {frame} s.");
            }
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [RequiresFfmpegAndFfprobeFact]
    public async Task ProbeAsync_does_not_stretch_a_short_last_frame_after_a_long_gap()
    {
        await WithVariableRateMp4Async("lt(t,8)+eq(n,240)+eq(n,300)", 0, async source =>
        {
            MediaProbeSnapshot snapshot = await new FfmpegMediaProbe().ProbeAsync(source, TestContext.Current.CancellationToken);

            Assert.InRange(Assert.Single(snapshot.VideoStreams).EndSeconds ?? 0d, 10d, 10.2d);
        });
    }

    [RequiresFfmpegAndFfprobeFact]
    public async Task ProbeAsync_finds_the_last_shown_frame_when_the_video_is_the_longest_track()
    {
        await WithVariableRateMp4Async("lt(t,10)+gt(t,12.9)", 3, async source =>
        {
            MediaProbeSnapshot snapshot = await new FfmpegMediaProbe().ProbeAsync(source, TestContext.Current.CancellationToken);

            Assert.True(snapshot.DurationSeconds < 11d, $"File duration was {snapshot.DurationSeconds}.");
            Assert.InRange(Assert.Single(snapshot.VideoStreams).EndSeconds ?? 0d, 12.9d, 13.1d);
        }, audioSeconds: 5);
    }

    [Fact]
    public async Task ProbeAsync_trusts_a_known_last_frame_duration_when_earlier_packets_have_none()
    {
        const string Metadata = """{"format":{"start_time":"0.0","duration":"8.553"},"streams":[{"index":0,"codec_type":"video","start_time":"0.523","tags":{"DURATION":"00:00:08.030000000"}}]}""";
        await WithProbeAsync("trackdub-probe-mixed-", async (probe, source, _) =>
        {
            MediaProbeSnapshot snapshot = await probe.ProbeAsync(source, TestContext.Current.CancellationToken);

            Assert.Equal(8.523d, Assert.Single(snapshot.VideoStreams).EndSeconds ?? 0d, 6);
        },
            Metadata,
            """{"packets":[{"pts_time":"7.523"},{"pts_time":"8.023","duration_time":"0.500"}]}""");
    }

    [Fact]
    public async Task ProbeAsync_does_not_extend_the_reported_end_by_an_estimated_frame_duration()
    {
        const string Metadata = """{"format":{"start_time":"0.0","duration":"12.0"},"streams":[{"index":0,"codec_type":"video","start_time":"0.0","duration":"10.0","avg_frame_rate":"1/1"}]}""";
        await WithProbeAsync("trackdub-probe-estimate-", async (probe, source, runner) =>
        {
            MediaProbeSnapshot snapshot = await probe.ProbeAsync(source, TestContext.Current.CancellationToken);

            Assert.Equal(2, runner.Calls);
            Assert.Equal(10d, Assert.Single(snapshot.VideoStreams).EndSeconds);
        },
            Metadata,
            """{"packets":[{"pts_time":"9.95"}]}""");
    }

    private static async Task WithVariableRateMp4Async(string selectedFrames, int reorderedFrames, Func<string, Task> test, int audioSeconds = 13)
    {
        string root = Directory.CreateTempSubdirectory("trackdub-probe-vfr-").FullName;
        try
        {
            string source = Path.Join(root, "vfr.mp4");
            string intermediate = Path.Join(root, "vfr.mkv");
            string ffmpeg = new FfmpegToolResolver().ResolveFfmpegPath();
            string[][] commands =
            [
                ["-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=160x90:r=30:d=13", "-vf", $"select='{selectedFrames}'", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-bf", $"{reorderedFrames}", intermediate],
                ["-y", "-v", "error", "-i", intermediate, "-f", "lavfi", "-i", $"sine=d={audioSeconds}", "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", source]
            ];
            foreach (string[] arguments in commands)
            {
                ProcessResult run = await new ProcessRunner().RunAsync(ffmpeg, arguments, TestContext.Current.CancellationToken);
                Assert.True(run.ExitCode == 0, run.StandardError);
            }

            await test(source);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public async Task ProbeAsync_reads_timestamps_under_a_comma_decimal_culture()
    {
        const string Payload = """{"format":{"start_time":"0.500000","duration":"10.000000"},"streams":[{"index":0,"codec_type":"video","start_time":"2.000000","duration":"6.000000"}]}""";
        System.Globalization.CultureInfo previous = System.Globalization.CultureInfo.CurrentCulture;
        System.Globalization.CultureInfo.CurrentCulture = System.Globalization.CultureInfo.GetCultureInfo("de-DE");
        try
        {
            await WithProbeAsync("trackdub-probe-culture-", async (probe, source, _) =>
            {
                MediaProbeSnapshot snapshot = await probe.ProbeAsync(source, TestContext.Current.CancellationToken);

                Assert.Equal(10d, snapshot.DurationSeconds, 6);
                Assert.Equal(7.5d, Assert.Single(snapshot.VideoStreams).EndSeconds ?? 0d, 6);
            }, Payload);
        }
        finally
        {
            System.Globalization.CultureInfo.CurrentCulture = previous;
        }
    }

    [Fact]
    public async Task ProbeAsync_leaves_the_video_end_unknown_when_the_packet_output_is_unreadable()
    {
        // The metadata parses, but "packets" is not an array, so only the packet read fails.
        const string Payload = """{"format":{"duration":"12.0"},"streams":[{"index":0,"codec_type":"video","start_time":"2.0","tags":{"DURATION":"00:00:05.000000000"}}],"packets":"cut"}""";
        await WithProbeAsync("trackdub-probe-badpackets-", async (probe, source, runner) =>
        {
            MediaProbeSnapshot snapshot = await probe.ProbeAsync(source, TestContext.Current.CancellationToken);

            Assert.Equal(2, runner.Calls);
            Assert.Null(Assert.Single(snapshot.VideoStreams).EndSeconds);
        }, Payload);
    }

    [Fact]
    public async Task ProbeAsync_uses_the_only_tag_reading_that_fits_the_container_when_packets_are_unavailable()
    {
        const string Payload = """{"format":{"start_time":"0.0","duration":"3.25","tags":{"ENCODER":"Edit63.17.100"}},"streams":[{"index":0,"codec_type":"video","start_time":"2.0","tags":{"DURATION":"00:00:03.250000000"}}]}""";
        await WithProbeAsync("trackdub-probe-tagfallback-", async (probe, source, runner) =>
        {
            MediaProbeSnapshot snapshot = await probe.ProbeAsync(source, TestContext.Current.CancellationToken);

            Assert.Equal(2, runner.Calls);
            Assert.Equal(3.25d, Assert.Single(snapshot.VideoStreams).EndSeconds ?? 0d, 6);
        }, Payload, "not-json");
    }

    [Fact]
    public async Task ProbeAsync_reprobes_when_source_stat_changes()
    {
        await WithProbeAsync("trackdub-probe-miss-", async (probe, source, runner) =>
        {
            await probe.ProbeAsync(source, TestContext.Current.CancellationToken);
            File.AppendAllText(source, "changed");
            await probe.ProbeAsync(source, TestContext.Current.CancellationToken);

            Assert.Equal(2, runner.Calls);
        });
    }

    [Fact]
    public async Task ProbeAsync_invalidates_resolved_tool_paths_when_launch_fails()
    {
        string root = Directory.CreateTempSubdirectory("trackdub-probe-launch-").FullName;
        string source = Path.Join(root, "source.mp4");
        File.WriteAllBytes(source, [1, 2, 3]);
        var resolver = new RecordingToolResolver("/fake/ffprobe");
        var runner = new FailingThenSucceedingRunner(ValidPayload);
        var probe = new FfmpegMediaProbe(runner, resolver);
        try
        {
            await Assert.ThrowsAsync<System.ComponentModel.Win32Exception>(
                () => probe.ProbeAsync(source, TestContext.Current.CancellationToken));
            Assert.Equal(1, resolver.InvalidateCalls);

            MediaProbeSnapshot snapshot = await probe.ProbeAsync(source, TestContext.Current.CancellationToken);

            Assert.Equal(2, runner.Calls);
            Assert.Equal("mov,mp4,m4a,3gp,3g2,mj2", snapshot.FormatName);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public async Task ProbeAsync_does_not_share_snapshots_for_case_distinct_paths()
    {
        string root = Directory.CreateTempSubdirectory("trackdub-probe-case-").FullName;
        string upper = Path.Join(root, "Clip.mp4");
        string lower = Path.Join(root, "clip.mp4");
        File.WriteAllBytes(upper, [1, 2, 3]);
        if (File.Exists(lower))
        {
            // Case-insensitive filesystem: both names identify the same file.
            Directory.Delete(root, recursive: true);
            return;
        }

        File.WriteAllBytes(lower, [1, 2, 3]);
        DateTime timestamp = DateTime.UtcNow.AddMinutes(-1);
        File.SetLastWriteTimeUtc(upper, timestamp);
        File.SetLastWriteTimeUtc(lower, timestamp);
        var resolver = new RecordingToolResolver("/fake/ffprobe");
        var runner = new RecordingProbeRunner(ValidPayload);
        var probe = new FfmpegMediaProbe(runner, resolver);
        try
        {
            await probe.ProbeAsync(upper, TestContext.Current.CancellationToken);
            await probe.ProbeAsync(lower, TestContext.Current.CancellationToken);

            Assert.Equal(2, runner.Calls);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    private static async Task WithProbeAsync(
        string prefix,
        Func<FfmpegMediaProbe, string, RecordingProbeRunner, Task> test, string payload = ValidPayload,
        string? packetPayload = null)
    {
        string root = Directory.CreateTempSubdirectory(prefix).FullName;
        string source = Path.Join(root, "source.mp4");
        string ffmpeg = Path.Join(root, ToolName("ffmpeg"));
        string ffprobe = Path.Join(root, ToolName("ffprobe"));
        File.WriteAllBytes(source, [1, 2, 3]);
        File.WriteAllBytes(ffmpeg, [0]);
        File.WriteAllBytes(ffprobe, [0]);
        var runner = new RecordingProbeRunner(payload, packetPayload);
        var probe = new FfmpegMediaProbe(runner, ffmpeg, ffprobe);
        try
        {
            await test(probe, source, runner);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    private static string ToolName(string baseName) =>
        OperatingSystem.IsWindows() ? $"{baseName}.exe" : baseName;

    private const string ValidPayload = """
        {"format":{"format_name":"mov,mp4,m4a,3gp,3g2,mj2","duration":"2.0"},"streams":[{"index":0,"codec_type":"audio","codec_name":"aac","sample_rate":"48000","channels":2},{"index":1,"codec_type":"video","codec_name":"h264","width":640,"height":360,"avg_frame_rate":"30/1"}]}
        """;

    private sealed class RecordingProbeRunner(string output, string? packetOutput = null) : IProcessRunner
    {
        public int Calls { get; private set; }

        public IReadOnlyList<string> PacketArguments { get; private set; } = [];

        public Task<ProcessResult> RunAsync(
            string executablePath,
            IReadOnlyList<string> arguments,
            CancellationToken cancellationToken,
            ProcessRunOptions? options = null)
        {
            Calls++;
            if (arguments.Contains("-show_entries"))
            {
                PacketArguments = arguments;
                return Task.FromResult(new ProcessResult(0, packetOutput ?? output, string.Empty));
            }

            return Task.FromResult(new ProcessResult(0, output, string.Empty));
        }
    }

    private sealed class FailingThenSucceedingRunner(string output) : IProcessRunner
    {
        public int Calls { get; private set; }

        public Task<ProcessResult> RunAsync(
            string executablePath,
            IReadOnlyList<string> arguments,
            CancellationToken cancellationToken,
            ProcessRunOptions? options = null)
        {
            Calls++;
            if (Calls == 1)
            {
                throw new System.ComponentModel.Win32Exception("ffprobe could not be launched.");
            }

            return Task.FromResult(new ProcessResult(0, output, string.Empty));
        }
    }

    private sealed class RecordingToolResolver(string ffprobePath) : IFfmpegToolResolver
    {
        public int InvalidateCalls { get; private set; }

        public string ResolveFfmpegPath(bool allowAutoDownload = true) => "ffmpeg";

        public string ResolveFfprobePath(bool allowAutoDownload = true) => ffprobePath;

        public void InvalidateResolvedPaths() => InvalidateCalls++;
    }
}
