using System.Diagnostics;
using Trackdub.TestDoubles;
using Trackdub.Domain.Media;
using Trackdub.Media.Playback;

namespace Trackdub.Media.Tests;

public sealed class PlaybackCapabilityProbeTests
{
    [Fact]
    public void Assess_prefers_media_foundation_for_common_mp4()
    {
        var probe = new PlaybackCapabilityProbe();
        var source = new MediaSourceDescriptor(
            Path.Join("virtual-media", "sample.mp4"),
            new MediaProbeSnapshot(
                "mov,mp4,m4a,3gp,3g2,mj2",
                "QuickTime / MOV",
                12.0,
                2048,
                [new MediaAudioStream(0, "aac", 2, 44100, 12.0)],
                [new MediaVideoStream(1, "h264", 1920, 1080, 24.0, 12.0)]));

        PlaybackCapabilityAssessment assessment = probe.Assess(source);

        Assert.Equal(PlaybackBackendKind.MediaFoundation, assessment.PreferredBackend);
        Assert.True(assessment.IsLikelySupportedByCurrentWindowsMediaStack);
        Assert.Equal("h264", assessment.VideoCodec);
        Assert.Equal("aac", assessment.AudioCodec);
    }

    [Fact]
    public void Assess_routes_uncommon_container_to_fallback_and_flags_hdr()
    {
        var probe = new PlaybackCapabilityProbe();
        var source = new MediaSourceDescriptor(
            Path.Join("virtual-media", "sample.mkv"),
            new MediaProbeSnapshot(
                "matroska,webm",
                "Matroska / WebM",
                12.0,
                4096,
                [new MediaAudioStream(0, "opus", 2, 48000, 12.0)],
                [new MediaVideoStream(1, "prores", 1920, 1080, 24.0, 12.0, ColorTransfer: "smpte2084")],
                [new MediaSubtitleStream(2, "ass", "eng")]));

        PlaybackCapabilityAssessment assessment = probe.Assess(source);

        Assert.Equal(PlaybackBackendKind.FfmpegFallback, assessment.PreferredBackend);
        Assert.False(assessment.IsLikelySupportedByCurrentWindowsMediaStack);
        Assert.True(assessment.IsHdrLikely);
        Assert.Equal(1, assessment.SubtitleTrackCount);
        Assert.Contains("Windows native playback is unlikely", assessment.WarningMessage);
    }
}

public sealed class PlaybackServiceTests
{
    [Fact]
    public async Task Open_seek_and_rate_change_flow_through_selected_backend()
    {
        var backend = new FakePlaybackBackend();
        var service = new PlaybackService(
            new PlaybackCapabilityProbe(),
            new FakePlaybackBackendFactory().Add(PlaybackBackendKind.MediaFoundation, backend));
        var source = new MediaSourceDescriptor(
            Path.Join("virtual-media", "sample.mp4"),
            new MediaProbeSnapshot(
                "mp4",
                "MP4",
                5.0,
                2048,
                [new MediaAudioStream(0, "aac", 2, 44100, 5.0)],
                [new MediaVideoStream(1, "h264", 1280, 720, 24.0, 5.0)]));

        PlaybackOpenResult openResult = await service.OpenAsync(source, TestContext.Current.CancellationToken);
        await service.SeekAsync(TimeSpan.FromSeconds(2.5), TestContext.Current.CancellationToken);
        await service.SetPlaybackRateAsync(1.25, TestContext.Current.CancellationToken);
        await service.PlayAsync(TestContext.Current.CancellationToken);
        PlaybackSnapshot snapshot = await service.GetSnapshotAsync(TestContext.Current.CancellationToken);

        Assert.True(openResult.IsBackendAvailable);
        Assert.Equal(TimeSpan.FromSeconds(2.5), snapshot.Position);
        Assert.Equal(1.25, snapshot.PlaybackRate);
        Assert.True(snapshot.IsPlaying);
    }

    [Fact]
    public async Task SetVolumeAsync_clamps_and_flows_through_selected_backend()
    {
        var backend = new FakePlaybackBackend();
        var service = new PlaybackService(
            new PlaybackCapabilityProbe(),
            new FakePlaybackBackendFactory().Add(PlaybackBackendKind.MediaFoundation, backend));
        var source = new MediaSourceDescriptor(
            Path.Join("virtual-media", "sample.mp4"),
            new MediaProbeSnapshot(
                "mp4",
                "MP4",
                5.0,
                2048,
                [new MediaAudioStream(0, "aac", 2, 44100, 5.0)],
                [new MediaVideoStream(1, "h264", 1280, 720, 24.0, 5.0)]));

        await service.OpenAsync(source, TestContext.Current.CancellationToken);
        await service.SetVolumeAsync(0.25d, TestContext.Current.CancellationToken);
        Assert.Equal(0.25d, backend.Volume, 3);

        await service.SetVolumeAsync(2d, TestContext.Current.CancellationToken);
        Assert.Equal(1d, backend.Volume, 3);

        await service.SetVolumeAsync(double.NaN, TestContext.Current.CancellationToken);
        Assert.Equal(1d, backend.Volume, 3);
    }

    [Fact]
    public async Task Open_leaves_playback_unavailable_when_required_fallback_backend_is_missing()
    {
        var service = new PlaybackService(new PlaybackCapabilityProbe(), new FakePlaybackBackendFactory());
        var source = new MediaSourceDescriptor(
            Path.Join("virtual-media", "sample.mkv"),
            new MediaProbeSnapshot(
                "matroska,webm",
                "Matroska / WebM",
                12.0,
                4096,
                [new MediaAudioStream(0, "opus", 2, 48000, 12.0)],
                [new MediaVideoStream(1, "prores", 1920, 1080, 24.0, 12.0)]));

        PlaybackOpenResult openResult = await service.OpenAsync(source, TestContext.Current.CancellationToken);

        Assert.False(openResult.IsBackendAvailable);
        Assert.False(openResult.Snapshot.IsLoaded);
        Assert.Equal(PlaybackBackendKind.FfmpegFallback, openResult.Assessment.PreferredBackend);
        Assert.Contains("not implemented", openResult.Snapshot.WarningMessage);
    }

    [Fact]
    public async Task Open_surfaces_runtime_media_failure_warning_for_supported_source()
    {
        var backend = new FakePlaybackBackend
        {
            WarningOnOpen = "Media Foundation failed to open or play this source (Network)."
        };
        var service = new PlaybackService(
            new PlaybackCapabilityProbe(),
            new FakePlaybackBackendFactory().Add(PlaybackBackendKind.MediaFoundation, backend));
        var source = new MediaSourceDescriptor(
            Path.Join("virtual-media", "sample.mp4"),
            new MediaProbeSnapshot(
                "mp4",
                "MP4",
                5.0,
                2048,
                [new MediaAudioStream(0, "aac", 2, 44100, 5.0)],
                [new MediaVideoStream(1, "h264", 1280, 720, 24.0, 5.0)]));

        PlaybackOpenResult openResult = await service.OpenAsync(source, TestContext.Current.CancellationToken);

        Assert.True(openResult.IsBackendAvailable);
        Assert.False(openResult.Snapshot.IsLoaded);
        Assert.Contains("failed to open or play", openResult.Snapshot.WarningMessage);
    }

    [Fact]
    public async Task Open_with_LibMpv_backend_kind_flows_through_fake_factory()
    {
        var backend = new FakePlaybackBackend();
        var probe = new LibMpvPlaybackCapabilityProbeStub();
        var service = new PlaybackService(
            probe,
            new FakePlaybackBackendFactory().Add(PlaybackBackendKind.LibMpv, backend));
        var source = new MediaSourceDescriptor(
            @"D:\media\sample.mp4",
            new MediaProbeSnapshot(
                "mp4",
                "MP4",
                5.0,
                2048,
                [new MediaAudioStream(0, "aac", 2, 44100, 5.0)],
                [new MediaVideoStream(1, "h264", 1280, 720, 24.0, 5.0)]));

        PlaybackOpenResult openResult = await service.OpenAsync(source, TestContext.Current.CancellationToken);

        Assert.True(openResult.IsBackendAvailable);
        Assert.True(openResult.Snapshot.IsLoaded);
        Assert.Equal(PlaybackBackendKind.LibMpv, openResult.Assessment.PreferredBackend);
    }

    [Fact]
    public async Task Open_reports_unavailable_when_libmpv_loads_nothing()
    {
        var mpvBackend = new FakePlaybackBackend { WarningOnOpen = "libmpv compositor initialization failed." };
        var service = new PlaybackService(
            new LibMpvPlaybackCapabilityProbeStub(),
            new FakePlaybackBackendFactory().Add(PlaybackBackendKind.LibMpv, mpvBackend));
        var source = new MediaSourceDescriptor(
            @"D:\media\sample.mp4",
            new MediaProbeSnapshot(
                "mp4",
                "MP4",
                5.0,
                2048,
                [new MediaAudioStream(0, "aac", 2, 44100, 5.0)],
                [new MediaVideoStream(1, "h264", 1280, 720, 24.0, 5.0)]));

        PlaybackOpenResult openResult = await service.OpenAsync(source, TestContext.Current.CancellationToken);

        Assert.False(openResult.IsBackendAvailable);
        Assert.False(openResult.Snapshot.IsLoaded);
        Assert.Equal(PlaybackBackendKind.LibMpv, openResult.Assessment.PreferredBackend);
        Assert.Contains("libmpv compositor initialization failed.", openResult.Snapshot.WarningMessage, StringComparison.Ordinal);
    }

    [Fact]
    public async Task PreparePreviewFrameAsync_flows_through_compositor_backend()
    {
        var backend = new FakePlaybackBackend();
        var service = new PlaybackService(
            new PlaybackCapabilityProbe(),
            new FakePlaybackBackendFactory().Add(PlaybackBackendKind.MediaFoundation, backend));
        var source = new MediaSourceDescriptor(
            Path.Join("virtual-media", "sample.mp4"),
            new MediaProbeSnapshot(
                "mp4",
                "MP4",
                5.0,
                2048,
                [new MediaAudioStream(0, "aac", 2, 44100, 5.0)],
                [new MediaVideoStream(1, "h264", 1280, 720, 24.0, 5.0)]));
        var sink = new RecordingFrameSink();

        await service.OpenAsync(source, TestContext.Current.CancellationToken);
        await service.TryAttachFrameSinkAsync(sink, TestContext.Current.CancellationToken);
        await service.PreparePreviewFrameAsync(TestContext.Current.CancellationToken);

        Assert.NotNull(sink.LastFrame);
    }

    [Fact]
    public async Task TryAttachFrameSink_flows_through_selected_backend()
    {
        var backend = new FakePlaybackBackend();
        var service = new PlaybackService(
            new PlaybackCapabilityProbe(),
            new FakePlaybackBackendFactory().Add(PlaybackBackendKind.MediaFoundation, backend));
        var source = new MediaSourceDescriptor(
            Path.Join("virtual-media", "sample.mp4"),
            new MediaProbeSnapshot(
                "mp4",
                "MP4",
                5.0,
                2048,
                [new MediaAudioStream(0, "aac", 2, 44100, 5.0)],
                [new MediaVideoStream(1, "h264", 1280, 720, 24.0, 5.0)]));
        var sink = new RecordingFrameSink();

        await service.OpenAsync(source, TestContext.Current.CancellationToken);

        Assert.True(await service.TryAttachFrameSinkAsync(sink, TestContext.Current.CancellationToken));
        Assert.Same(sink, backend.AttachedFrameSink);
    }

    [Fact]
    public async Task Open_reports_unavailable_when_LibMpv_backend_is_missing_from_factory()
    {
        var probe = new LibMpvPlaybackCapabilityProbeStub();
        var service = new PlaybackService(probe, new FakePlaybackBackendFactory());
        var source = new MediaSourceDescriptor(
            @"D:\media\sample.mp4",
            new MediaProbeSnapshot(
                "mp4",
                "MP4",
                5.0,
                2048,
                [new MediaAudioStream(0, "aac", 2, 44100, 5.0)],
                [new MediaVideoStream(1, "h264", 1280, 720, 24.0, 5.0)]));

        PlaybackOpenResult openResult = await service.OpenAsync(source, TestContext.Current.CancellationToken);

        Assert.False(openResult.IsBackendAvailable);
        Assert.False(openResult.Snapshot.IsLoaded);
        Assert.Equal(PlaybackBackendKind.LibMpv, openResult.Assessment.PreferredBackend);
        Assert.Contains("libmpv runtime", openResult.Snapshot.WarningMessage);
    }

    // ── Regression tests: backend throws instead of returning a warning ──────────
    // Prior to the fix, LibMpvCompositedPlaybackBackend.OpenAsync() began propagating
    // exceptions (OperationCanceledException and InvalidOperationException) instead of
    // silently setting a WarningMessage. PlaybackService.OpenAsync() had no catch clause
    // around primary.OpenAsync(), so the exception escaped to ApplyProjectStateAsync,
    // which showed a generic "UI refresh failed" message instead of a playback warning.
    // The fix wraps backend.OpenAsync() calls in PlaybackService with exception handlers
    // that convert thrown exceptions to IsBackendAvailable=false + WarningMessage.

    [Fact]
    public async Task Open_returns_unavailable_when_libmpv_backend_throws_instead_of_returning_warning()
    {
        var mpvBackend = new FakePlaybackBackend
        {
            ExceptionOnOpen = new InvalidOperationException("libmpv compositor initialization failed.")
        };
        var probe = new LibMpvPlaybackCapabilityProbeStub();
        var factory = new FakePlaybackBackendFactory()
            .Add(PlaybackBackendKind.LibMpv, mpvBackend);
        var service = new PlaybackService(probe, factory);
        var source = new MediaSourceDescriptor(
            @"D:\media\sample.mp4",
            new MediaProbeSnapshot(
                "mp4",
                "MP4",
                5.0,
                2048,
                [new MediaAudioStream(0, "aac", 2, 44100, 5.0)],
                [new MediaVideoStream(1, "h264", 1280, 720, 24.0, 5.0)]));

        PlaybackOpenResult openResult = await service.OpenAsync(source, TestContext.Current.CancellationToken);

        Assert.False(openResult.IsBackendAvailable);
        Assert.False(openResult.Snapshot.IsLoaded);
        // The exception message must surface as a warning so the UI can display it,
        // rather than escaping as an unhandled exception and showing a generic error.
        Assert.Contains("libmpv compositor initialization failed", openResult.Snapshot.WarningMessage, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Transport_commands_no_op_without_blocking_while_open_is_in_progress()
    {
        // OpenAsync's slow phase (primary.OpenAsync) runs gate-free specifically so callers
        // like the position timer and transport commands never queue up behind it. A
        // transport command issued mid-open must return promptly and skip the backend
        // entirely (State == Opening) rather than block until the open completes.
        var backend = new BlockingOpenPlaybackBackend();
        var service = new PlaybackService(
            new PlaybackCapabilityProbe(),
            new FakePlaybackBackendFactory().Add(PlaybackBackendKind.MediaFoundation, backend));
        var source = new MediaSourceDescriptor(
            Path.Join("virtual-media", "sample.mp4"),
            new MediaProbeSnapshot(
                "mp4",
                "MP4",
                5.0,
                2048,
                [new MediaAudioStream(0, "aac", 2, 44100, 5.0)],
                [new MediaVideoStream(1, "h264", 1280, 720, 24.0, 5.0)]));

        Task<PlaybackOpenResult> openTask = service.OpenAsync(source, TestContext.Current.CancellationToken);
        await backend.OpenStarted.Task.WaitAsync(TestContext.Current.CancellationToken);

        Assert.Equal(BackendState.Opening, service.State);

        Task playTask = service.PlayAsync(TestContext.Current.CancellationToken);
        Task firstCompleted = await Task.WhenAny(
            playTask,
            Task.Delay(TimeSpan.FromMilliseconds(100), TestContext.Current.CancellationToken));

        Assert.Same(playTask, firstCompleted);
        Assert.False(backend.PlayWasCalled);

        backend.OpenCanComplete.SetResult();
        PlaybackOpenResult openResult = await openTask.WaitAsync(TestContext.Current.CancellationToken);

        Assert.True(openResult.IsBackendAvailable);
        Assert.Equal(BackendState.Ready, service.State);
    }

    [Fact]
    public async Task GetSnapshotAsync_returns_empty_immediately_while_open_is_in_progress()
    {
        var backend = new BlockingOpenPlaybackBackend();
        var service = new PlaybackService(
            new PlaybackCapabilityProbe(),
            new FakePlaybackBackendFactory().Add(PlaybackBackendKind.MediaFoundation, backend));
        var source = new MediaSourceDescriptor(
            Path.Join("virtual-media", "sample.mp4"),
            new MediaProbeSnapshot(
                "mp4",
                "MP4",
                5.0,
                2048,
                [new MediaAudioStream(0, "aac", 2, 44100, 5.0)],
                [new MediaVideoStream(1, "h264", 1280, 720, 24.0, 5.0)]));

        Task<PlaybackOpenResult> openTask = service.OpenAsync(source, TestContext.Current.CancellationToken);
        await backend.OpenStarted.Task.WaitAsync(TestContext.Current.CancellationToken);

        PlaybackSnapshot snapshot = await service.GetSnapshotAsync(TestContext.Current.CancellationToken)
            .WaitAsync(TimeSpan.FromMilliseconds(100), TestContext.Current.CancellationToken);

        Assert.Equal(PlaybackSnapshot.Empty, snapshot);

        backend.OpenCanComplete.SetResult();
        await openTask.WaitAsync(TestContext.Current.CancellationToken);
    }

    [Fact]
    public async Task Open_surfaces_snapshot_failure_and_finishes_opening()
    {
        var backend = new GatedPlaybackBackend(failSnapshot: true);
        var service = new PlaybackService(
            new LibMpvPlaybackCapabilityProbeStub(),
            new SequencedPlaybackBackendFactory(backend));

        PlaybackOpenResult result = await service.OpenAsync(CreateSource(), TestContext.Current.CancellationToken);

        Assert.False(result.IsBackendAvailable);
        Assert.False(result.Snapshot.IsLoaded);
        Assert.Equal("Snapshot failed.", result.Snapshot.WarningMessage);
        Assert.Equal(BackendState.Failed, service.State);
    }

    [Fact]
    public async Task Reset_propagates_disposal_failure_and_detaches_backend_once()
    {
        var backend = new GatedPlaybackBackend { FailDispose = true };
        var service = new PlaybackService(
            new PlaybackCapabilityProbe(),
            new SequencedPlaybackBackendFactory(backend));
        CancellationToken ct = TestContext.Current.CancellationToken;
        await service.OpenAsync(CreateSource(), ct);

        await Assert.ThrowsAsync<InvalidOperationException>(() => service.ResetAsync(ct));
        await service.ResetAsync(ct);

        Assert.Equal(1, backend.DisposeCount);
    }

    [Fact]
    public async Task Reset_during_open_delays_disposal_until_open_finishes_and_disposes_once()
    {
        var backend = new GatedPlaybackBackend(blockOpen: true);
        var service = new PlaybackService(
            new PlaybackCapabilityProbe(),
            new SequencedPlaybackBackendFactory(backend));
        using var cancellation = new CancellationTokenSource();

        Task<PlaybackOpenResult> openTask = service.OpenAsync(CreateSource(), cancellation.Token);
        await backend.OpenStarted.Task.WaitAsync(TestContext.Current.CancellationToken);

        await service.ResetAsync(TestContext.Current.CancellationToken);

        Assert.Equal(BackendState.None, service.State);
        Assert.Equal(0, backend.DisposeCount);

        backend.AllowOpenToComplete.SetResult();
        PlaybackOpenResult openResult = await openTask.WaitAsync(TestContext.Current.CancellationToken);
        await backend.Disposed.Task.WaitAsync(TestContext.Current.CancellationToken);

        Assert.False(openResult.IsBackendAvailable);
        Assert.Contains("Superseded", openResult.Snapshot.WarningMessage, StringComparison.Ordinal);
        Assert.Equal(BackendState.None, service.State);
        Assert.Equal(1, backend.DisposeCount);
    }

    [Fact]
    public async Task Reset_after_cancelled_open_propagates_deferred_disposal_failure()
    {
        var backend = new GatedPlaybackBackend(blockOpen: true)
        {
            FailDispose = true,
            DisposeDelay = TimeSpan.FromMilliseconds(800),
        };
        var service = new PlaybackService(
            new PlaybackCapabilityProbe(),
            new SequencedPlaybackBackendFactory(backend));
        using var cancellation = new CancellationTokenSource();
        CancellationToken ct = TestContext.Current.CancellationToken;

        Task<PlaybackOpenResult> openTask = service.OpenAsync(CreateSource(), cancellation.Token);
        await backend.OpenStarted.Task.WaitAsync(ct);
        cancellation.Cancel();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => openTask.WaitAsync(ct));
        await Assert.ThrowsAsync<InvalidOperationException>(() => service.ResetAsync(ct));
        await service.ResetAsync(ct);

        Assert.Equal(BackendState.None, service.State);
        Assert.Equal(1, backend.DisposeCount);
    }

    [Fact]
    public async Task Reset_caps_wait_for_slow_cancelled_open_and_reports_fault_once()
    {
        var backend = new GatedPlaybackBackend(blockOpen: true)
        {
            IgnoreCancellation = true,
            FailDispose = true,
        };
        var service = new PlaybackService(
            new PlaybackCapabilityProbe(),
            new SequencedPlaybackBackendFactory(backend));
        using var cancellation = new CancellationTokenSource();
        CancellationToken ct = TestContext.Current.CancellationToken;

        Task<PlaybackOpenResult> openTask = service.OpenAsync(CreateSource(), cancellation.Token);
        await backend.OpenStarted.Task.WaitAsync(ct);
        cancellation.Cancel();

        Stopwatch resetWatch = Stopwatch.StartNew();
        await service.ResetAsync(CancellationToken.None).WaitAsync(TimeSpan.FromSeconds(6), ct);
        resetWatch.Stop();

        // 500 ms tolerance above the 3.5 s cap for scheduling jitter.
        Assert.True(
            resetWatch.Elapsed < TimeSpan.FromSeconds(4),
            $"ResetAsync should be capped before the slow open returns, took {resetWatch.Elapsed}.");
        Assert.Equal(0, backend.DisposeCount);

        backend.AllowOpenToComplete.TrySetResult();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => openTask.WaitAsync(ct));

        await Assert.ThrowsAsync<InvalidOperationException>(() => service.ResetAsync(ct));
        await service.ResetAsync(ct);

        Assert.Equal(1, backend.DisposeCount);
    }

    [Fact]
    public async Task Reset_after_cancelled_open_waits_for_deferred_disposal()
    {
        var backend = new GatedPlaybackBackend(blockOpen: true)
        {
            DisposeDelay = TimeSpan.FromMilliseconds(200),
        };
        var service = new PlaybackService(
            new PlaybackCapabilityProbe(),
            new SequencedPlaybackBackendFactory(backend));
        using var cancellation = new CancellationTokenSource();
        CancellationToken ct = TestContext.Current.CancellationToken;

        Task<PlaybackOpenResult> openTask = service.OpenAsync(CreateSource(), cancellation.Token);
        await backend.OpenStarted.Task.WaitAsync(ct);
        cancellation.Cancel();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => openTask.WaitAsync(ct));
        await service.ResetAsync(ct);

        Assert.Equal(1, backend.DisposeCount);
        Assert.True(backend.Disposed.Task.IsCompleted);
    }

    [Fact]
    public async Task Reset_waits_for_all_eligible_deferred_disposals_before_failing()
    {
        var firstBackend = new GatedPlaybackBackend(blockOpen: true)
        {
            FailDispose = true,
        };
        var secondDisposalStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var releaseSecondDisposal = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var secondBackend = new GatedPlaybackBackend(blockOpen: true)
        {
            DisposeStarted = secondDisposalStarted,
            DisposeRelease = releaseSecondDisposal,
        };
        var service = new PlaybackService(
            new PlaybackCapabilityProbe(),
            new SequencedPlaybackBackendFactory(firstBackend, secondBackend));
        using var firstCancellation = new CancellationTokenSource();
        using var secondCancellation = new CancellationTokenSource();
        CancellationToken ct = TestContext.Current.CancellationToken;

        Task<PlaybackOpenResult> firstOpen = service.OpenAsync(CreateSource(), firstCancellation.Token);
        await firstBackend.OpenStarted.Task.WaitAsync(ct);
        firstCancellation.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => firstOpen.WaitAsync(ct));

        Task<PlaybackOpenResult> secondOpen = service.OpenAsync(CreateSource(), secondCancellation.Token);
        await secondBackend.OpenStarted.Task.WaitAsync(ct);
        secondCancellation.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => secondOpen.WaitAsync(ct));

        Task resetTask = service.ResetAsync(ct);
        try
        {
            await secondDisposalStarted.Task.WaitAsync(ct);
            Assert.False(resetTask.IsCompleted);
        }
        finally
        {
            releaseSecondDisposal.TrySetResult();
        }

        await Assert.ThrowsAsync<InvalidOperationException>(() => resetTask);

        Assert.Equal(1, firstBackend.DisposeCount);
        Assert.Equal(1, secondBackend.DisposeCount);
        Assert.True(secondBackend.Disposed.Task.IsCompleted);
    }

    [Fact]
    public async Task Reset_does_not_wait_for_other_open_when_latest_same_backend_open_is_cancelled()
    {
        var backend = new OverlappingOpenPlaybackBackend();
        var service = new PlaybackService(new PlaybackCapabilityProbe(), backend);
        CancellationToken ct = TestContext.Current.CancellationToken;

        Task<PlaybackOpenResult> firstOpen = service.OpenAsync(CreateSource(), ct);
        await backend.OpenStartedAt(0).WaitAsync(ct);
        using var secondCancellation = new CancellationTokenSource();
        Task<PlaybackOpenResult> secondOpen = service.OpenAsync(CreateSource(), secondCancellation.Token);
        await backend.OpenStartedAt(1).WaitAsync(ct);
        secondCancellation.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => secondOpen.WaitAsync(ct));

        await service.ResetAsync(ct).WaitAsync(TimeSpan.FromSeconds(1), ct);
        Assert.Equal(0, backend.DisposeCount);

        backend.CompleteOpen(0);
        PlaybackOpenResult firstResult = await firstOpen.WaitAsync(ct);
        Assert.False(firstResult.IsBackendAvailable);
        await backend.Disposed.Task.WaitAsync(ct);
        Assert.Equal(1, backend.DisposeCount);
    }

    [Fact]
    public async Task Reset_immediately_after_cancel_propagates_deferred_disposal_failure()
    {
        var backend = new GatedPlaybackBackend(blockOpen: true)
        {
            FailDispose = true,
            DisposeDelay = TimeSpan.FromMilliseconds(200),
        };
        var service = new PlaybackService(
            new PlaybackCapabilityProbe(),
            new SequencedPlaybackBackendFactory(backend));
        using var cancellation = new CancellationTokenSource();
        CancellationToken ct = TestContext.Current.CancellationToken;

        Task<PlaybackOpenResult> openTask = service.OpenAsync(CreateSource(), cancellation.Token);
        await backend.OpenStarted.Task.WaitAsync(ct);
        cancellation.Cancel();

        await Assert.ThrowsAsync<InvalidOperationException>(() => service.ResetAsync(ct));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => openTask.WaitAsync(ct));
        Assert.Equal(1, backend.DisposeCount);
    }

    [Fact]
    public async Task Reset_during_open_traces_deferred_disposal_failure_and_disposes_once()
    {
        var backend = new GatedPlaybackBackend(blockOpen: true) { FailDispose = true };
        var service = new PlaybackService(
            new PlaybackCapabilityProbe(),
            new SequencedPlaybackBackendFactory(backend));
        var listener = new DeferredDisposalTraceListener();
        CancellationToken ct = TestContext.Current.CancellationToken;
        Trace.Listeners.Add(listener);
        try
        {
            Task<PlaybackOpenResult> openTask = service.OpenAsync(CreateSource(), ct);
            await backend.OpenStarted.Task.WaitAsync(ct);

            await service.ResetAsync(ct);
            await service.ResetAsync(ct);
            Assert.Equal(BackendState.None, service.State);
            Assert.Equal(0, backend.DisposeCount);

            backend.AllowOpenToComplete.SetResult();
            PlaybackOpenResult result = await openTask.WaitAsync(ct);
            string message = await listener.Message.Task.WaitAsync(TimeSpan.FromSeconds(10), ct);

            Assert.False(result.IsBackendAvailable);
            Assert.Contains("Superseded", result.Snapshot.WarningMessage, StringComparison.Ordinal);
            Assert.Contains("Backend disposal failed.", message, StringComparison.Ordinal);
            Assert.Equal(BackendState.None, service.State);
            Assert.Equal(1, backend.DisposeCount);
        }
        finally
        {
            backend.AllowOpenToComplete.TrySetResult();
            Trace.Listeners.Remove(listener);
        }
    }

    [Fact]
    public async Task Replacement_during_snapshot_delays_disposal_until_snapshot_finishes_and_disposes_once()
    {
        var oldBackend = new GatedPlaybackBackend(blockSnapshot: true);
        var replacementBackend = new GatedPlaybackBackend();
        var service = new PlaybackService(
            new PlaybackCapabilityProbe(),
            new SequencedPlaybackBackendFactory(oldBackend, replacementBackend));
        CancellationToken ct = TestContext.Current.CancellationToken;

        Task<PlaybackOpenResult> oldOpenTask = service.OpenAsync(CreateSource(), ct);
        await oldBackend.SnapshotStarted.Task.WaitAsync(ct);

        PlaybackOpenResult replacementResult = await service.OpenAsync(CreateSource(), ct);

        Assert.True(replacementResult.IsBackendAvailable);
        Assert.Equal(0, oldBackend.DisposeCount);
        Assert.Equal(BackendState.Ready, service.State);

        oldBackend.AllowSnapshotToComplete.SetResult();
        PlaybackOpenResult oldOpenResult = await oldOpenTask.WaitAsync(ct);
        await oldBackend.Disposed.Task.WaitAsync(ct);

        Assert.False(oldOpenResult.IsBackendAvailable);
        Assert.Contains("Superseded", oldOpenResult.Snapshot.WarningMessage, StringComparison.Ordinal);
        Assert.Equal(BackendState.Ready, service.State);
        Assert.Same(replacementBackend, await service.GetCurrentBackendAsync(ct));
        Assert.Equal(1, oldBackend.DisposeCount);
        Assert.Equal(0, replacementBackend.DisposeCount);
    }

    [Fact]
    public async Task Cancellation_during_open_allows_recovery_with_a_new_backend()
    {
        var cancelledBackend = new GatedPlaybackBackend(blockOpen: true);
        var recoveredBackend = new GatedPlaybackBackend();
        var service = new PlaybackService(
            new PlaybackCapabilityProbe(),
            new SequencedPlaybackBackendFactory(cancelledBackend, recoveredBackend));
        using var cancellation = new CancellationTokenSource();
        CancellationToken ct = TestContext.Current.CancellationToken;

        Task<PlaybackOpenResult> cancelledOpenTask = service.OpenAsync(CreateSource(), cancellation.Token);
        await cancelledBackend.OpenStarted.Task.WaitAsync(ct);
        cancellation.Cancel();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            async () => await cancelledOpenTask.WaitAsync(ct));
        Assert.Equal(BackendState.None, service.State);
        Assert.Null(await service.GetCurrentBackendAsync(ct));
        PlaybackOpenResult recoveredResult = await service.OpenAsync(CreateSource(), ct);
        await cancelledBackend.Disposed.Task.WaitAsync(ct);

        Assert.True(recoveredResult.IsBackendAvailable);
        Assert.Equal(BackendState.Ready, service.State);
        Assert.Same(recoveredBackend, await service.GetCurrentBackendAsync(ct));
        Assert.Equal(1, cancelledBackend.DisposeCount);
    }

    [Fact]
    public async Task Cancellation_during_snapshot_allows_recovery_with_a_new_backend()
    {
        var cancelledBackend = new GatedPlaybackBackend(blockSnapshot: true);
        var recoveredBackend = new GatedPlaybackBackend();
        var service = new PlaybackService(
            new PlaybackCapabilityProbe(),
            new SequencedPlaybackBackendFactory(cancelledBackend, recoveredBackend));
        using var cancellation = new CancellationTokenSource();
        CancellationToken ct = TestContext.Current.CancellationToken;

        Task<PlaybackOpenResult> cancelledOpenTask = service.OpenAsync(CreateSource(), cancellation.Token);
        await cancelledBackend.SnapshotStarted.Task.WaitAsync(ct);
        cancellation.Cancel();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            async () => await cancelledOpenTask.WaitAsync(ct));
        Assert.Equal(BackendState.None, service.State);
        Assert.Null(await service.GetCurrentBackendAsync(ct));
        PlaybackOpenResult recoveredResult = await service.OpenAsync(CreateSource(), ct);
        await cancelledBackend.Disposed.Task.WaitAsync(ct);

        Assert.True(recoveredResult.IsBackendAvailable);
        Assert.Equal(BackendState.Ready, service.State);
        Assert.Same(recoveredBackend, await service.GetCurrentBackendAsync(ct));
        Assert.Equal(1, cancelledBackend.DisposeCount);
    }

    [Fact]
    public async Task Cancellation_of_superseded_open_does_not_disturb_replacement()
    {
        var supersededBackend = new GatedPlaybackBackend(blockOpen: true);
        var replacementBackend = new GatedPlaybackBackend();
        var service = new PlaybackService(
            new PlaybackCapabilityProbe(),
            new SequencedPlaybackBackendFactory(supersededBackend, replacementBackend));
        using var cancellation = new CancellationTokenSource();
        CancellationToken ct = TestContext.Current.CancellationToken;

        Task<PlaybackOpenResult> supersededOpenTask = service.OpenAsync(CreateSource(), cancellation.Token);
        await supersededBackend.OpenStarted.Task.WaitAsync(ct);

        PlaybackOpenResult replacementResult = await service.OpenAsync(CreateSource(), ct);
        Assert.Equal(0, supersededBackend.DisposeCount);
        cancellation.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            async () => await supersededOpenTask.WaitAsync(ct));
        await supersededBackend.Disposed.Task.WaitAsync(ct);

        Assert.True(replacementResult.IsBackendAvailable);
        Assert.Equal(BackendState.Ready, service.State);
        Assert.Same(replacementBackend, await service.GetCurrentBackendAsync(ct));
        Assert.Equal(1, supersededBackend.DisposeCount);
        Assert.Equal(0, replacementBackend.DisposeCount);
    }

    [Fact]
    public void WaveformMapping_converts_time_and_pixels_consistently()
    {
        float x = WaveformMapping.TimeToPixel(5.0, 10.0, 200f);
        double seconds = WaveformMapping.PixelToTime(x, 10.0, 200f);

        Assert.Equal(100f, x, 3);
        Assert.Equal(5.0, seconds, 3);
    }

    private static MediaSourceDescriptor CreateSource() =>
        new(
            Path.Join("virtual-media", "sample.mp4"),
            new MediaProbeSnapshot(
                "mp4",
                "MP4",
                5.0,
                2048,
                [new MediaAudioStream(0, "aac", 2, 44100, 5.0)],
                [new MediaVideoStream(1, "h264", 1280, 720, 24.0, 5.0)]));

    private sealed class DeferredDisposalTraceListener : TraceListener
    {
        public TaskCompletionSource<string> Message { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public override void Write(string? message) { }

        public override void WriteLine(string? message)
        {
            if (message?.Contains("Deferred playback backend disposal failed:", StringComparison.Ordinal) == true)
            {
                Message.TrySetResult(message);
            }
        }
    }
}

/// <summary>
/// A stub probe that always returns libmpv as the preferred backend,
/// simulating the Avalonia shell's AvaloniaPlaybackCapabilityProbe behavior.
/// </summary>
internal sealed class LibMpvPlaybackCapabilityProbeStub : PlaybackCapabilityProbe
{
    public override PlaybackCapabilityAssessment Assess(MediaSourceDescriptor source)
    {
        PlaybackCapabilityAssessment baseAssessment = base.Assess(source);
        return baseAssessment with { PreferredBackend = PlaybackBackendKind.LibMpv };
    }
}

internal sealed class RecordingFrameSink : IPlaybackFrameSink
{
    public VideoFrameDescriptor? LastFormat { get; private set; }

    public VideoFrame? LastFrame { get; private set; }

    public bool WasCleared { get; private set; }

    public void OnVideoFormatChanged(VideoFrameDescriptor format) => LastFormat = format;

    public void OnVideoFrameArrived(VideoFrame frame) => LastFrame = frame;

    public void OnVideoSurfaceCleared() => WasCleared = true;
}

internal sealed class BlockingOpenPlaybackBackend : IPlaybackBackend
{
    private bool openCompleted;

    public TaskCompletionSource OpenStarted { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

    public TaskCompletionSource OpenCanComplete { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

    public bool PlayWasCalled { get; private set; }

    public bool PlayCalledBeforeOpenCompleted { get; private set; }

    public async Task OpenAsync(MediaSourceDescriptor source, CancellationToken ct)
    {
        OpenStarted.SetResult();
        await OpenCanComplete.Task.WaitAsync(ct).ConfigureAwait(false);
        openCompleted = true;
    }

    public Task PlayAsync(CancellationToken ct)
    {
        PlayWasCalled = true;
        PlayCalledBeforeOpenCompleted = !openCompleted;
        return Task.CompletedTask;
    }

    public Task PauseAsync(CancellationToken ct) => Task.CompletedTask;

    public Task SeekAsync(TimeSpan position, CancellationToken ct) => Task.CompletedTask;

    public Task<PlaybackSnapshot> GetSnapshotAsync(CancellationToken ct) =>
        Task.FromResult(PlaybackSnapshot.Empty with
        {
            IsLoaded = openCompleted,
            Duration = TimeSpan.FromSeconds(5)
        });
}

internal sealed class SequencedPlaybackBackendFactory(params IPlaybackBackend[] backends) : IPlaybackBackendFactory
{
    private readonly Queue<IPlaybackBackend> remainingBackends = new(backends);

    public IPlaybackBackend? Create(PlaybackBackendKind backendKind) => remainingBackends.Dequeue();
}

internal sealed class GatedPlaybackBackend(bool blockOpen = false, bool blockSnapshot = false, bool failSnapshot = false) : IPlaybackBackend, IDisposable
{
    private int disposeCount;

    public TaskCompletionSource OpenStarted { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

    public TaskCompletionSource SnapshotStarted { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

    public TaskCompletionSource AllowOpenToComplete { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

    public TaskCompletionSource AllowSnapshotToComplete { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

    public TaskCompletionSource Disposed { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

    public int DisposeCount => Volatile.Read(ref disposeCount);

    public bool FailDispose { get; init; }

    public bool IgnoreCancellation { get; init; }

    public TimeSpan DisposeDelay { get; init; }

    public TaskCompletionSource? DisposeStarted { get; init; }

    public TaskCompletionSource? DisposeRelease { get; init; }

    public async Task OpenAsync(MediaSourceDescriptor source, CancellationToken ct)
    {
        OpenStarted.TrySetResult();
        if (blockOpen)
        {
            if (IgnoreCancellation)
            {
                await AllowOpenToComplete.Task.ConfigureAwait(false);
                ct.ThrowIfCancellationRequested();
            }
            else
            {
                await AllowOpenToComplete.Task.WaitAsync(ct).ConfigureAwait(false);
            }
        }
    }

    public Task PlayAsync(CancellationToken ct) => Task.CompletedTask;

    public Task PauseAsync(CancellationToken ct) => Task.CompletedTask;

    public Task SeekAsync(TimeSpan position, CancellationToken ct) => Task.CompletedTask;

    public async Task<PlaybackSnapshot> GetSnapshotAsync(CancellationToken ct)
    {
        SnapshotStarted.TrySetResult();
        if (blockSnapshot)
        {
            await AllowSnapshotToComplete.Task.WaitAsync(ct).ConfigureAwait(false);
        }

        if (failSnapshot)
        {
            throw new InvalidOperationException("Snapshot failed.");
        }

        return PlaybackSnapshot.Empty with
        {
            IsLoaded = true,
            Duration = TimeSpan.FromSeconds(5)
        };
    }

    public void Dispose()
    {
        Interlocked.Increment(ref disposeCount);
        DisposeStarted?.TrySetResult();
        DisposeRelease?.Task.GetAwaiter().GetResult();
        if (DisposeDelay > TimeSpan.Zero)
            Thread.Sleep(DisposeDelay);
        Disposed.TrySetResult();
        if (FailDispose)
            throw new InvalidOperationException("Backend disposal failed.");
    }
}

internal sealed class OverlappingOpenPlaybackBackend : IPlaybackBackend, IPlaybackBackendFactory, IDisposable
{
    private readonly TaskCompletionSource[] openStarted =
    [
        new(TaskCreationOptions.RunContinuationsAsynchronously),
        new(TaskCreationOptions.RunContinuationsAsynchronously),
    ];

    private readonly TaskCompletionSource[] allowOpen =
    [
        new(TaskCreationOptions.RunContinuationsAsynchronously),
        new(TaskCreationOptions.RunContinuationsAsynchronously),
    ];

    private int openIndex;
    private int disposeCount;

    public TaskCompletionSource Disposed { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

    public int DisposeCount => Volatile.Read(ref disposeCount);

    public IPlaybackBackend Create(PlaybackBackendKind kind) => this;

    public Task OpenStartedAt(int index) => openStarted[index].Task;

    public void CompleteOpen(int index) => allowOpen[index].TrySetResult();

    public async Task OpenAsync(MediaSourceDescriptor source, CancellationToken ct)
    {
        int index = Interlocked.Increment(ref openIndex) - 1;
        openStarted[index].TrySetResult();
        await allowOpen[index].Task.WaitAsync(ct).ConfigureAwait(false);
    }

    public Task PlayAsync(CancellationToken ct) => Task.CompletedTask;

    public Task PauseAsync(CancellationToken ct) => Task.CompletedTask;

    public Task SeekAsync(TimeSpan position, CancellationToken ct) => Task.CompletedTask;

    public Task<PlaybackSnapshot> GetSnapshotAsync(CancellationToken ct) =>
        Task.FromResult(PlaybackSnapshot.Empty with { IsLoaded = true });

    public void Dispose()
    {
        Interlocked.Increment(ref disposeCount);
        Disposed.TrySetResult();
    }
}
