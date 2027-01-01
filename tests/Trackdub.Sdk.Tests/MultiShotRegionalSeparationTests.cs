using System.Collections.Immutable;
using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Trackdub.Application.Transcripts;
using Trackdub.Contracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.SemanticPrompts;
using Trackdub.Contracts.Transcripts;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain;
using Trackdub.Domain.VisualTracking;
using Trackdub.Sdk.Composition;
using Trackdub.TestDoubles;

namespace Trackdub.Sdk.Tests;

public sealed class MultiShotRegionalSeparationTests : IDisposable
{
    private readonly string tempDir = Directory.CreateTempSubdirectory("trackdub-multishot-").FullName;
    private readonly long[] timeline = Enumerable.Range(0, 80).Select(i => i * 40L).ToArray();
    private readonly RegionalSourceAudioFormat audio48 = new(1, 48000, 2, 0, 1, 48000, 192_000);

    public void Dispose()
    {
        Microsoft.Data.Sqlite.SqliteConnection.ClearAllPools();
        if (Directory.Exists(tempDir))
        {
            try
            {
                Directory.Delete(tempDir, recursive: true);
            }
            catch (IOException)
            {
            }
        }
    }

    [Fact]
    public async Task ValidatesAllTargetsUpfrontBeforeExecutingAnyChild()
    {
        var token = TestContext.Current.CancellationToken;
        using var factory = CreateFactory();
        var (session, rev, speakerId, shotA, trackA, shotB, trackB) =
            await CreateTwoShotProjectAsync(factory, includeMasksForShotB: false, token);
        await using var _ = session;

        int childCalls = 0;
        var request = new MultiShotRegionalSeparationRequest(
            rev.Id, speakerId,
            [new(shotA.Id, trackA.Id, new(0, 500), 120),
             new(shotB.Id, trackB.Id, new(1000, 1500), 1120)],
            AudioTrim: RegionalAudioTrimMode.Exact);

        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            session.SeparateReviewedShotsCoreAsync(request,
                (req, held, fmt, pts, prog, ct) =>
                {
                    childCalls++;
                    throw new Exception("Should not execute child when shot B lacks masks.");
                },
                progress: null, token));

        Assert.Equal(0, childCalls);
    }

    [Fact]
    public async Task ExecutesSequentiallyUnderSingleBatchLockAndWritesOrderedParentReceipt()
    {
        var token = TestContext.Current.CancellationToken;
        using var factory = CreateFactory();
        var (session, rev, speakerId, shotA, trackA, shotB, trackB) =
            await CreateTwoShotProjectAsync(factory, includeMasksForShotB: true, token);
        await using var _ = session;

        int inFlight = 0, maxInFlight = 0;
        var observedTracks = new List<Guid>();
        var request = new MultiShotRegionalSeparationRequest(
            rev.Id, speakerId,
            [new(shotA.Id, trackA.Id, new(0, 500), 120),
             new(shotB.Id, trackB.Id, new(1000, 1500), 1120)],
            AudioTrim: RegionalAudioTrimMode.Exact);

        var result = await session.SeparateReviewedShotsCoreAsync(request,
            async (req, held, fmt, pts, prog, ct) =>
            {
                int current = Interlocked.Increment(ref inFlight);
                maxInFlight = Math.Max(maxInFlight, current);
                // Re-acquiring ProjectLock inside the child must fail, proving the batch owns it.
                Assert.Throws<ProjectLockedException>(() => ProjectLock.Acquire(session.ProjectRootPath));
                Assert.Equal(VisualFrameGridAnchor.InferenceRange, req.ConditioningGrid);
                observedTracks.Add(req.TrackId);
                await Task.Delay(10, ct);
                Interlocked.Decrement(ref inFlight);
                return FakeChildResult(req, rev.Map.Source, fmt);
            },
            progress: null, token);

        Assert.Equal(1, maxInFlight);
        Assert.Equal([trackA.Id, trackB.Id], observedTracks);
        Assert.Equal(2, result.Segments.Length);
        Assert.True(File.Exists(Path.Join(result.OutputDirectory, "receipt.json")));
        Assert.Empty(Directory.GetFiles(result.OutputDirectory, "*.wav"));

        // Outer batch lock must be released after completion.
        using var postLock = ProjectLock.Acquire(session.ProjectRootPath);
        Assert.NotNull(postLock);
    }

    [Fact]
    public async Task FailureOnSecondShotWritesFailureReceiptPreservingPrefixAndReleasesLock()
    {
        var token = TestContext.Current.CancellationToken;
        using var factory = CreateFactory();
        var (session, rev, speakerId, shotA, trackA, shotB, trackB) =
            await CreateTwoShotProjectAsync(factory, includeMasksForShotB: true, token);
        await using var _ = session;

        var request = new MultiShotRegionalSeparationRequest(
            rev.Id, speakerId,
            [new(shotA.Id, trackA.Id, new(0, 500), 120),
             new(shotB.Id, trackB.Id, new(1000, 1500), 1120)],
            AudioTrim: RegionalAudioTrimMode.Exact);

        int calls = 0;
        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            session.SeparateReviewedShotsCoreAsync(request,
                (req, held, fmt, pts, prog, ct) =>
                {
                    if (++calls == 2)
                    {
                        throw new InvalidOperationException("Simulated shot B failure.");
                    }
                    return Task.FromResult(FakeChildResult(req, rev.Map.Source, fmt));
                },
                progress: null, token));

        string multishotRoot = Path.Join(session.ProjectRootPath, "artifacts", "multishot-separation");
        string receiptPath = Directory.GetFiles(multishotRoot, "receipt.json", SearchOption.AllDirectories).Single();
        using var doc = JsonDocument.Parse(await File.ReadAllTextAsync(receiptPath, token));
        Assert.Equal("Failed", doc.RootElement.GetProperty("Status").GetString());
        Assert.Equal(shotB.Id.ToString("D"), doc.RootElement.GetProperty("FailedShotId").GetString());
        Assert.Equal(1, doc.RootElement.GetProperty("Segments").GetArrayLength());

        using var postLock = ProjectLock.Acquire(session.ProjectRootPath);
        Assert.NotNull(postLock);
    }

    private async Task<(TrackdubSession Session, VisualMapRevision Revision, Guid SpeakerId,
        VisualShot ShotA, VisualTrack TrackA, VisualShot ShotB, VisualTrack TrackB)>
        CreateTwoShotProjectAsync(TrackdubSessionFactory factory, bool includeMasksForShotB, CancellationToken token)
    {
        string projectDir = Path.Join(tempDir, $"proj-{Guid.NewGuid():N}.trackdub");
        Directory.CreateDirectory(projectDir);
        string mediaPath = Path.Join(tempDir, $"video-{Guid.NewGuid():N}.mp4");
        await File.WriteAllBytesAsync(mediaPath, [9, 8, 7, 6], token);

        var session = factory.CreateSession(projectDir);
        var state = await session.Workspace.CreateMediaSpineAsync(
            new CreateTranscriptProjectRequest("sample", mediaPath), token);
        var media = state.ProjectState.MediaAsset!;
        var source = new VisualSourceKey(media.ProjectId, media.Id, media.FingerprintSha256,
            0, 1, 1000, 0, 4000, 64, 64, 0, 1, 1, "test");
        var speaker = await session.Services.GetRequiredService<ISpeakerRepository>()
            .CreateSpeakerAsync(media.ProjectId, token);

        var shotA = new VisualShot(Guid.NewGuid(), new(0, 1000));
        var shotB = new VisualShot(Guid.NewGuid(), new(1000, 2000));
        var trackA = new VisualTrack(Guid.NewGuid(), shotA.Id, "face", "test", [new(120, .1, .1, .2, .2, .9)]);
        var trackB = new VisualTrack(Guid.NewGuid(), shotB.Id, "face", "test", [new(1120, .1, .1, .2, .2, .9)]);

        var profile = VisualConditioningFrameProfile.ForKind(VisualConditioningKind.SegmentationMasks);
        var store = session.Services.GetRequiredService<IVisualConditioningArtifactStore>();
        var artifacts = ImmutableArray.CreateBuilder<VisualConditioningArtifact>();
        await AddInferenceMasksAsync(store, source, shotA, trackA.Id, new(0, 500), profile, artifacts, token);
        if (includeMasksForShotB)
        {
            await AddInferenceMasksAsync(store, source, shotB, trackB.Id, new(1000, 1500), profile, artifacts, token);
        }

        var map = new VisualMap(source, [shotA, shotB], [trackA, trackB],
            [new(speaker.Id, trackA.Id, shotA.Range, BindingStatus.Confirmed),
             new(speaker.Id, trackB.Id, shotB.Range, BindingStatus.Confirmed)],
            [new(speaker.Id, trackA.Id, shotA.Range, ActivityStatus.Visible),
             new(speaker.Id, trackB.Id, shotB.Range, ActivityStatus.Visible)])
        {
            ConditioningArtifacts = artifacts.ToImmutable(),
        };
        var rev = await session.VisualMaps.PublishAsync(map, null, token);
        return (session, rev, speaker.Id, shotA, trackA, shotB, trackB);
    }

    private async Task AddInferenceMasksAsync(
        IVisualConditioningArtifactStore store, VisualSourceKey source, VisualShot shot, Guid trackId,
        VisualInterval range, VisualConditioningFrameProfile profile,
        ImmutableArray<VisualConditioningArtifact>.Builder artifacts, CancellationToken token)
    {
        var plan = VisualFrameGridPlan.BuildInference(source, shot, range, 4, 125, timeline);
        byte[] pixels = new byte[profile.Bytes];
        string sha256 = Convert.ToHexString(SHA256.HashData(pixels)).ToLowerInvariant();
        foreach (var cell in plan.Cells)
        {
            string producer = string.Create(CultureInfo.InvariantCulture,
                $"sam3-v1;source-pts-sha256={plan.OriginalPtsSha256};frame-pts={cell.SourcePts!.Value};inference-timestamp={cell.TimestampSeconds!.Value:R}");
            var artifact = new VisualConditioningArtifact(VisualConditioningKind.SegmentationMasks, trackId, null,
                cell.TargetRange, sha256, profile.Bytes, producer, profile.Recipe, new string('e', 64));
            await using var stream = new MemoryStream(pixels);
            await store.PublishAsync(artifact, stream, token);
            artifacts.Add(artifact);
        }
    }

    private static RegionalSeparationResult FakeChildResult(
        RegionalSeparationRequest req, VisualSourceKey source, RegionalSourceAudioFormat fmt)
    {
        var audio = new RegionalSourceAudioReceipt(1, 48000, 2, 0, 24000, 0, 24000, 1.0, new string('1', 64));
        var trim = new RegionalAudioTrimReceipt(req.RequestedSourceRange ?? req.Region, req.Region,
            RegionalAudioTrim.EdgeExact, RegionalAudioTrim.EdgeExact, 0, 0, 0, 24000,
            req.MaximumAudioTrimMilliseconds, new(0, 1), fmt, null, audio);
        var runtime = new StageRuntimeExecutionSummary(
            "Cpu", "Cpu", "tonythethompson/sam-audio-small-tv-onnx", "sam-audio-small-tv-onnx");
        return new RegionalSeparationResult(
            "fake-child-dir", req, source, new string('2', 64), new string('3', 64), [],
            new(source.Sha256, req.FramePts, new string('4', 64), req.Region, new string('5', 64), 8000, 1.0),
            audio, "speech", null, null, ["generic-fallback"], new string('6', 64), runtime,
            new Dictionary<string, string>(), new("input.wav", audio.Sha256),
            new("target.wav", new string('7', 64)), new("native-residual.wav", new string('8', 64)),
            TimeSpan.FromMilliseconds(5), trim);
    }

    private TrackdubSessionFactory CreateFactory()
    {
        var options = new TrackdubOptions
        {
            ServiceConfigurator = services =>
            {
                services.Replace(ServiceDescriptor.Singleton<IMediaProbe, FakeMediaProbe>());
                services.Replace(ServiceDescriptor.Singleton<IRegionalSourceAudioProbe>(new FakeAudioProbe(audio48)));
                services.Replace(ServiceDescriptor.Singleton<IExactSourceFrameDecoder>(new FakeExactFrameDecoder(timeline)));
            },
        };
        var services = new ServiceCollection();
        services.AddHeadlessTrackdub(options);
        return new TrackdubSessionFactory(services.BuildServiceProvider());
    }

    private sealed class FakeAudioProbe(RegionalSourceAudioFormat format) : IRegionalSourceAudioProbe
    {
        public Task<RegionalSourceAudioFormat> ProbeAsync(string sourcePath, VisualSourceKey source, CancellationToken ct) =>
            Task.FromResult(format);
    }

    private sealed class FakeExactFrameDecoder(long[] timeline) : IExactSourceFrameDecoder
    {
        public Task<SourceRgbaFrame> DecodeFrameAsync(string sourcePath, VisualSourceKey source, long framePts, CancellationToken ct) =>
            throw new NotSupportedException();

        public Task<IExactSourceFrameSession> OpenSessionAsync(string sourcePath, VisualSourceKey source, CancellationToken ct) =>
            Task.FromResult<IExactSourceFrameSession>(new Session(timeline));

        private sealed class Session(long[] timeline) : IExactSourceFrameSession
        {
            public Task<IReadOnlyList<long>> EnumerateFramePtsAsync(CancellationToken ct) =>
                Task.FromResult<IReadOnlyList<long>>(timeline);
            public IAsyncEnumerable<SourceRgbaFrame> DecodeFramesAsync(IReadOnlyList<long> framePts, CancellationToken ct) =>
                throw new NotSupportedException();
            public Task<IReadOnlyList<ExactSourceFrameFile>> ExportFramesAsync(
                IReadOnlyList<long> framePts, string destinationDirectory, CancellationToken ct) =>
                throw new NotSupportedException();
            public Task CompleteAsync(CancellationToken ct) => Task.CompletedTask;
            public ValueTask DisposeAsync() => ValueTask.CompletedTask;
        }
    }
}
