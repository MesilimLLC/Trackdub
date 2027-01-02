using System.Collections.Immutable;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Trackdub.Application.SemanticPrompts;
using Trackdub.Application.Transcripts;
using Trackdub.Application.VisualTracking;
using Trackdub.Contracts;
using Trackdub.Contracts.SemanticPrompts;
using Trackdub.Contracts.Transcripts;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain;
using Trackdub.Domain.VisualTracking;
using Trackdub.Sdk.Composition;
using Trackdub.TestDoubles;

namespace Trackdub.Sdk.Tests;

public sealed class MaskPreparationTests : IDisposable
{
    private readonly string tempDir = Directory.CreateTempSubdirectory("trackdub-maskprep-").FullName;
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
            catch (IOException ex)
            {
                System.Diagnostics.Trace.TraceWarning($"Failed to delete test temp directory '{tempDir}': {ex.Message}");
            }
        }
    }

    [Fact]
    public async Task PrepareExportsMissingShotsInOnePassAndPublishesReviewedMasksSequentially()
    {
        var token = TestContext.Current.CancellationToken;
        var frameDecoder = new FakeExactFrameDecoder(timeline);
        using var factory = CreateFactory(services =>
        {
            services.Replace(ServiceDescriptor.Singleton<IRegionalSourceAudioProbe>(new FakeAudioProbe(audio48)));
            services.Replace(ServiceDescriptor.Singleton<IExactSourceFrameDecoder>(frameDecoder));
        });

        string projectDir = Path.Join(tempDir, "proj.trackdub");
        Directory.CreateDirectory(projectDir);
        string mediaPath = Path.Join(tempDir, "video.mp4");
        await File.WriteAllBytesAsync(mediaPath, [1, 2, 3, 4], token);

        await using var session = factory.CreateSession(projectDir);
        var state = await session.Workspace.CreateMediaSpineAsync(
            new CreateTranscriptProjectRequest("sample", mediaPath), token);
        var media = state.ProjectState.MediaAsset!;
        var source = new VisualSourceKey(media.ProjectId, media.Id, media.FingerprintSha256,
            0, 1, 1000, 0, 4000, 64, 64, 0, 1, 1, "test");
        var speaker = await session.Services.GetRequiredService<ISpeakerRepository>()
            .CreateSpeakerAsync(media.ProjectId, token);

        var shotA = new VisualShot(Guid.NewGuid(), new(0, 1000));
        var shotB = new VisualShot(Guid.NewGuid(), new(1000, 2000));
        var trackA = new VisualTrack(Guid.NewGuid(), shotA.Id, "face", "test",
            [new(120, .1, .1, .2, .2, .9)]);
        var trackB = new VisualTrack(Guid.NewGuid(), shotB.Id, "face", "test",
            [new(1120, .1, .1, .2, .2, .9)]);

        var map = new VisualMap(source, [shotA, shotB], [trackA, trackB],
            [new(speaker.Id, trackA.Id, shotA.Range, BindingStatus.Confirmed),
             new(speaker.Id, trackB.Id, shotB.Range, BindingStatus.Confirmed)],
            [new(speaker.Id, trackA.Id, shotA.Range, ActivityStatus.Visible),
             new(speaker.Id, trackB.Id, shotB.Range, ActivityStatus.Visible)]);
        var rev0 = await session.VisualMaps.PublishAsync(map, null, token);

        var request = new MultiShotRegionalSeparationRequest(
            rev0.Id, speaker.Id,
            [new(shotA.Id, trackA.Id, new(0, 500), 120),
             new(shotB.Id, trackB.Id, new(1000, 1500), 1120)],
            AudioTrim: RegionalAudioTrimMode.Exact);

        var prep = await session.PrepareMultiShotMasksAsync(request, token);

        // Exactly one export pass for both missing shots, and project lock is released before return.
        Assert.Equal(1, frameDecoder.ExportCalls);
        Assert.Equal(2, prep.Shots.Length);
        Assert.All(prep.Shots, shot => Assert.Equal(MultiShotMaskStatus.NeedsGeneration, shot.Status));
        using (var lockCheck = ProjectLock.Acquire(projectDir))
        {
            Assert.NotNull(lockCheck);
        }

        // Publish shot A, then publish shot B against the new revision without re-exporting.
        string modelHash = new string('b', 64);
        string producer = "sam3-tracker-v1";
        var (cellsA, reviewA) = CreateReviewedMasks(prep.Shots[0], producer, modelHash);
        var rev1 = await session.PublishPreparedMasksAsync(
            prep, shotA.Id, rev0.Id, cellsA, producer, modelHash, reviewA, token);
        Assert.Equal(rev0.Id, rev1.ParentId);

        var (cellsB, reviewB) = CreateReviewedMasks(prep.Shots[1], producer, modelHash);
        var rev2 = await session.PublishPreparedMasksAsync(
            prep, shotB.Id, rev1.Id, cellsB, producer, modelHash, reviewB, token);
        Assert.Equal(rev1.Id, rev2.ParentId);
    }

    [Fact]
    public async Task PublishRejectsPostReviewMaskMutationAndRecipeMismatch()
    {
        var token = TestContext.Current.CancellationToken;
        var frameDecoder = new FakeExactFrameDecoder(timeline);
        using var factory = CreateFactory(services =>
        {
            services.Replace(ServiceDescriptor.Singleton<IRegionalSourceAudioProbe>(new FakeAudioProbe(audio48)));
            services.Replace(ServiceDescriptor.Singleton<IExactSourceFrameDecoder>(frameDecoder));
        });

        string projectDir = Path.Join(tempDir, "mutated.trackdub");
        Directory.CreateDirectory(projectDir);
        string mediaPath = Path.Join(tempDir, "video2.mp4");
        await File.WriteAllBytesAsync(mediaPath, [5, 6, 7, 8], token);

        await using var session = factory.CreateSession(projectDir);
        var state = await session.Workspace.CreateMediaSpineAsync(
            new CreateTranscriptProjectRequest("sample", mediaPath), token);
        var media = state.ProjectState.MediaAsset!;
        var source = new VisualSourceKey(media.ProjectId, media.Id, media.FingerprintSha256,
            0, 1, 1000, 0, 4000, 64, 64, 0, 1, 1, "test");
        var speaker = await session.Services.GetRequiredService<ISpeakerRepository>()
            .CreateSpeakerAsync(media.ProjectId, token);

        var shot = new VisualShot(Guid.NewGuid(), new(0, 1000));
        var track = new VisualTrack(Guid.NewGuid(), shot.Id, "face", "test",
            [new(120, .1, .1, .2, .2, .9)]);
        var map = new VisualMap(source, [shot], [track],
            [new(speaker.Id, track.Id, shot.Range, BindingStatus.Confirmed)],
            [new(speaker.Id, track.Id, shot.Range, ActivityStatus.Visible)]);
        var rev0 = await session.VisualMaps.PublishAsync(map, null, token);

        var request = new MultiShotRegionalSeparationRequest(
            rev0.Id, speaker.Id, [new(shot.Id, track.Id, new(0, 500), 120)],
            AudioTrim: RegionalAudioTrimMode.Exact);
        var prep = await session.PrepareMultiShotMasksAsync(request, token);

        string modelHash = new string('c', 64);
        string producer = "sam3-tracker-v1";
        var (cells, review) = CreateReviewedMasks(prep.Shots[0], producer, modelHash);

        // Mutate a mask tensor file after operator review while keeping SourcePts identical.
        byte[] mutated = await File.ReadAllBytesAsync(cells[0].Path!, token);
        mutated[0] ^= 0xFF;
        await File.WriteAllBytesAsync(cells[0].Path!, mutated, token);

        var ex = await Assert.ThrowsAsync<InvalidDataException>(() =>
            session.PublishPreparedMasksAsync(prep, shot.Id, rev0.Id, cells, producer, modelHash, review, token));
        Assert.Contains("MaskChangedAfterReview", ex.Message, StringComparison.Ordinal);

        // Wrong model hash vs tracker recipe must also fail.
        var (freshCells, freshReview) = CreateReviewedMasks(prep.Shots[0], producer, modelHash);
        await Assert.ThrowsAsync<InvalidDataException>(() =>
            session.PublishPreparedMasksAsync(prep, shot.Id, rev0.Id, freshCells, producer, new string('f', 64), freshReview, token));

        // Unaccepted review must fail before acquiring lock or publishing.
        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            session.PublishPreparedMasksAsync(prep, shot.Id, rev0.Id, freshCells, producer, modelHash,
                freshReview with { Accepted = false }, token));

        // Stale preparation (different/unrelated preparation revision ID) must fail with StalePreparation.
        var stalePrep = prep with { RevisionId = Guid.NewGuid() };
        var staleEx = await Assert.ThrowsAsync<InvalidOperationException>(() =>
            session.PublishPreparedMasksAsync(stalePrep, shot.Id, rev0.Id, freshCells, producer, modelHash, freshReview, token));
        Assert.Contains("StalePreparation", staleEx.Message, StringComparison.Ordinal);
    }

    private (VisualConditioningFramePublication[] Cells, MaskReviewEvidence Review) CreateReviewedMasks(
        PreparedShotMasks shot, string producerVersion, string modelSha256)
    {
        var profile = VisualConditioningFrameProfile.ForKind(VisualConditioningKind.SegmentationMasks);
        var cells = new VisualConditioningFramePublication[shot.Frames.Length];
        var digests = ImmutableArray.CreateBuilder<ReviewedMaskDigest>(shot.Frames.Length);
        var ptsList = ImmutableArray.CreateBuilder<long>(shot.Frames.Length);
        var tsList = new double[shot.Frames.Length];

        for (int i = 0; i < shot.Frames.Length; i++)
        {
            var frame = shot.Frames[i];
            byte[] tensor = new byte[profile.Bytes];
            string path = Path.Join(tempDir, $"mask-{shot.ShotId:N}-{i}-{Guid.NewGuid():N}.f32");
            File.WriteAllBytes(path, tensor);
            string hash = Convert.ToHexString(SHA256.HashData(tensor)).ToLowerInvariant();
            cells[i] = new(frame.SourcePts, path, hash, null);
            digests.Add(new(frame.SourcePts, hash, tensor.Length));
            ptsList.Add(frame.SourcePts);
            tsList[i] = frame.TimestampSeconds;
        }

        string recipeJson = JsonSerializer.Serialize(new
        {
            producerVersion,
            modelSha256,
            workerContract = "sam3-worker-v1",
            maskRecipe = profile.Recipe,
            sourcePts = ptsList.ToArray(),
            timestamps = tsList,
        });
        string recipeHash = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(recipeJson))).ToLowerInvariant();
        var review = new MaskReviewEvidence(
            "operator",
            DateTimeOffset.UtcNow.AddSeconds(1),
            ptsList.ToImmutable(),
            digests.ToImmutable(),
            recipeJson,
            recipeHash,
            Accepted: true);
        return (cells, review);
    }

    private TrackdubSessionFactory CreateFactory(Action<IServiceCollection> configure)
    {
        var options = new TrackdubOptions
        {
            ServiceConfigurator = services =>
            {
                services.Replace(ServiceDescriptor.Singleton<IMediaProbe, FakeMediaProbe>());
                configure(services);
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
        public int ExportCalls { get; private set; }

        public Task<SourceRgbaFrame> DecodeFrameAsync(string sourcePath, VisualSourceKey source, long framePts, CancellationToken ct) =>
            throw new NotSupportedException();

        public Task<IExactSourceFrameSession> OpenSessionAsync(string sourcePath, VisualSourceKey source, CancellationToken ct) =>
            Task.FromResult<IExactSourceFrameSession>(new Session(this, timeline));

        private sealed class Session(FakeExactFrameDecoder owner, long[] timeline) : IExactSourceFrameSession
        {
            public Task<IReadOnlyList<long>> EnumerateFramePtsAsync(CancellationToken ct) =>
                Task.FromResult<IReadOnlyList<long>>(timeline);

            public IAsyncEnumerable<SourceRgbaFrame> DecodeFramesAsync(IReadOnlyList<long> framePts, CancellationToken ct) =>
                throw new NotSupportedException();

            public Task<IReadOnlyList<ExactSourceFrameFile>> ExportFramesAsync(
                IReadOnlyList<long> framePts, string destinationDirectory, CancellationToken ct)
            {
                owner.ExportCalls++;
                var files = new List<ExactSourceFrameFile>(framePts.Count);
                foreach (long pts in framePts)
                {
                    string path = Path.Join(destinationDirectory, $"frame-{pts}.png");
                    byte[] png = Encoding.UTF8.GetBytes($"fake-png-{pts}");
                    File.WriteAllBytes(path, png);
                    string hash = Convert.ToHexString(SHA256.HashData(png)).ToLowerInvariant();
                    files.Add(new(pts, path, hash, 64, 64));
                }
                return Task.FromResult<IReadOnlyList<ExactSourceFrameFile>>(files);
            }

            public Task CompleteAsync(CancellationToken ct) => Task.CompletedTask;
            public ValueTask DisposeAsync() => ValueTask.CompletedTask;
        }
    }
}
