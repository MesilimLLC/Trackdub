using System.Buffers.Binary;
using System.Security.Cryptography;
using Trackdub.Application.VisualTracking;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.VisualTracking;
using Trackdub.Infrastructure.FileSystem;

namespace Trackdub.Infrastructure.Tests;

public sealed class VisualConditioningFrameStagerTests : IDisposable
{
    private readonly string root = Path.Join(Path.GetTempPath(), "Trackdub.FrameStagerTests", Guid.NewGuid().ToString("N"));
    private static CancellationToken Token => TestContext.Current.CancellationToken;

    private async Task<(VisualConditioningStagingRequest Request, StubMapRepository Maps, VisualConditioningFrameStager Stager)>
        MakeAsync(VisualConditioningKind kind, byte[] pixels, int step, string recipe)
    {
        var source = new VisualSourceKey(Guid.NewGuid(), Guid.NewGuid(), new string('a', 64),
            0, 1, 100, 100, 2 * step, 1920, 1080, 0, 1, 1, "test");
        var track = Guid.NewGuid();
        var speaker = Guid.NewGuid();
        var shot = Guid.NewGuid();
        var range = new VisualInterval(100, 100 + (2 * step));
        var a = new VisualConditioningArtifact(kind, track, null, new(100, 100 + step),
            Convert.ToHexString(SHA256.HashData(pixels)), pixels.Length, "test", recipe, null);
        var b = a with { Range = new(100 + step, range.End) };
        var map = new VisualMap(source, [new VisualShot(shot, range)],
            [new VisualTrack(track, shot, "face", "test", [new VisualObservation(100, 0, 0, .1, .1, 1)])],
            [new SpeakerVisualBinding(speaker, track, range, BindingStatus.Confirmed)],
            [new ActiveSpeakerSpan(speaker, track, range, ActivityStatus.Overlap)])
        {
            ConditioningArtifacts = [a, b]
        };
        var files = new FileSystemArtifactStore(root);
        var store = new VisualConditioningArtifactStore(files);
        await using var input = new MemoryStream(pixels);
        await store.PublishAsync(a, input, Token);
        var revision = new VisualMapRevision(Guid.NewGuid(), null, DateTimeOffset.UtcNow, map);
        var maps = new StubMapRepository(revision);
        return (new(source, revision.Id, speaker, range, range.Start, kind), maps, new(maps, store));
    }

    [Fact]
    public async Task StagesExactSourceTicksAndRegionRelativeTimesThenDisposesOwnedCopies()
    {
        byte[] pixels = new byte[96 * 96];
        var test = await MakeAsync(VisualConditioningKind.MouthFrames, pixels, 4, VisualConditioningFrameStager.MouthRecipe);
        var lease = await test.Stager.StageAsync(test.Request, Token);
        Assert.Equal(test.Request.RevisionId, lease.RevisionId);
        Assert.Equal(new long[] { 100, 104 }, lease.Frames.Select(f => f.SourcePts));
        Assert.Equal(new double[] { 0, .04 }, lease.Frames.Select(f => f.RegionTimestampSeconds));
        string[] paths = lease.Frames.Select(f => f.Path).ToArray();
        try
        {
            foreach (var path in paths)
            {
                Assert.Equal(pixels, await File.ReadAllBytesAsync(path, Token));
            }
        }
        finally
        {
            await lease.DisposeAsync();
        }
        Assert.All(paths, path => Assert.False(File.Exists(path)));
    }

    [Fact]
    public async Task RefusesStaleMapOrMisalignedAudioOrigin()
    {
        var test = await MakeAsync(VisualConditioningKind.MouthFrames, new byte[96 * 96], 4,
            VisualConditioningFrameStager.MouthRecipe);
        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            test.Stager.StageAsync(test.Request with { RegionAudioOriginPts = 101 }, Token));
        test.Maps.ChangeAfterRead = true;
        await Assert.ThrowsAsync<InvalidOperationException>(() => test.Stager.StageAsync(test.Request, Token));
    }

    [Fact]
    public async Task RejectsNonIntegralSourceClockBeforeStaging()
    {
        var test = await MakeAsync(VisualConditioningKind.MouthFrames, new byte[96 * 96], 4,
            VisualConditioningFrameStager.MouthRecipe);
        var source = test.Request.Source with { TimeBaseDenominator = 101 };
        test.Maps.Revision = test.Maps.Revision with { Map = test.Maps.Revision.Map with { Source = source } };
        await Assert.ThrowsAsync<InvalidOperationException>(() => test.Stager.StageAsync(test.Request with { Source = source }, Token));
    }

    [Fact]
    public async Task ProducesExistingSamTvPromptAndRejectsUseAfterDisposal()
    {
        var test = await MakeAsync(VisualConditioningKind.SegmentationMasks, new byte[3 * 336 * 336 * 4],
            25, VisualConditioningFrameStager.SamTvRecipe);
        var lease = await test.Stager.StageAsync(test.Request, Token);
        try
        {
            var prompt = lease.CreateSamTvPrompt();
            Assert.Equal(new double[] { 0, .25 }, prompt.Frames.Select(f => f.TimestampSeconds));
            Assert.Equal(lease.Frames.Select(f => f.Path), prompt.Frames.Select(f => f.PixelsPath));
        }
        finally
        {
            await lease.DisposeAsync();
        }
        Assert.Throws<ObjectDisposedException>(() => lease.CreateSamTvPrompt());
    }

    [Fact]
    public async Task MouthOverlapTargetUsesReviewedSpeakerAndTrackAndVerifiedFrames()
    {
        var test = await MakeAsync(VisualConditioningKind.MouthFrames, new byte[96 * 96], 4,
            VisualConditioningFrameStager.MouthRecipe);
        var lease = await test.Stager.StageAsync(test.Request, Token);
        try
        {
            var target = await lease.CreateMouthOverlapTargetAsync(Token);
            Assert.Equal(test.Request.SpeakerId, target.SpeakerId);
            Assert.Equal(lease.TrackId, target.VisualTrackId);
            Assert.Equal(lease.Frames.Select(f => (f.RegionTimestampSeconds, f.Path, f.Sha256)),
                target.MouthFrames!.Select(f => (f.TimestampSeconds, f.PixelsPath, f.Sha256)));
            Assert.Null(target.EnrollmentAudioPath);
            Assert.Null(target.MaskedVideo);
        }
        finally
        {
            await lease.DisposeAsync();
        }
        await Assert.ThrowsAsync<ObjectDisposedException>(() => lease.CreateMouthOverlapTargetAsync(Token));
    }

    [Fact]
    public async Task MouthOverlapTargetRejectsRevisionChangedAfterStaging()
    {
        var test = await MakeAsync(VisualConditioningKind.MouthFrames, new byte[96 * 96], 4,
            VisualConditioningFrameStager.MouthRecipe);
        await using var lease = await test.Stager.StageAsync(test.Request, Token);
        test.Maps.Revision = test.Maps.Revision with { Id = Guid.NewGuid() };
        await Assert.ThrowsAsync<InvalidOperationException>(() => lease.CreateMouthOverlapTargetAsync(Token));
    }

    [Fact]
    public async Task MaskLeaseCannotCreateMouthOverlapTarget()
    {
        var test = await MakeAsync(VisualConditioningKind.SegmentationMasks, new byte[3 * 336 * 336 * 4],
            25, VisualConditioningFrameStager.SamTvRecipe);
        await using var lease = await test.Stager.StageAsync(test.Request, Token);
        await Assert.ThrowsAsync<InvalidOperationException>(() => lease.CreateMouthOverlapTargetAsync(Token));
    }

    [Fact]
    public async Task RejectsNonFiniteMaskWithMatchingHashes()
    {
        byte[] pixels = new byte[3 * 336 * 336 * 4];
        BinaryPrimitives.WriteSingleLittleEndian(pixels.AsSpan(0, 4), float.NaN);
        var test = await MakeAsync(VisualConditioningKind.SegmentationMasks, pixels, 25,
            VisualConditioningFrameStager.SamTvRecipe);
        await Assert.ThrowsAsync<InvalidDataException>(() => test.Stager.StageAsync(test.Request, Token));
    }

    [Fact]
    public async Task RejectsWrongRecipeWithValidMaskAndMatchingHashes()
    {
        var test = await MakeAsync(VisualConditioningKind.SegmentationMasks, new byte[3 * 336 * 336 * 4],
            25, "other-mask");
        await Assert.ThrowsAsync<InvalidDataException>(() => test.Stager.StageAsync(test.Request, Token));
    }

    [Fact]
    public async Task PublishedTrackMasksAreReusableThroughExistingSamTvLease()
    {
        var test = await MakeAsync(VisualConditioningKind.SegmentationMasks, new byte[3 * 336 * 336 * 4],
            25, VisualConditioningFrameStager.SamTvRecipe);
        var initial = test.Maps.Revision;
        var track = initial.Map.Tracks.Single();
        var plan = VisualFrameGridPlan.Build(initial.Map.Source, initial.Map.Shots.Single(),
            test.Request.Range, 4, 12, [100, 125]);
        byte[] pixels = new byte[3 * 336 * 336 * 4];
        BinaryPrimitives.WriteSingleLittleEndian(pixels.AsSpan(0, 4), .25f);
        var inputPath = Path.Join(root, "new-mask.f32");
        await File.WriteAllBytesAsync(inputPath, pixels, Token);
        string digest = Convert.ToHexString(SHA256.HashData(pixels)).ToLowerInvariant();
        var store = new VisualConditioningArtifactStore(new FileSystemArtifactStore(root));
        var publisher = new VisualConditioningPublicationService(test.Maps, store);
        var updated = await publisher.PublishAsync(initial.Id, track.Id, plan,
            VisualConditioningKind.SegmentationMasks, "pinned-sam3", null,
            [new(100, inputPath, digest, null), new(125, inputPath, digest, null)], Token);
        Assert.Equal(initial.Map.Bindings, updated.Map.Bindings);
        Assert.Equal(initial.Map.Activity, updated.Map.Activity);
        Assert.NotEqual(initial.Id, updated.Id);
        await Assert.ThrowsAsync<InvalidOperationException>(() => test.Stager.StageAsync(test.Request, Token));
        await using var lease = await test.Stager.StageAsync(test.Request with { RevisionId = updated.Id }, Token);
        var prompt = lease.CreateSamTvPrompt();
        Assert.Equal(new double[] { 0, .25 }, prompt.Frames.Select(f => f.TimestampSeconds));
        foreach (var frame in lease.Frames)
        {
            Assert.Equal(digest, frame.Sha256);
            Assert.Equal(pixels, await File.ReadAllBytesAsync(frame.Path, Token));
        }
        await using var old = await store.OpenVerifiedAsync(initial.Map.ConditioningArtifacts[0], Token);
        Assert.Equal(0, old.ReadByte());
    }


    public void Dispose()
    {
        if (Directory.Exists(root))
        {
            Directory.Delete(root, recursive: true);
        }
    }

    private sealed class StubMapRepository(VisualMapRevision revision) : IVisualMapRepository
    {
        private int checks;
        public bool ChangeAfterRead { get; set; }
        public VisualMapRevision Revision { get; set; } = revision;

        public Task<Guid?> GetCurrentIdAsync(Guid projectId, Guid assetId, CancellationToken cancellationToken) =>
            Task.FromResult<Guid?>(ChangeAfterRead && Interlocked.Increment(ref checks) > 1 ? Guid.NewGuid() : Revision.Id);

        public Task<VisualMapRevision?> ReadAsync(Guid projectId, Guid assetId, Guid? revisionId, CancellationToken cancellationToken) =>
            Task.FromResult<VisualMapRevision?>(Revision);

        public Task<VisualMapRevision> PublishAsync(VisualMap map, Guid? expectedParent, CancellationToken cancellationToken)
        {
            if (expectedParent != Revision.Id) throw new InvalidOperationException("Stale revision.");
            map.Validate();
            Revision = new(Guid.NewGuid(), Revision.Id, DateTimeOffset.UtcNow, map);
            return Task.FromResult(Revision);
        }
    }
}
