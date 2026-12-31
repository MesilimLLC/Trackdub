using System.Security.Cryptography;
using Trackdub.Application.VisualTracking;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Application.Tests;

public sealed class VisualConditioningPublicationTests : IDisposable
{
    private readonly string directory = Directory.CreateTempSubdirectory("trackdub-mask-publication-test-").FullName;
    private readonly VisualSourceKey source = new(Guid.NewGuid(), Guid.NewGuid(), new string('a', 64),
        0, 1, 1000, 0, 1000, 640, 480, 0, 1, 1, "test-source-v1");
    private const int MaskBytes = 3 * 336 * 336 * sizeof(float);

    [Fact]
    public async Task PublishesExactCellsAndGapsWithoutInferringIdentity()
    {
        var (map, track, plan) = Create();
        var maps = new Maps(map);
        var store = new Artifacts();
        var (path, hash) = WriteMask();
        var service = new VisualConditioningPublicationService(maps, store);
        var updated = await service.PublishAsync(maps.Current.Id, track.Id, plan,
            VisualConditioningKind.SegmentationMasks, "sam2.1-pinned", null,
            [new(0, path, hash, null), new(250, null, null, VisualConditioningGapReason.Occluded)],
            CancellationToken.None);
        Assert.Equal(1, store.Count);
        Assert.Equal(map.Tracks, updated.Map.Tracks);
        Assert.Equal(map.Bindings, updated.Map.Bindings);
        Assert.Empty(updated.Map.Activity);
        var artifact = Assert.Single(updated.Map.ConditioningArtifacts);
        Assert.Equal(track.Id, artifact.TrackId);
        Assert.Null(artifact.SpeakerId);
        Assert.Equal(new VisualInterval(0, 250), artifact.Range);
        Assert.Equal(hash, artifact.Sha256);
        Assert.Equal("sam-tv-black-target-rgb-chw-f32-336-4fps-v1", artifact.Recipe);
        var gap = Assert.Single(updated.Map.ConditioningGaps);
        Assert.Equal(new VisualInterval(250, 500), gap.Range);
        Assert.Equal(VisualConditioningGapReason.Occluded, gap.Reason);
    }

    [Fact]
    public async Task RejectsStaleRevisionBeforeWriting()
    {
        var (map, track, plan) = Create();
        var maps = new Maps(map);
        var staleRevisionId = maps.Current.Id;
        await maps.PublishAsync(map, staleRevisionId, CancellationToken.None);
        var store = new Artifacts();
        var (path, hash) = WriteMask();
        var service = new VisualConditioningPublicationService(maps, store);
        var error = await Assert.ThrowsAsync<InvalidOperationException>(() => service.PublishAsync(staleRevisionId, track.Id, plan,
            VisualConditioningKind.SegmentationMasks, "sam2.1-pinned", null,
            [new(0, path, hash, null), new(250, null, null, VisualConditioningGapReason.Missing)],
            CancellationToken.None));
        Assert.Contains("Visual map changed", error.Message, StringComparison.Ordinal);
        Assert.Equal(0, store.Count);
        Assert.Equal(1, maps.Publications);
    }

    [Fact]
    public async Task RejectsConcurrentRevisionAdvanceDuringPublish()
    {
        var (map, track, plan) = Create();
        var maps = new Maps(map);
        var initialId = maps.Current.Id;
        var store = new Artifacts
        {
            OnPublish = () => maps.PublishAsync(map, initialId, CancellationToken.None).GetAwaiter().GetResult()
        };
        var (path, hash) = WriteMask();
        var service = new VisualConditioningPublicationService(maps, store);
        var error = await Assert.ThrowsAsync<InvalidOperationException>(() => service.PublishAsync(initialId, track.Id, plan,
            VisualConditioningKind.SegmentationMasks, "sam2.1-pinned", null,
            [new(0, path, hash, null), new(250, null, null, VisualConditioningGapReason.Missing)],
            CancellationToken.None));
        Assert.Contains("Visual map changed", error.Message, StringComparison.Ordinal);
        Assert.Equal(1, store.Count);
        Assert.Equal(1, maps.Publications);
    }

    [Fact]
    public async Task RejectsNullPlanSourceNullCellAndInvalidModelSha256()
    {
        var (map, track, plan) = Create();
        var maps = new Maps(map);
        var store = new Artifacts();
        var service = new VisualConditioningPublicationService(maps, store);

        var nullSourcePlan = plan with { Source = null! };
        await Assert.ThrowsAsync<ArgumentNullException>(() => service.PublishAsync(maps.Current.Id, track.Id,
            nullSourcePlan, VisualConditioningKind.SegmentationMasks, "sam2.1-pinned", null,
            [new(0, null, null, VisualConditioningGapReason.Missing), new(250, null, null, VisualConditioningGapReason.Missing)],
            CancellationToken.None));

        await Assert.ThrowsAsync<ArgumentNullException>(() => service.PublishAsync(maps.Current.Id, track.Id,
            plan, VisualConditioningKind.SegmentationMasks, "sam2.1-pinned", null,
            [null!, new(250, null, null, VisualConditioningGapReason.Missing)],
            CancellationToken.None));

        await Assert.ThrowsAsync<ArgumentException>(() => service.PublishAsync(maps.Current.Id, track.Id,
            plan, VisualConditioningKind.SegmentationMasks, "sam2.1-pinned", "not-a-hash",
            [new(0, null, null, VisualConditioningGapReason.Missing), new(250, null, null, VisualConditioningGapReason.Missing)],
            CancellationToken.None));

        await Assert.ThrowsAsync<ArgumentException>(() => service.PublishAsync(maps.Current.Id, track.Id,
            plan, VisualConditioningKind.SegmentationMasks, "sam2.1-pinned", new string('A', 64),
            [new(0, null, null, VisualConditioningGapReason.Missing), new(250, null, null, VisualConditioningGapReason.Missing)],
            CancellationToken.None));

        Assert.Equal(0, store.Count);
        Assert.Equal(0, maps.Publications);
    }

    [Fact]
    public async Task DeduplicatesStoreWritesForDuplicateHashesWhileVerifyingDistinctPaths()
    {
        var (map, track, plan) = Create();
        var maps = new Maps(map);
        var store = new Artifacts();
        var (pathA, hash) = WriteMask();
        var (pathB, _) = WriteMask();
        var service = new VisualConditioningPublicationService(maps, store);

        var updated = await service.PublishAsync(maps.Current.Id, track.Id, plan,
            VisualConditioningKind.SegmentationMasks, "sam2.1-pinned", new string('f', 64),
            [new(0, pathA, hash, null), new(250, pathB, hash, null)],
            CancellationToken.None);
        Assert.Equal(1, store.Count);
        Assert.Equal(2, updated.Map.ConditioningArtifacts.Length);

        var (corruptPath, _) = WriteMask(invalid: true);
        await Assert.ThrowsAsync<InvalidDataException>(() => service.PublishAsync(maps.Current.Id, track.Id, plan,
            VisualConditioningKind.SegmentationMasks, "sam2.1-pinned", null,
            [new(0, pathA, hash, null), new(250, corruptPath, hash, null)],
            CancellationToken.None));
    }

    [Fact]
    public async Task RejectsShiftedOriginalFrameOrNonFinitePixels()
    {
        var (map, track, plan) = Create();
        var maps = new Maps(map);
        var store = new Artifacts();
        var (path, hash) = WriteMask();
        var service = new VisualConditioningPublicationService(maps, store);
        await Assert.ThrowsAnyAsync<ArgumentException>(() => service.PublishAsync(maps.Current.Id, track.Id, plan,
            VisualConditioningKind.SegmentationMasks, "sam2.1-pinned", null,
            [new(1, path, hash, null), new(250, null, null, VisualConditioningGapReason.Missing)],
            CancellationToken.None));
        (path, hash) = WriteMask(true);
        await Assert.ThrowsAsync<InvalidDataException>(() => service.PublishAsync(maps.Current.Id, track.Id, plan,
            VisualConditioningKind.SegmentationMasks, "sam2.1-pinned", null,
            [new(0, path, hash, null), new(250, null, null, VisualConditioningGapReason.Missing)],
            CancellationToken.None));
        Assert.Equal(0, store.Count);
        Assert.Equal(0, maps.Publications);
    }

    [Fact]
    public async Task ReplacesOnlyWholeTrackCellsAndRetainsUnrelatedEvidence()
    {
        var (map, track, plan) = Create();
        var outside = new VisualConditioningGap(VisualConditioningKind.SegmentationMasks, track.Id, null,
            new(500, 750), VisualConditioningGapReason.Missing);
        var replace = outside with { Range = new(0, 250) };
        var other = new VisualConditioningGap(VisualConditioningKind.MouthFrames, track.Id, null,
            new(0, 500), VisualConditioningGapReason.Unusable);
        map = map with { ConditioningGaps = [outside, replace, other] };
        var maps = new Maps(map);
        var store = new Artifacts();
        var (path, hash) = WriteMask();
        var service = new VisualConditioningPublicationService(maps, store);
        var revision = await service.PublishAsync(maps.Current.Id, track.Id, plan,
            VisualConditioningKind.SegmentationMasks, "sam2.1-pinned", null,
            [new(0, path, hash, null), new(250, path, hash, null)], CancellationToken.None);
        Assert.Contains(outside, revision.Map.ConditioningGaps);
        Assert.Contains(other, revision.Map.ConditioningGaps);
        Assert.DoesNotContain(replace, revision.Map.ConditioningGaps);
        Assert.Equal(2, revision.Map.ConditioningArtifacts.Length);
    }

    [Fact]
    public async Task RejectsHashMismatchBeforePublishingAnyRevision()
    {
        var (map, track, plan) = Create();
        var maps = new Maps(map);
        var store = new Artifacts();
        var (path, _) = WriteMask();
        var service = new VisualConditioningPublicationService(maps, store);
        await Assert.ThrowsAsync<InvalidDataException>(() => service.PublishAsync(maps.Current.Id, track.Id, plan,
            VisualConditioningKind.SegmentationMasks, "sam2.1-pinned", null,
            [new(0, path, new string('b', 64), null), new(250, null, null, VisualConditioningGapReason.Missing)],
            CancellationToken.None));
        Assert.Equal(0, store.Count);
        Assert.Equal(0, maps.Publications);
    }

    [Fact]
    public async Task RejectsPartialReplacementOfPriorPublishedCell()
    {
        var (map, track, plan) = Create();
        map = map with
        {
            ConditioningGaps = [new(VisualConditioningKind.SegmentationMasks, track.Id, null,
            new(250, 750), VisualConditioningGapReason.Missing)]
        };
        var maps = new Maps(map);
        var store = new Artifacts();
        var (path, hash) = WriteMask();
        var service = new VisualConditioningPublicationService(maps, store);
        await Assert.ThrowsAnyAsync<ArgumentException>(() => service.PublishAsync(maps.Current.Id, track.Id, plan,
            VisualConditioningKind.SegmentationMasks, "sam2.1-pinned", null,
            [new(0, path, hash, null), new(250, path, hash, null)],
            CancellationToken.None));
        Assert.Equal(0, store.Count);
        Assert.Equal(0, maps.Publications);
    }

    [Fact]
    public async Task MissingOriginalFrameCanOnlyPublishMissingGap()
    {
        var (map, track, _) = Create();
        var plan = VisualFrameGridPlan.Build(source, map.Shots[0], new(0, 500), 4, 125, [0]);
        var maps = new Maps(map);
        var store = new Artifacts();
        var (path, hash) = WriteMask();
        var service = new VisualConditioningPublicationService(maps, store);
        await Assert.ThrowsAnyAsync<ArgumentException>(() => service.PublishAsync(maps.Current.Id, track.Id, plan,
            VisualConditioningKind.SegmentationMasks, "sam2.1-pinned", null,
            [new(0, path, hash, null), new(null, null, null, VisualConditioningGapReason.Occluded)],
            CancellationToken.None));
        Assert.Equal(0, store.Count);
        var updated = await service.PublishAsync(maps.Current.Id, track.Id, plan,
            VisualConditioningKind.SegmentationMasks, "sam2.1-pinned", null,
            [new(0, path, hash, null), new(null, null, null, VisualConditioningGapReason.Missing)],
            CancellationToken.None);
        Assert.Equal(VisualConditioningGapReason.Missing, Assert.Single(updated.Map.ConditioningGaps).Reason);
    }

    [Fact]
    public async Task PublishesInferenceTimestampProvenanceAndEnforcesCompleteCoverage()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(100, 220));
        var track = new VisualTrack(Guid.NewGuid(), shot.Id, "face", "verified-source",
            [new(110, .1, .1, .2, .2, 1)]);
        var map = new VisualMap(source, [shot], [track],
            [new(Guid.NewGuid(), track.Id, shot.Range, BindingStatus.Proposed)], []);
        var plan = VisualFrameGridPlan.BuildInference(source, shot, new(110, 210), 25, 20, [120, 160, 200]);
        var maps = new Maps(map);
        var store = new Artifacts();
        var service = new VisualConditioningPublicationService(maps, store);
        byte[] pixels = new byte[96 * 96];
        string path = Path.Join(directory, "inference-mouth.u8");
        File.WriteAllBytes(path, pixels);
        string hash = Convert.ToHexString(SHA256.HashData(pixels)).ToLowerInvariant();

        var withGap = await Assert.ThrowsAsync<ArgumentException>(() => service.PublishAsync(maps.Current.Id, track.Id, plan,
            VisualConditioningKind.MouthFrames, "pinned-sam3", null,
            [new(120, path, hash, null), new(160, path, hash, null),
                new(200, null, null, VisualConditioningGapReason.Missing)],
            CancellationToken.None, requireCompleteCoverage: true));
        Assert.Contains("Complete conditioning coverage", withGap.Message, StringComparison.Ordinal);
        Assert.Equal(0, store.Count);
        Assert.Equal(0, maps.Publications);

        var updated = await service.PublishAsync(maps.Current.Id, track.Id, plan,
            VisualConditioningKind.MouthFrames, "pinned-sam3", null,
            [new(120, path, hash, null), new(160, path, hash, null), new(200, path, hash, null)],
            CancellationToken.None, requireCompleteCoverage: true);

        Assert.Equal(3, updated.Map.ConditioningArtifacts.Length);
        string provenance = updated.Map.ConditioningArtifacts[1].ProducerVersion;
        Assert.Contains("frame-pts=160", provenance, StringComparison.Ordinal);
        Assert.Contains("inference-timestamp=0.04", provenance, StringComparison.Ordinal);
        string[] fields = provenance.Split(';');
        Assert.Equal($"source-pts-sha256={plan.OriginalPtsSha256}", fields[^2]);
        Assert.Equal("frame-pts=160", fields[^1]);
        Assert.Equal(new VisualInterval(190, 210), updated.Map.ConditioningArtifacts[2].Range);
    }

    private (VisualMap Map, VisualTrack Track, VisualFrameGridPlan Plan) Create()
    {
        var shot = new VisualShot(Guid.NewGuid(), new(0, 1000));
        var track = new VisualTrack(Guid.NewGuid(), shot.Id, "face", "verified-source", [new(0, .1, .1, .2, .2, 1)]);
        var map = new VisualMap(source, [shot], [track],
            [new(Guid.NewGuid(), track.Id, shot.Range, BindingStatus.Proposed)], []);
        return (map, track, VisualFrameGridPlan.Build(source, shot, new(0, 500), 4, 125, [0, 250]));
    }

    private (string Path, string Hash) WriteMask(bool invalid = false)
    {
        byte[] bytes = new byte[MaskBytes];
        if (invalid) System.Buffers.Binary.BinaryPrimitives.WriteSingleLittleEndian(bytes, float.NaN);
        string path = Path.Join(directory, Guid.NewGuid().ToString("N") + ".f32");
        File.WriteAllBytes(path, bytes);
        return (path, Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant());
    }

    public void Dispose() => Directory.Delete(directory, recursive: true);

    private sealed class Maps : IVisualMapRepository
    {
        private readonly Dictionary<Guid, VisualMapRevision> revisions = new();

        public Maps(VisualMap map)
        {
            Current = new(Guid.NewGuid(), null, DateTimeOffset.UtcNow, map);
            revisions[Current.Id] = Current;
        }

        public VisualMapRevision Current { get; private set; }
        public int Publications { get; private set; }
        public Task<Guid?> GetCurrentIdAsync(Guid projectId, Guid assetId, CancellationToken cancellationToken) =>
            Task.FromResult<Guid?>(Current.Id);
        public Task<VisualMapRevision?> ReadAsync(Guid projectId, Guid assetId, Guid? revisionId, CancellationToken cancellationToken) =>
            Task.FromResult<VisualMapRevision?>(revisionId is null ? Current : revisions.GetValueOrDefault(revisionId.Value));
        public Task<VisualMapRevision> PublishAsync(VisualMap replacement, Guid? expectedParent, CancellationToken cancellationToken)
        {
            Assert.Equal(Current.Id, expectedParent);
            replacement.Validate();
            Publications++;
            Current = new(Guid.NewGuid(), Current.Id, DateTimeOffset.UtcNow, replacement);
            revisions[Current.Id] = Current;
            return Task.FromResult(Current);
        }
    }

    private sealed class Artifacts : IVisualConditioningArtifactStore
    {
        public int Count { get; private set; }
        public Action? OnPublish { get; init; }
        public async Task PublishAsync(VisualConditioningArtifact artifact, Stream source, CancellationToken cancellationToken)
        {
            using var stream = new MemoryStream();
            await source.CopyToAsync(stream, cancellationToken);
            Assert.Equal(artifact.ByteCount, stream.Length);
            Assert.Equal(artifact.Sha256, Convert.ToHexString(SHA256.HashData(stream.ToArray())).ToLowerInvariant());
            Count++;
            OnPublish?.Invoke();
        }
        public Task<Stream> OpenVerifiedAsync(VisualConditioningArtifact artifact, CancellationToken cancellationToken) =>
            throw new NotSupportedException();
    }
}
