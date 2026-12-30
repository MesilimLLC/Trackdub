using System.Security.Cryptography;
using Trackdub.Domain.Media;
using Trackdub.Domain.Projects;
using Trackdub.Domain.VisualTracking;
using Trackdub.Infrastructure.FileSystem;
using Trackdub.Infrastructure.Persistence.Sqlite;

namespace Trackdub.Infrastructure.Tests;

public sealed class SqliteVisualMapTests : IAsyncLifetime
{
    private readonly string root = Path.Join(Path.GetTempPath(), "Trackdub.Infrastructure.Tests", Guid.NewGuid().ToString("N"));
    private readonly Guid project = Guid.NewGuid();
    private readonly Guid asset = Guid.NewGuid();
    private readonly Guid track = Guid.NewGuid();
    private readonly Guid shot = Guid.NewGuid();
    private Guid speaker;
    private static CancellationToken Token => TestContext.Current.CancellationToken;

    public async ValueTask InitializeAsync()
    {
        var db = new SqliteProjectDatabase(root);
        var now = DateTimeOffset.UtcNow;
        await new SqliteProjectRepository(db).InitializeAsync(new TrackdubProject(project, "Map", now, now), Token);
        await new SqliteMediaAssetRepository(db).SaveAsync(
            new MediaAsset(asset, project, "video.mp4", "video.mp4", new string('a', 64), 1024, now,
                "mp4", 10, true, true, now), Token);
        speaker = (await new SqliteSpeakerRepository(db).CreateSpeakerAsync(project, Token)).Id;
    }

    public ValueTask DisposeAsync()
    {
        if (Directory.Exists(root))
        {
            Directory.Delete(root, recursive: true);
        }
        return ValueTask.CompletedTask;
    }

    private SqliteVisualMapRepository Open() => new(new SqliteProjectDatabase(root), new FileSystemArtifactStore(root));

    private VisualMap Map() => new(
        new VisualSourceKey(project, asset, new string('a', 64), 0, 1, 90000, -9000, 900000, 1920, 1080, 90, 1, 1, "display-v1"),
        [new VisualShot(shot, new(-9000, 891000))],
        [new VisualTrack(track, shot, "face", "manual-v1", [new VisualObservation(0, 0.2, 0.3, 0.1, 0.2, 0.95)])],
        [new SpeakerVisualBinding(speaker, track, new(0, 90000), BindingStatus.Confirmed)],
        [new ActiveSpeakerSpan(speaker, null, new(90000, 180000), ActivityStatus.OffScreen)]);

    [Fact]
    public async Task Reopen_preserves_history_and_prevents_deleting_a_referenced_speaker()
    {
        Assert.Null(await Open().ReadAsync(project, asset, null, Token));
        var map = Map();
        var first = await Open().PublishAsync(map, null, Token);
        var next = await Open().PublishAsync(map with { Bindings = [], Activity = [] }, first.Id, Token);
        var current = await Open().ReadAsync(project, asset, null, Token);
        Assert.Equal(next.Id, current!.Id);
        Assert.Equal(next.Id, await Open().GetCurrentIdAsync(project, asset, Token));
        Assert.Equal(first.Id, current.ParentId);
        Assert.Empty(current.Map.Bindings);
        var original = await Open().ReadAsync(project, asset, first.Id, Token);
        Assert.Equal(map.Bindings.Single(), Assert.Single(original!.Map.Bindings));
        Assert.Equal(map.Activity.Single(), Assert.Single(original.Map.Activity));
        Assert.Equal(4800, original.Map.Source.SampleOffset(0, 48000));
        Assert.Equal(3, original.Map.Source.FirstFrameAtOrAfter(0, 25));
        Assert.Null(await Open().ReadAsync(project, Guid.NewGuid(), first.Id, Token));
        await Assert.ThrowsAsync<InvalidOperationException>(() =>
            new SqliteSpeakerRepository(new SqliteProjectDatabase(root)).DeleteEmptySpeakerAsync(project, speaker, Token));
    }

    [Fact]
    public async Task AssociationProvenanceSurvivesPublicationAndExplicitReview()
    {
        var map = Map();
        var proposed = map.Bindings.Single() with
        {
            Status = BindingStatus.Proposed,
            AssociationEvidence = new(90000, "isolated-v1", [new string('b', 64)],
                [new string('c', 64)], ["independent-speaking-test"])
        };
        var saved = await Open().PublishAsync(map with { Bindings = [proposed] }, null, Token);
        var loaded = await Open().ReadAsync(project, asset, saved.Id, Token);
        var evidence = loaded!.Map.Bindings.Single().AssociationEvidence!;
        Assert.Equal(proposed.AssociationEvidence.PolicyVersion, evidence.PolicyVersion);
        Assert.Equal(proposed.AssociationEvidence.AudioEvidenceSha256.ToArray(), evidence.AudioEvidenceSha256.ToArray());
        Assert.Equal(proposed.AssociationEvidence.VisualEvidenceSha256.ToArray(), evidence.VisualEvidenceSha256.ToArray());
        var review = await Open().PublishAsync(loaded.Map.ReviewBinding(0, BindingStatus.Confirmed), saved.Id, Token);
        var confirmed = await Open().ReadAsync(project, asset, review.Id, Token);
        Assert.Equal(BindingStatus.Confirmed, confirmed!.Map.Bindings.Single().Status);
        Assert.Equal("independent-speaking-test", Assert.Single(confirmed.Map.Bindings.Single().AssociationEvidence!.VisualProducerVersions));
    }

    [Fact]
    public async Task Damaged_or_missing_evidence_is_not_returned_as_valid()
    {
        var saved = await Open().PublishAsync(Map(), null, Token);
        string path = Path.Join(root, "artifacts", "visual-map", $"{saved.Id:N}.json");
        await File.WriteAllTextAsync(path, "{}", Token);
        await Assert.ThrowsAsync<InvalidDataException>(() => Open().ReadAsync(project, asset, null, Token));
        File.Delete(path);
        await Assert.ThrowsAsync<FileNotFoundException>(() => Open().ReadAsync(project, asset, null, Token));
        Assert.Equal(saved.Id, await Open().GetCurrentIdAsync(project, asset, Token));
    }

    [Fact]
    public async Task Concurrent_edits_cannot_both_replace_the_same_parent()
    {
        var first = await Open().PublishAsync(Map(), null, Token);
        var edits = Enumerable.Range(0, 2).Select(_ => Task.Run(async () =>
        {
            try
            {
                return (Guid?)(await Open().PublishAsync(Map(), first.Id, Token)).Id;
            }
            catch (InvalidOperationException)
            {
                return null;
            }
        }, Token)).ToArray();
        var results = await Task.WhenAll(edits);
        var winner = Assert.Single(results, id => id.HasValue);
        Assert.Equal(winner, await Open().GetCurrentIdAsync(project, asset, Token));
    }

    [Fact]
    public async Task Stale_cancelled_and_invalid_writes_leave_the_prior_revision_current()
    {
        var map = Map();
        var first = await Open().PublishAsync(map, null, Token);
        await Assert.ThrowsAsync<InvalidOperationException>(() => Open().PublishAsync(map, null, Token));
        using var cancelled = new CancellationTokenSource();
        cancelled.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Open().PublishAsync(map, first.Id, cancelled.Token));
        await Assert.ThrowsAsync<InvalidOperationException>(() => Open().PublishAsync(
            map with { Source = map.Source with { Sha256 = new string('b', 64) } }, first.Id, Token));
        await Assert.ThrowsAsync<InvalidOperationException>(() => Open().PublishAsync(
            map with { Bindings = [map.Bindings.Single() with { SpeakerId = Guid.NewGuid() }] }, first.Id, Token));
        Assert.Equal(first.Id, (await Open().ReadAsync(project, asset, null, Token))!.Id);
    }
    [Fact]
    public async Task ConditioningReferencesRoundTripAndFailClosedOnDamagedBytes()
    {
        var first = await Open().PublishAsync(Map(), null, Token);
        byte[] bytes = [1, 2, 3];
        var reference = new VisualConditioningArtifact(VisualConditioningKind.MouthFrames, track, null,
            new(0, 45000), Convert.ToHexString(SHA256.HashData(bytes)), bytes.Length,
            "extractor-v1", "gray-96-v1", null);
        var map = Map() with
        {
            ConditioningArtifacts = [reference],
            ConditioningGaps = [new(reference.Kind, track, null, new(45000, 90000), VisualConditioningGapReason.Occluded)]
        };
        string path = new FileSystemArtifactStore(root).GetPath(reference.RelativePath);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        await Assert.ThrowsAsync<FileNotFoundException>(() => Open().PublishAsync(map, first.Id, Token));
        Assert.Equal(first.Id, await Open().GetCurrentIdAsync(project, asset, Token));

        await File.WriteAllBytesAsync(path, bytes, Token);
        var saved = await Open().PublishAsync(map, first.Id, Token);
        var reopened = await Open().ReadAsync(project, asset, saved.Id, Token);
        Assert.Equal(reference, Assert.Single(reopened!.Map.ConditioningArtifacts));
        Assert.Equal(map.ConditioningGaps.Single(), Assert.Single(reopened.Map.ConditioningGaps));
        Assert.Empty((await Open().ReadAsync(project, asset, first.Id, Token))!.Map.ConditioningArtifacts);

        await File.WriteAllBytesAsync(path, new byte[] { 1, 2, 4 }, Token);
        await Assert.ThrowsAsync<InvalidDataException>(() => Open().ReadAsync(project, asset, saved.Id, Token));
        Assert.Equal(saved.Id, await Open().GetCurrentIdAsync(project, asset, Token));
    }
}
