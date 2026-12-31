using Trackdub.Application.Projects;
using Trackdub.Application.Transcripts;
using Trackdub.Contracts;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain.Media;
using Trackdub.Domain.Projects;
using Trackdub.Infrastructure.FileSystem;
using Trackdub.TestDoubles;

namespace Trackdub.Application.Tests;

public sealed class ExplicitOverlapEvidenceTests
{
    private static TranscriptProjectState State(MediaAsset media, ProjectArtifact normalized, double? streamEnd = 10)
    {
        var enhanced = normalized with { Id = Guid.NewGuid(), Kind = ArtifactKind.SpeechEnhancedAudio, DurationSeconds = 9.9 };
        var reference = new SourceMediaReference(media.SourceFilePath, media.SourceFileName,
            new(media.FingerprintSha256, media.SourceSizeBytes, media.SourceLastWriteTimeUtc),
            new("wav", null, 10, null, [new(0, "pcm", 1, 48000, 10, streamEnd)], []), DateTimeOffset.UtcNow);
        var open = new OpenProjectResult(new TrackdubProject(media.ProjectId, "Overlap", DateTimeOffset.UtcNow, DateTimeOffset.UtcNow),
            media, reference, SourceMediaStatus.Available, null, [normalized, enhanced], null);
        return new TranscriptProjectState(open, null, [], [], [], null, [], false, null, [], [], null,
            new HashSet<int>(), null, [], [], [], [], []);
    }

    private static (MediaAsset Media, ProjectArtifact Audio) Evidence(string path, string sha, long size)
    {
        Guid project = Guid.NewGuid(), media = Guid.NewGuid();
        var source = new MediaAsset(media, project, path, "source.wav", sha, size, DateTimeOffset.UtcNow, "wav", 10,
            true, false, DateTimeOffset.UtcNow);
        return (source, new ProjectArtifact(Guid.NewGuid(), project, media, ArtifactKind.NormalizedAudio,
            "normalized.wav", sha, size, 10, 48000, 1, DateTimeOffset.UtcNow));
    }

    [Fact]
    public void ExplicitSource_UsesNormalizedMixNotEnhancedAsrAndRejectsShiftedOrUnknownClock()
    {
        var (media, audio) = Evidence("original.wav", new string('a', 64), 10);
        Assert.Equal(audio, ExplicitOverlapEvidence.ResolveOriginalMix(State(media, audio), media, 1, 3));
        Assert.Throws<InvalidDataException>(() => ExplicitOverlapEvidence.ResolveOriginalMix(State(media, audio, 11), media, 1, 3));
        Assert.Throws<InvalidDataException>(() => ExplicitOverlapEvidence.ResolveOriginalMix(State(media, audio, null), media, 1, 3));
        Assert.Throws<InvalidDataException>(() => ExplicitOverlapEvidence.ResolveOriginalMix(State(media, audio with { DurationSeconds = 9.97 }), media, 9, 10));
        Assert.Throws<InvalidDataException>(() => ExplicitOverlapEvidence.ResolveOriginalMix(State(media, audio with { DurationSeconds = 8 }), media, 1, 3));
    }

    [Fact]
    public void ExplicitClip_RejectsSilentTruncationAndWrongClock()
    {
        var (_, audio) = Evidence("original.wav", new string('a', 64), 10);
        ExplicitOverlapEvidence.VerifyClip(audio, new("clip.wav", 2, 48000, 1), 1, 3);
        Assert.Throws<InvalidDataException>(() => ExplicitOverlapEvidence.VerifyClip(audio, new("clip.wav", 1.99, 48000, 1), 1, 3));
        Assert.Throws<InvalidDataException>(() => ExplicitOverlapEvidence.VerifyClip(audio, new("clip.wav", 2, 16000, 1), 1, 3));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task ExplicitSource_RehashesSourceAndNormalizedArtifactEvenWhenMetadataUnchanged(bool changeOriginal)
    {
        var directory = Directory.CreateTempSubdirectory("trackdub-explicit-overlap-test-");
        try
        {
            var token = TestContext.Current.CancellationToken;
            var store = new FakeArtifactStore(directory.FullName);
            string sourcePath = Path.Join(directory.FullName, "source.wav");
            await File.WriteAllTextAsync(sourcePath, "good", token);
            store.Seed("normalized.wav", "good"u8.ToArray());
            var fingerprints = new Sha256FileFingerprintService();
            var fingerprint = await fingerprints.ComputeAsync(sourcePath, token);
            var (media, artifact) = Evidence(sourcePath, fingerprint.Sha256, fingerprint.SizeBytes);
            await ExplicitOverlapEvidence.VerifyAsync(media, artifact, store, fingerprints, token);
            string changed = changeOriginal ? sourcePath : store.GetPath(artifact.RelativePath);
            DateTime time = File.GetLastWriteTimeUtc(changed);
            await File.WriteAllTextAsync(changed, "evil", token);
            File.SetLastWriteTimeUtc(changed, time);
            await Assert.ThrowsAsync<InvalidDataException>(() => ExplicitOverlapEvidence.VerifyAsync(media, artifact, store, fingerprints, token));
        }
        finally { directory.Delete(recursive: true); }
    }
}
