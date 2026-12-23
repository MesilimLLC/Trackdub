using Trackdub.Application.Projects;
using Trackdub.Application.Transcripts;
using Trackdub.Domain;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain.Media;
using Trackdub.Domain.Projects;
using Trackdub.Domain.StageRuns;
using Trackdub.TestDoubles;

namespace Trackdub.Application.Tests;

public sealed class StemSeparationResumeTests
{
    [Theory]
    [InlineData(null, null, true, true)]
    [InlineData(null, "prompt", true, false)]
    [InlineData("prompt", null, true, false)]
    [InlineData("prompt", "different", true, false)]
    [InlineData("prompt", "", true, false)]
    [InlineData("prompt", "prompt", true, true)]
    [InlineData("prompt", "prompt", false, false)]
    public async Task Resume_requires_matching_conditioning_and_the_prompted_pair(
        string? previous, string? current, bool writeResidual, bool expected)
    {
        DateTimeOffset now = DateTimeOffset.UtcNow;
        Guid projectId = Guid.NewGuid();
        Guid mediaId = Guid.NewGuid();
        StageRunRecord run = StageRunRecord.Start(projectId, StageNames.Separation, now).Complete(now);
        ProjectArtifact CreateArtifact(ArtifactKind kind, string path, string provenance) =>
            new(Guid.NewGuid(), projectId, mediaId, kind, path, "hash", 1, 1, 48000, 2, now, run.Id, provenance);
        ProjectArtifact target = previous is null
            ? CreateArtifact(ArtifactKind.Vocals, "vocals.wav", "generated-spleeter-vocals")
            : CreateArtifact(ArtifactKind.SeparationTarget, "target.wav", $"generated-sam-audio-target;{StemSeparationResumeIdentity.Key}={previous}");
        ProjectArtifact residual = previous is null
            ? CreateArtifact(ArtifactKind.Ambiance, "ambiance.wav", "generated-spleeter-ambiance")
            : CreateArtifact(ArtifactKind.SeparationResidual, "residual.wav", "generated-sam-audio-residual");

        var open = new OpenProjectResult(new TrackdubProject(projectId, "Separation", now, now), null, null,
            SourceMediaStatus.Available, null, [target, residual], null);
        var state = new TranscriptProjectState(open, null, [], [], [], null, [], false, null, [run],
            [], null, new HashSet<int>(), null, [], [], [], [], []);
        var store = new FakeArtifactStore();
        CancellationToken token = TestContext.Current.CancellationToken;
        await store.WriteJsonAsync(target.RelativePath, "audio", token);
        if (writeResidual)
        {
            await store.WriteJsonAsync(residual.RelativePath, "audio", token);
        }

        var snapshot = new Dictionary<string, string>();
        if (current is not null)
        {
            snapshot[StemSeparationResumeIdentity.Key] = current;
        }

        Assert.Equal(expected, StageArtifactResumeEvaluator.CanResumeStage(state, store, StageNames.Separation, snapshot, "."));
    }
}
