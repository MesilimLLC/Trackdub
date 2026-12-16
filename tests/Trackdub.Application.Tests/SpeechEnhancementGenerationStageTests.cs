using Trackdub.Application.Transcripts;
using Trackdub.Application.Transcripts.Pipeline;
using Trackdub.Application.Transcripts.Stages;
using Trackdub.Contracts;
using Trackdub.Domain;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain.AudioQuality;
using Trackdub.Domain.Media;
using Trackdub.Domain.Projects;
using Trackdub.TestDoubles;

namespace Trackdub.Application.Tests;

public sealed class SpeechEnhancementGenerationStageTests
{
    [Fact]
    public async Task ExecuteAsync_PassesSpeechEnhancementModelPreferences_ToHandler()
    {
        Guid projectId = Guid.NewGuid();
        Guid mediaAssetId = Guid.NewGuid();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        var project = new TrackdubProject(projectId, "Demo", now, now);
        var mediaAsset = new MediaAsset(
            mediaAssetId,
            projectId,
            "source.mp4",
            "source.mp4",
            "source-hash",
            100,
            now,
            "mp4",
            1.0d,
            HasAudio: true,
            HasVideo: true,
            now);
        var audioArtifact = new ProjectArtifact(
            Guid.NewGuid(),
            projectId,
            mediaAssetId,
            ArtifactKind.Vocals,
            ProjectArtifactPaths.GetStemVocalsRelativePath(Guid.NewGuid()),
            "audio-hash",
            100,
            1.0d,
            48000,
            1,
            now);

        var enhancementService = new FakeSpeechAudioEnhancementService();
        var artifactStore = new FakeArtifactStore();
        var mediaAssetRepository = new FakeMediaAssetRepository();
        var handler = new SpeechAudioEnhancementStageHandler(
            enhancementService,
            artifactStore,
            new FakeFileFingerprintService(),
            mediaAssetRepository,
            new FakeProjectStageRunStore());
        var stage = new SpeechEnhancementGenerationStage(
            handler,
            artifactStore,
            mediaAssetRepository);

        var modelPreferences = new InferenceModelPreferences(
            PreferredExecutionProviders: new Dictionary<RuntimeStage, ExecutionProviderKind>
            {
                [RuntimeStage.Asr] = ExecutionProviderKind.DirectMl,
                [RuntimeStage.SpeechEnhancement] = ExecutionProviderKind.TensorRTRtx
            },
            RequiredExecutionProviderStages: new HashSet<RuntimeStage>
            {
                RuntimeStage.SpeechEnhancement
            });
        var context = new TranscriptGenerationContext(
            project,
            mediaAsset,
            audioArtifact,
            TranscriptAudioRoutingPlan.Raw(audioArtifact, SpeechAudioSourceKind.FullMix),
            enableSpeakerDiarization: false,
            sourceLanguage: "en",
            modelPreferences: modelPreferences);

        await stage.ExecuteAsync(context, TestContext.Current.CancellationToken);

        Assert.NotNull(enhancementService.LastRequest);
        Assert.NotNull(enhancementService.LastRequest!.Options);
        Assert.Equal(
            ExecutionProviderKind.TensorRTRtx,
            enhancementService.LastRequest.Options!.PreferredExecutionProvider);
        Assert.True(enhancementService.LastRequest.Options.RequirePreferredExecutionProvider);
    }
}
