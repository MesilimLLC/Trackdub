using Trackdub.Application.Transcripts;
using Trackdub.Contracts;
using Trackdub.Domain;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain.Media;
using Trackdub.Domain.StageRuns;
using Trackdub.TestDoubles;

namespace Trackdub.Application.Tests;

public sealed class SpeechAudioEnhancementDegradationTests
{
    [Fact]
    public async Task HandleAsync_WritesDegradationRecord_WhenAfxRequestedAndFallbackRan()
    {
        var artifactStore = new FakeArtifactStore();
        var fingerprintService = new FakeFileFingerprintService();
        var mediaRepo = new FakeMediaAssetRepository();
        var stageRunStore = new FakeProjectStageRunStore();
        var degradationWriter = new PipelineDegradationWriter(artifactStore, fingerprintService, mediaRepo);
        var fallbackService = new FixedResultEnhancementService(new SpeechAudioEnhancementResult(
            OutputPath: string.Empty,
            DurationSeconds: 1.0,
            SampleRate: 48000,
            ChannelCount: 1,
            SampleFrames: 48000,
            Backend: SpeechAudioEnhancementBackend.DeepFilterNet,
            BackendProfile: "deepfilternet3",
            SelectedExecutionProvider: "cpu",
            FallbackReason: "NVIDIA AFX runtime is not installed."));

        var handler = new SpeechAudioEnhancementStageHandler(
            fallbackService,
            artifactStore,
            fingerprintService,
            mediaRepo,
            stageRunStore,
            degradationWriter: degradationWriter);

        SpeechAudioEnhancementStageResult result = await handler.HandleAsync(
            CreateRequest(enableNvidiaAfx: true),
            TestContext.Current.CancellationToken);

        Assert.Equal(StageRunStatus.PartiallyCompleted, result.StageRun.Status);
        Assert.Equal("NVIDIA AFX runtime is not installed.", result.StageRun.RuntimeInfo?.FallbackReason);
        Assert.Equal("NVIDIA AFX runtime is not installed.", result.StageRun.FailureReason);
        Assert.Contains(
            mediaRepo.Artifacts,
            a => a.Kind == ArtifactKind.PipelineDegradation
                && a.DegradationCode == "NVIDIA_AFX_FALLBACK"
                && a.DegradationStage == StageNames.SpeechEnhancement);
    }

    [Fact]
    public async Task HandleAsync_DoesNotWriteDegradationRecord_WhenAfxDisabled()
    {
        var artifactStore = new FakeArtifactStore();
        var fingerprintService = new FakeFileFingerprintService();
        var mediaRepo = new FakeMediaAssetRepository();
        var stageRunStore = new FakeProjectStageRunStore();
        var degradationWriter = new PipelineDegradationWriter(artifactStore, fingerprintService, mediaRepo);
        var deepFilterService = new FixedResultEnhancementService(new SpeechAudioEnhancementResult(
            OutputPath: string.Empty,
            DurationSeconds: 1.0,
            SampleRate: 48000,
            ChannelCount: 1,
            SampleFrames: 48000,
            Backend: SpeechAudioEnhancementBackend.DeepFilterNet,
            BackendProfile: "deepfilternet3",
            SelectedExecutionProvider: "cpu",
            FallbackReason: null));

        var handler = new SpeechAudioEnhancementStageHandler(
            deepFilterService,
            artifactStore,
            fingerprintService,
            mediaRepo,
            stageRunStore,
            degradationWriter: degradationWriter);

        SpeechAudioEnhancementStageResult result = await handler.HandleAsync(
            CreateRequest(enableNvidiaAfx: false),
            TestContext.Current.CancellationToken);

        Assert.Equal(StageRunStatus.Completed, result.StageRun.Status);
        Assert.Null(result.StageRun.RuntimeInfo?.FallbackReason);
        Assert.DoesNotContain(mediaRepo.Artifacts, a => a.Kind == ArtifactKind.PipelineDegradation);
    }

    private static SpeechAudioEnhancementStageRequest CreateRequest(bool enableNvidiaAfx)
    {
        Guid projectId = Guid.NewGuid();
        Guid mediaAssetId = Guid.NewGuid();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        var mediaAsset = new MediaAsset(
            mediaAssetId,
            projectId,
            "virtual-source.mp4",
            "virtual-source.mp4",
            "source-hash",
            100,
            now,
            "mp4",
            12.0d,
            HasAudio: true,
            HasVideo: true,
            CreatedAtUtc: now);
        var sourceAudioArtifact = new ProjectArtifact(
            Guid.NewGuid(),
            projectId,
            mediaAssetId,
            ArtifactKind.Vocals,
            ProjectArtifactPaths.GetStemVocalsRelativePath(Guid.NewGuid()),
            "vocals-hash",
            100,
            12.0d,
            48000,
            1,
            now);

        return new SpeechAudioEnhancementStageRequest(
            projectId,
            mediaAsset,
            sourceAudioArtifact,
            [],
            Options: new SpeechAudioEnhancementOptions(
                EnableNvidiaAfx: enableNvidiaAfx,
                NvidiaAfxProfile: NvidiaAfxProfile.StudioVoice,
                NvidiaAfxIntensityRatio: 1.0f));
    }

    private sealed class FixedResultEnhancementService(SpeechAudioEnhancementResult template) : ISpeechAudioEnhancementService
    {
        public async Task<SpeechAudioEnhancementResult> EnhanceAsync(
            SpeechAudioEnhancementRequest request,
            CancellationToken cancellationToken)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(request.DestinationPath)!);
            await File.WriteAllBytesAsync(request.DestinationPath, [1, 2, 3, 4], cancellationToken);
            return template with { OutputPath = request.DestinationPath };
        }
    }
}
