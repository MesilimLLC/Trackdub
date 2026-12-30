using Trackdub.Application.Transcripts;
using Trackdub.Application.Transcripts.Pipeline;
using Trackdub.Application.Transcripts.Stages;
using Trackdub.Contracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.Projects;
using Trackdub.Domain;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain.AudioQuality;
using Trackdub.Domain.Media;
using Trackdub.Domain.Projects;
using Trackdub.Domain.Speakers;
using Trackdub.Domain.StageRuns;
using Trackdub.Domain.Transcript;
using Trackdub.TestDoubles;

namespace Trackdub.Application.Tests;

public sealed class TranscriptGenerationServiceStageTests : IDisposable
{
    private readonly string tempRoot = Path.Join(Path.GetTempPath(), $"trackdub-stage-tests-{Guid.NewGuid():N}");

    [Theory]
    [InlineData("unknown-stage")]
    [InlineData(StageNames.Translation)]
    public async Task GenerateTranscriptStageAsync_throws_for_unsupported_stage(string stageName)
    {
        (TranscriptGenerationService service, _, _) = CreateMinimalService();
        TranscriptGenerationContext context = CreateContext();

        await Assert.ThrowsAsync<ArgumentException>(() =>
            service.GenerateTranscriptStageAsync(
                context.Project,
                context.MediaAsset,
                context.NormalizedAudioArtifact,
                context.AudioRoutingPlan,
                stageName,
                enableSpeakerDiarization: false,
                InferenceModelPreferences.Empty,
                TestContext.Current.CancellationToken));
    }

    [Fact]
    public async Task GenerateTranscriptStageAsync_asr_generates_vad_when_artifact_is_missing()
    {
        var vadDetector = new FakeSpeechRegionDetector();
        vadDetector.SetRegions(new SpeechRegion(0, 0.0d, 1.0d));
        var transcriptionEngine = new CapturingTranscriptionEngine();
        (TranscriptGenerationService service, _, _) = CreateMinimalService(
            transcriptionEngine,
            vadDetector: vadDetector,
            artifactStore: CreateArtifactStoreWithAudio());
        TranscriptGenerationContext context = CreateContext();

        await service.GenerateTranscriptStageAsync(
            context.Project,
            context.MediaAsset,
            context.NormalizedAudioArtifact,
            context.AudioRoutingPlan,
            StageNames.Asr,
            enableSpeakerDiarization: false,
            InferenceModelPreferences.Empty,
            TestContext.Current.CancellationToken);

        Assert.Equal(1, vadDetector.DetectCallCount);
        Assert.Equal(0d, Assert.Single(transcriptionEngine.ReceivedRegions).StartSeconds);
    }

    [Fact]
    public async Task GenerateTranscriptStageAsync_asr_regenerates_vad_regions_from_another_audio_source()
    {
        var vadDetector = new FakeSpeechRegionDetector();
        vadDetector.SetRegions(new SpeechRegion(0, 0.0d, 1.0d));
        var transcriptionEngine = new CapturingTranscriptionEngine();
        (TranscriptGenerationService service, TranscriptArtifactWriter artifactWriter, _) = CreateMinimalService(
            transcriptionEngine,
            vadDetector: vadDetector,
            artifactStore: CreateArtifactStoreWithAudio());
        TranscriptGenerationContext context = CreateContext();
        await artifactWriter.WriteSpeechRegionsArtifactAsync(
            new SpeechRegionsArtifactWriteRequest(
                context.Project,
                context.MediaAsset,
                [new SpeechRegion(0, 0.25d, 0.75d)],
                StageRunRecord.Start(context.Project.Id, StageNames.Vad, DateTimeOffset.UtcNow)
                    .Complete(DateTimeOffset.UtcNow),
                context.AudioRoutingPlan.VadAudioArtifact with { Id = Guid.NewGuid() }),
            TestContext.Current.CancellationToken);

        await service.GenerateTranscriptStageAsync(
            context.Project,
            context.MediaAsset,
            context.NormalizedAudioArtifact,
            context.AudioRoutingPlan,
            StageNames.Asr,
            enableSpeakerDiarization: false,
            InferenceModelPreferences.Empty,
            TestContext.Current.CancellationToken);

        Assert.Equal(1, vadDetector.DetectCallCount);
        Assert.Equal(0d, Assert.Single(transcriptionEngine.ReceivedRegions).StartSeconds);
    }

    [Fact]
    public async Task GenerateTranscriptStageAsync_vad_reruns_without_reading_corrupt_cached_regions()
    {
        var detector = new FakeSpeechRegionDetector();
        detector.SetRegions(new SpeechRegion(0, 0.0d, 1.0d));
        FakeArtifactStore artifactStore = CreateArtifactStoreWithAudio();
        (TranscriptGenerationService service, TranscriptArtifactWriter artifactWriter, _) = CreateMinimalService(
            vadDetector: detector,
            artifactStore: artifactStore);
        TranscriptGenerationContext context = CreateContext();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        StageRunRecord priorVadRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Vad, now)
            .Complete(now);
        await artifactWriter.WriteSpeechRegionsArtifactAsync(
            new SpeechRegionsArtifactWriteRequest(
                context.Project,
                context.MediaAsset,
                [new SpeechRegion(0, 0.0d, 0.5d)],
                priorVadRun,
                context.AudioRoutingPlan.VadAudioArtifact),
            TestContext.Current.CancellationToken);
        artifactStore.Seed(ProjectArtifactPaths.GetSpeechRegionsRelativePath(priorVadRun.Id), [0xFF, 0x00]);

        await service.GenerateTranscriptStageAsync(
            context.Project,
            context.MediaAsset,
            context.NormalizedAudioArtifact,
            context.AudioRoutingPlan,
            StageNames.Vad,
            enableSpeakerDiarization: false,
            InferenceModelPreferences.Empty,
            TestContext.Current.CancellationToken);

        Assert.Equal(1, detector.DetectCallCount);
    }

    [Fact]
    public async Task GenerateTranscriptStageAsync_asr_reruns_vad_when_latest_successful_run_has_no_snapshot()
    {
        var detector = new FakeSpeechRegionDetector();
        detector.SetRegions(new SpeechRegion(0, 0.6d, 0.9d));
        var transcriptionEngine = new CapturingTranscriptionEngine();
        var stageRunStore = new FakeProjectStageRunStore();
        FakeArtifactStore artifactStore = CreateArtifactStoreWithAudio();
        (TranscriptGenerationService service, TranscriptArtifactWriter artifactWriter, _) = CreateMinimalService(
            transcriptionEngine,
            stageRunStore: stageRunStore,
            vadDetector: detector,
            artifactStore: artifactStore);
        TranscriptGenerationContext context = CreateContext();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        StageRunRecord previousVadRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Vad, now.AddSeconds(-2))
            .Complete(now.AddSeconds(-2));
        StageRunRecord latestVadRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Vad, now.AddSeconds(-1))
            .Complete(now.AddSeconds(-1));
        await stageRunStore.CreateAsync(previousVadRun, TestContext.Current.CancellationToken);
        await stageRunStore.CreateAsync(latestVadRun, TestContext.Current.CancellationToken);
        await artifactWriter.WriteSpeechRegionsArtifactAsync(
            new SpeechRegionsArtifactWriteRequest(
                context.Project,
                context.MediaAsset,
                [new SpeechRegion(0, 0.0d, 0.4d)],
                previousVadRun,
                context.AudioRoutingPlan.VadAudioArtifact),
            TestContext.Current.CancellationToken);

        await service.GenerateTranscriptStageAsync(
            context.Project,
            context.MediaAsset,
            context.NormalizedAudioArtifact,
            context.AudioRoutingPlan,
            StageNames.Asr,
            enableSpeakerDiarization: false,
            InferenceModelPreferences.Empty,
            TestContext.Current.CancellationToken);

        Assert.Equal(1, detector.DetectCallCount);
        Assert.Equal(0.6d, Assert.Single(transcriptionEngine.ReceivedRegions).StartSeconds);
    }

    [Fact]
    public async Task GenerateTranscriptStageAsync_asr_ignores_diarization_without_current_vad_lineage()
    {
        var transcriptionEngine = new CapturingTranscriptionEngine();
        var speakerRepository = new FakeSpeakerRepository();
        FakeArtifactStore artifactStore = CreateArtifactStoreWithAudio();
        var stageRunStore = new FakeProjectStageRunStore();
        (TranscriptGenerationService service, TranscriptArtifactWriter artifactWriter, _) = CreateMinimalService(
            transcriptionEngine,
            stageRunStore: stageRunStore,
            artifactStore: artifactStore,
            speakerRepository: speakerRepository);
        TranscriptGenerationContext context = CreateContext();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        StageRunRecord staleVadRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Vad, now.AddSeconds(-2))
            .Complete(now.AddSeconds(-2));
        StageRunRecord vadRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Vad, now)
            .Complete(now);
        await stageRunStore.CreateAsync(staleVadRun, TestContext.Current.CancellationToken);
        await stageRunStore.CreateAsync(vadRun, TestContext.Current.CancellationToken);
        await artifactWriter.WriteSpeechRegionsArtifactAsync(
            new SpeechRegionsArtifactWriteRequest(
                context.Project,
                context.MediaAsset,
                [new SpeechRegion(0, 0.6d, 0.9d)],
                staleVadRun,
                context.AudioRoutingPlan.VadAudioArtifact),
            TestContext.Current.CancellationToken);
        await artifactWriter.WriteSpeechRegionsArtifactAsync(
            new SpeechRegionsArtifactWriteRequest(
                context.Project,
                context.MediaAsset,
                [new SpeechRegion(0, 0.1d, 0.3d)],
                vadRun,
                context.AudioRoutingPlan.VadAudioArtifact),
            TestContext.Current.CancellationToken);
        ProjectSpeaker staleSpeaker = ProjectSpeaker.Create(context.Project.Id, "Stale speaker", now);
        speakerRepository.Seed([staleSpeaker]);
        SpeakerTurn staleTurn = SpeakerTurn.Create(
            context.Project.Id,
            staleSpeaker.Id,
            startSeconds: 0.6d,
            endSeconds: 0.9d);
        await artifactWriter.WriteDiarizationArtifactAsync(
            new DiarizationArtifactWriteRequest
            {
                ProjectId = context.Project.Id,
                MediaAsset = context.MediaAsset,
                Speakers = [staleSpeaker],
                Turns = [staleTurn],
                StageRunId = Guid.NewGuid(),
                VadStageRunId = staleVadRun.Id
            },
            TestContext.Current.CancellationToken);

        await service.GenerateTranscriptStageAsync(
            context.Project,
            context.MediaAsset,
            context.NormalizedAudioArtifact,
            context.AudioRoutingPlan,
            StageNames.Asr,
            enableSpeakerDiarization: true,
            InferenceModelPreferences.Empty,
            TestContext.Current.CancellationToken);

        Assert.Equal(0.1d, Assert.Single(transcriptionEngine.ReceivedRegions).StartSeconds);
    }

    [Fact]
    public async Task GenerateTranscriptStageAsync_asr_recovers_diarization_after_refreshed_vad_with_same_regions()
    {
        var transcriptionEngine = new MultiRegionTranscriptionEngine();
        var speakerRepository = new FakeSpeakerRepository();
        FakeArtifactStore artifactStore = CreateArtifactStoreWithAudio();
        var stageRunStore = new FakeProjectStageRunStore();
        (TranscriptGenerationService service, TranscriptArtifactWriter artifactWriter, FakeTranscriptRepository transcriptRepository) = CreateMinimalService(
            transcriptionEngine,
            stageRunStore: stageRunStore,
            artifactStore: artifactStore,
            speakerRepository: speakerRepository);
        TranscriptGenerationContext context = CreateContext(durationSeconds: 24.5d);
        DateTimeOffset now = DateTimeOffset.UtcNow;
        const string sharedVadSha256 = "ed5ae9e715969f51fc330fdb2912c1e0b2f7c86642890e59c4bfc8c32e21f66c";
        ProjectArtifact diarizationVadAudio = context.NormalizedAudioArtifact with
        {
            Id = Guid.NewGuid(),
            Sha256 = sharedVadSha256,
        };
        ProjectArtifact asrVadAudio = context.NormalizedAudioArtifact with
        {
            Id = Guid.NewGuid(),
            Sha256 = sharedVadSha256,
        };
        TranscriptAudioRoutingPlan asrRoutingPlan = TranscriptAudioRoutingPlan.Raw(
            asrVadAudio,
            SpeechAudioSourceKind.FullMix);
        SpeechRegion[] regions =
        [
            new(0, 0.35d, 0.77d),
            new(1, 1.0d, 2.5d),
            new(2, 4.0d, 6.5d),
            new(3, 8.0d, 10.0d),
            new(4, 11.0d, 12.5d),
            new(5, 14.5d, 18.0d),
        ];
        StageRunRecord diarizationVadRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Vad, now.AddSeconds(-2))
            .Complete(now.AddSeconds(-2));
        StageRunRecord refreshedVadRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Vad, now)
            .Complete(now);
        await stageRunStore.CreateAsync(diarizationVadRun, TestContext.Current.CancellationToken);
        await stageRunStore.CreateAsync(refreshedVadRun, TestContext.Current.CancellationToken);
        await artifactWriter.WriteSpeechRegionsArtifactAsync(
            new SpeechRegionsArtifactWriteRequest(
                context.Project,
                context.MediaAsset,
                regions,
                diarizationVadRun,
                diarizationVadAudio),
            TestContext.Current.CancellationToken);
        await artifactWriter.WriteSpeechRegionsArtifactAsync(
            new SpeechRegionsArtifactWriteRequest(
                context.Project,
                context.MediaAsset,
                regions,
                refreshedVadRun,
                asrVadAudio),
            TestContext.Current.CancellationToken);

        var speakerOne = ProjectSpeaker.Create(context.Project.Id, "Speaker 1", now);
        var speakerTwo = ProjectSpeaker.Create(context.Project.Id, "Speaker 2", now.AddMilliseconds(1));
        speakerRepository.Seed([speakerOne, speakerTwo]);
        await artifactWriter.WriteDiarizationArtifactAsync(
            new DiarizationArtifactWriteRequest
            {
                ProjectId = context.Project.Id,
                MediaAsset = context.MediaAsset,
                Speakers = [speakerOne, speakerTwo],
                Turns =
                [
                    SpeakerTurn.Create(context.Project.Id, speakerOne.Id, 0.319d, 7.418d),
                    SpeakerTurn.Create(context.Project.Id, speakerTwo.Id, 7.737d, 13.002d),
                    SpeakerTurn.Create(context.Project.Id, speakerTwo.Id, 13.799d, 24.328d),
                ],
                StageRunId = Guid.NewGuid(),
                VadStageRunId = diarizationVadRun.Id
            },
            TestContext.Current.CancellationToken);

        await service.GenerateTranscriptStageAsync(
            context.Project,
            context.MediaAsset,
            context.NormalizedAudioArtifact,
            asrRoutingPlan,
            StageNames.Asr,
            enableSpeakerDiarization: true,
            InferenceModelPreferences.Empty,
            TestContext.Current.CancellationToken);

        Assert.Equal(2, transcriptionEngine.ReceivedRegions.Count);
        Assert.NotEqual(diarizationVadAudio.Id, asrVadAudio.Id);
        TranscriptRevision revision = Assert.Single(transcriptRepository.Revisions);
        IReadOnlyList<TranscriptSegment> saved = await transcriptRepository.GetSegmentsAsync(
            revision.Id,
            TestContext.Current.CancellationToken);
        Assert.Equal(2, saved.Count);
        Assert.Contains(saved, segment => segment.SpeakerId == speakerOne.Id);
        Assert.Contains(saved, segment => segment.SpeakerId == speakerTwo.Id);
        Assert.False(saved.All(segment => segment.SpeakerId == speakerOne.Id));
    }

    [Fact]
    public async Task TryReadDiarizationResultAsync_skips_malformed_historical_candidate()
    {
        var artifactStore = new FakeArtifactStore();
        var mediaRepository = new FakeMediaAssetRepository();
        var writer = new TranscriptArtifactWriter(
            artifactStore,
            new FakeFileFingerprintService(new FileFingerprint("hash", 1, DateTimeOffset.UtcNow)),
            mediaRepository);
        TranscriptGenerationContext context = CreateContext();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        const string sharedVadSha256 = "ed5ae9e715969f51fc330fdb2912c1e0b2f7c86642890e59c4bfc8c32e21f66c";
        ProjectArtifact olderVadAudio = context.NormalizedAudioArtifact with
        {
            Id = Guid.NewGuid(),
            Sha256 = sharedVadSha256,
        };
        ProjectArtifact currentVadAudio = context.NormalizedAudioArtifact with
        {
            Id = Guid.NewGuid(),
            Sha256 = sharedVadSha256,
        };
        SpeechRegion[] regions = [new(0, 0.1d, 0.9d)];
        StageRunRecord olderVadRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Vad, now.AddMinutes(-3))
            .Complete(now.AddMinutes(-3));
        StageRunRecord newerVadRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Vad, now.AddMinutes(-2))
            .Complete(now.AddMinutes(-2));
        await writer.WriteSpeechRegionsArtifactAsync(
            new SpeechRegionsArtifactWriteRequest(context.Project, context.MediaAsset, regions, olderVadRun, olderVadAudio),
            TestContext.Current.CancellationToken);
        await writer.WriteSpeechRegionsArtifactAsync(
            new SpeechRegionsArtifactWriteRequest(context.Project, context.MediaAsset, regions, newerVadRun, currentVadAudio),
            TestContext.Current.CancellationToken);
        ProjectSpeaker speaker = ProjectSpeaker.Create(context.Project.Id, "Speaker 1", now);
        StageRunRecord olderDiarizationRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Diarization, now.AddMinutes(-3))
            .Complete(now.AddMinutes(-3));
        StageRunRecord newerDiarizationRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Diarization, now.AddMinutes(-2))
            .Complete(now.AddMinutes(-2));
        await writer.WriteDiarizationArtifactAsync(
            new DiarizationArtifactWriteRequest
            {
                ProjectId = context.Project.Id,
                MediaAsset = context.MediaAsset,
                Speakers = [speaker],
                Turns = [SpeakerTurn.Create(context.Project.Id, speaker.Id, 0.1d, 0.9d)],
                StageRunId = olderDiarizationRun.Id,
                VadStageRunId = olderVadRun.Id,
            },
            TestContext.Current.CancellationToken);
        await writer.WriteDiarizationArtifactAsync(
            new DiarizationArtifactWriteRequest
            {
                ProjectId = context.Project.Id,
                MediaAsset = context.MediaAsset,
                Speakers = [speaker],
                Turns = [SpeakerTurn.Create(context.Project.Id, speaker.Id, 0.1d, 0.9d)],
                StageRunId = newerDiarizationRun.Id,
                VadStageRunId = newerVadRun.Id,
            },
            TestContext.Current.CancellationToken);
        await SetArtifactCreatedAtAsync(mediaRepository, ArtifactKind.DiarizationResult, olderDiarizationRun.Id, now.AddMinutes(-3));
        await SetArtifactCreatedAtAsync(mediaRepository, ArtifactKind.DiarizationResult, newerDiarizationRun.Id, now.AddMinutes(-1));
        artifactStore.Seed(ProjectArtifactPaths.GetDiarizationResultRelativePath(newerDiarizationRun.Id), [0xFF, 0x00]);

        DiarizationResult? result = await writer.TryReadDiarizationResultAsync(
            context.Project.Id,
            newerVadRun.Id,
            regions,
            currentVadAudio,
            TestContext.Current.CancellationToken);

        Assert.NotNull(result);
        Assert.Equal(speaker.Id, Assert.Single(result.Speakers).Id);
    }

    [Fact]
    public async Task TryReadDiarizationResultAsync_skips_historical_candidate_with_deleted_speakers()
    {
        var artifactStore = new FakeArtifactStore();
        var mediaRepository = new FakeMediaAssetRepository();
        var speakerRepository = new FakeSpeakerRepository();
        var writer = new TranscriptArtifactWriter(
            artifactStore,
            new FakeFileFingerprintService(new FileFingerprint("hash", 1, DateTimeOffset.UtcNow)),
            mediaRepository,
            speakerRepository);
        TranscriptGenerationContext context = CreateContext();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        const string sharedVadSha256 = "ed5ae9e715969f51fc330fdb2912c1e0b2f7c86642890e59c4bfc8c32e21f66c";
        ProjectArtifact olderVadAudio = context.NormalizedAudioArtifact with
        {
            Id = Guid.NewGuid(),
            Sha256 = sharedVadSha256,
        };
        ProjectArtifact currentVadAudio = context.NormalizedAudioArtifact with
        {
            Id = Guid.NewGuid(),
            Sha256 = sharedVadSha256,
        };
        SpeechRegion[] regions = [new(0, 0.1d, 0.9d)];
        StageRunRecord olderVadRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Vad, now.AddMinutes(-3))
            .Complete(now.AddMinutes(-3));
        StageRunRecord newerVadRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Vad, now.AddMinutes(-2))
            .Complete(now.AddMinutes(-2));
        await writer.WriteSpeechRegionsArtifactAsync(
            new SpeechRegionsArtifactWriteRequest(context.Project, context.MediaAsset, regions, olderVadRun, olderVadAudio),
            TestContext.Current.CancellationToken);
        await writer.WriteSpeechRegionsArtifactAsync(
            new SpeechRegionsArtifactWriteRequest(context.Project, context.MediaAsset, regions, newerVadRun, currentVadAudio),
            TestContext.Current.CancellationToken);
        ProjectSpeaker activeSpeaker = ProjectSpeaker.Create(context.Project.Id, "Active speaker", now);
        ProjectSpeaker deletedSpeaker = ProjectSpeaker.Create(context.Project.Id, "Deleted speaker", now.AddMilliseconds(1));
        speakerRepository.Seed([activeSpeaker]);
        StageRunRecord olderDiarizationRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Diarization, now.AddMinutes(-3))
            .Complete(now.AddMinutes(-3));
        StageRunRecord newerDiarizationRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Diarization, now.AddMinutes(-2))
            .Complete(now.AddMinutes(-2));
        await writer.WriteDiarizationArtifactAsync(
            new DiarizationArtifactWriteRequest
            {
                ProjectId = context.Project.Id,
                MediaAsset = context.MediaAsset,
                Speakers = [activeSpeaker],
                Turns = [SpeakerTurn.Create(context.Project.Id, activeSpeaker.Id, 0.1d, 0.9d)],
                StageRunId = olderDiarizationRun.Id,
                VadStageRunId = olderVadRun.Id,
            },
            TestContext.Current.CancellationToken);
        await writer.WriteDiarizationArtifactAsync(
            new DiarizationArtifactWriteRequest
            {
                ProjectId = context.Project.Id,
                MediaAsset = context.MediaAsset,
                Speakers = [deletedSpeaker],
                Turns = [SpeakerTurn.Create(context.Project.Id, deletedSpeaker.Id, 0.1d, 0.9d)],
                StageRunId = newerDiarizationRun.Id,
                VadStageRunId = newerVadRun.Id,
            },
            TestContext.Current.CancellationToken);
        await SetArtifactCreatedAtAsync(mediaRepository, ArtifactKind.DiarizationResult, olderDiarizationRun.Id, now.AddMinutes(-3));
        await SetArtifactCreatedAtAsync(mediaRepository, ArtifactKind.DiarizationResult, newerDiarizationRun.Id, now.AddMinutes(-1));

        DiarizationResult? result = await writer.TryReadDiarizationResultAsync(
            context.Project.Id,
            newerVadRun.Id,
            regions,
            currentVadAudio,
            TestContext.Current.CancellationToken);

        Assert.NotNull(result);
        Assert.Equal(activeSpeaker.Id, Assert.Single(result.Speakers).Id);
    }

    [Theory]
    [InlineData(true, false, false, false)]
    [InlineData(false, true, false, false)]
    [InlineData(false, false, true, false)]
    [InlineData(false, false, false, true)]
    public async Task TryReadDiarizationResultAsync_skips_historical_candidate_with_null_collections(
        bool nullSpeakers,
        bool nullTurns,
        bool nullSpeakerEntry,
        bool nullTurnEntry)
    {
        var artifactStore = new FakeArtifactStore();
        var mediaRepository = new FakeMediaAssetRepository();
        var speakerRepository = new FakeSpeakerRepository();
        var writer = new TranscriptArtifactWriter(
            artifactStore,
            new FakeFileFingerprintService(new FileFingerprint("hash", 1, DateTimeOffset.UtcNow)),
            mediaRepository,
            speakerRepository);
        TranscriptGenerationContext context = CreateContext();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        const string sharedVadSha256 = "ed5ae9e715969f51fc330fdb2912c1e0b2f7c86642890e59c4bfc8c32e21f66c";
        ProjectArtifact olderVadAudio = context.NormalizedAudioArtifact with
        {
            Id = Guid.NewGuid(),
            Sha256 = sharedVadSha256,
        };
        ProjectArtifact currentVadAudio = context.NormalizedAudioArtifact with
        {
            Id = Guid.NewGuid(),
            Sha256 = sharedVadSha256,
        };
        SpeechRegion[] regions = [new(0, 0.1d, 0.9d)];
        StageRunRecord olderVadRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Vad, now.AddMinutes(-3))
            .Complete(now.AddMinutes(-3));
        StageRunRecord newerVadRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Vad, now.AddMinutes(-2))
            .Complete(now.AddMinutes(-2));
        await writer.WriteSpeechRegionsArtifactAsync(
            new SpeechRegionsArtifactWriteRequest(context.Project, context.MediaAsset, regions, olderVadRun, olderVadAudio),
            TestContext.Current.CancellationToken);
        await writer.WriteSpeechRegionsArtifactAsync(
            new SpeechRegionsArtifactWriteRequest(context.Project, context.MediaAsset, regions, newerVadRun, currentVadAudio),
            TestContext.Current.CancellationToken);
        ProjectSpeaker speaker = ProjectSpeaker.Create(context.Project.Id, "Speaker 1", now);
        speakerRepository.Seed([speaker]);
        SpeakerTurn validTurn = SpeakerTurn.Create(context.Project.Id, speaker.Id, 0.1d, 0.9d);
        StageRunRecord olderDiarizationRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Diarization, now.AddMinutes(-3))
            .Complete(now.AddMinutes(-3));
        StageRunRecord newerDiarizationRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Diarization, now.AddMinutes(-2))
            .Complete(now.AddMinutes(-2));
        await writer.WriteDiarizationArtifactAsync(
            new DiarizationArtifactWriteRequest
            {
                ProjectId = context.Project.Id,
                MediaAsset = context.MediaAsset,
                Speakers = [speaker],
                Turns = [validTurn],
                StageRunId = olderDiarizationRun.Id,
                VadStageRunId = olderVadRun.Id,
            },
            TestContext.Current.CancellationToken);
        await writer.WriteDiarizationArtifactAsync(
            new DiarizationArtifactWriteRequest
            {
                ProjectId = context.Project.Id,
                MediaAsset = context.MediaAsset,
                Speakers = [speaker],
                Turns = [SpeakerTurn.Create(context.Project.Id, speaker.Id, 0.1d, 0.9d)],
                StageRunId = newerDiarizationRun.Id,
                VadStageRunId = newerVadRun.Id,
            },
            TestContext.Current.CancellationToken);
        await SetArtifactCreatedAtAsync(mediaRepository, ArtifactKind.DiarizationResult, olderDiarizationRun.Id, now.AddMinutes(-3));
        await SetArtifactCreatedAtAsync(mediaRepository, ArtifactKind.DiarizationResult, newerDiarizationRun.Id, now.AddMinutes(-1));
        string newerPath = ProjectArtifactPaths.GetDiarizationResultRelativePath(newerDiarizationRun.Id);
        string speakerJson = System.Text.Json.JsonSerializer.Serialize(speaker);
        string turnJson = System.Text.Json.JsonSerializer.Serialize(validTurn);
        string speakersJson = nullSpeakers
            ? "null"
            : nullSpeakerEntry
                ? $"[{speakerJson},null]"
                : $"[{speakerJson}]";
        string turnsJson = nullTurns
            ? "null"
            : nullTurnEntry
                ? $"[{turnJson},null]"
                : $"[{turnJson}]";
        artifactStore.Seed(
            newerPath,
            System.Text.Encoding.UTF8.GetBytes(
                $$"""
                {"StageRunId":"{{newerDiarizationRun.Id}}","Speakers":{{speakersJson}},"Turns":{{turnsJson}},"CreatedAtUtc":"{{now:O}}","VadStageRunId":"{{newerVadRun.Id}}"}
                """));

        DiarizationResult? result = await writer.TryReadDiarizationResultAsync(
            context.Project.Id,
            newerVadRun.Id,
            regions,
            currentVadAudio,
            TestContext.Current.CancellationToken);

        Assert.NotNull(result);
        Assert.Equal(speaker.Id, Assert.Single(result.Speakers).Id);
        Assert.NotNull(Assert.Single(result.Turns));
    }

    [Fact]
    public async Task GenerateTranscriptStageAsync_asr_recovers_nested_overlapping_turns_without_throwing()
    {
        var transcriptionEngine = new MultiRegionTranscriptionEngine();
        var speakerRepository = new FakeSpeakerRepository();
        FakeArtifactStore artifactStore = CreateArtifactStoreWithAudio();
        var stageRunStore = new FakeProjectStageRunStore();
        (TranscriptGenerationService service, TranscriptArtifactWriter artifactWriter, _) = CreateMinimalService(
            transcriptionEngine,
            stageRunStore: stageRunStore,
            artifactStore: artifactStore,
            speakerRepository: speakerRepository);
        TranscriptGenerationContext context = CreateContext(durationSeconds: 24.5d);
        DateTimeOffset now = DateTimeOffset.UtcNow;
        const string sharedVadSha256 = "ed5ae9e715969f51fc330fdb2912c1e0b2f7c86642890e59c4bfc8c32e21f66c";
        ProjectArtifact diarizationVadAudio = context.NormalizedAudioArtifact with
        {
            Id = Guid.NewGuid(),
            Sha256 = sharedVadSha256,
        };
        ProjectArtifact asrVadAudio = context.NormalizedAudioArtifact with
        {
            Id = Guid.NewGuid(),
            Sha256 = sharedVadSha256,
        };
        TranscriptAudioRoutingPlan asrRoutingPlan = TranscriptAudioRoutingPlan.Raw(
            asrVadAudio,
            SpeechAudioSourceKind.FullMix);
        SpeechRegion[] regions = [new(0, 0.0d, 20.0d)];
        StageRunRecord diarizationVadRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Vad, now.AddSeconds(-2))
            .Complete(now.AddSeconds(-2));
        StageRunRecord refreshedVadRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Vad, now)
            .Complete(now);
        await stageRunStore.CreateAsync(diarizationVadRun, TestContext.Current.CancellationToken);
        await stageRunStore.CreateAsync(refreshedVadRun, TestContext.Current.CancellationToken);
        await artifactWriter.WriteSpeechRegionsArtifactAsync(
            new SpeechRegionsArtifactWriteRequest(
                context.Project,
                context.MediaAsset,
                regions,
                diarizationVadRun,
                diarizationVadAudio),
            TestContext.Current.CancellationToken);
        await artifactWriter.WriteSpeechRegionsArtifactAsync(
            new SpeechRegionsArtifactWriteRequest(
                context.Project,
                context.MediaAsset,
                regions,
                refreshedVadRun,
                asrVadAudio),
            TestContext.Current.CancellationToken);

        ProjectSpeaker speakerOne = ProjectSpeaker.Create(context.Project.Id, "Speaker 1", now);
        ProjectSpeaker speakerTwo = ProjectSpeaker.Create(context.Project.Id, "Speaker 2", now.AddMilliseconds(1));
        ProjectSpeaker speakerThree = ProjectSpeaker.Create(context.Project.Id, "Speaker 3", now.AddMilliseconds(2));
        speakerRepository.Seed([speakerOne, speakerTwo, speakerThree]);
        await artifactWriter.WriteDiarizationArtifactAsync(
            new DiarizationArtifactWriteRequest
            {
                ProjectId = context.Project.Id,
                MediaAsset = context.MediaAsset,
                Speakers = [speakerOne, speakerTwo, speakerThree],
                Turns =
                [
                    SpeakerTurn.Create(context.Project.Id, speakerOne.Id, 0d, 20d),
                    SpeakerTurn.Create(context.Project.Id, speakerTwo.Id, 1d, 5d),
                    SpeakerTurn.Create(context.Project.Id, speakerThree.Id, 2d, 3d),
                ],
                StageRunId = Guid.NewGuid(),
                VadStageRunId = diarizationVadRun.Id
            },
            TestContext.Current.CancellationToken);

        await service.GenerateTranscriptStageAsync(
            context.Project,
            context.MediaAsset,
            context.NormalizedAudioArtifact,
            asrRoutingPlan,
            StageNames.Asr,
            enableSpeakerDiarization: true,
            InferenceModelPreferences.Empty,
            TestContext.Current.CancellationToken);

        Assert.NotEmpty(transcriptionEngine.ReceivedRegions);
        Assert.True(
            transcriptionEngine.ReceivedRegions.Sum(static region => region.EndSeconds - region.StartSeconds) >= 20d);
    }

    [Fact]
    public async Task GenerateTranscriptStageAsync_asr_skips_historical_snapshot_with_null_regions()
    {
        var transcriptionEngine = new MultiRegionTranscriptionEngine();
        var speakerRepository = new FakeSpeakerRepository();
        FakeArtifactStore artifactStore = CreateArtifactStoreWithAudio();
        var stageRunStore = new FakeProjectStageRunStore();
        (TranscriptGenerationService service, TranscriptArtifactWriter artifactWriter, _) = CreateMinimalService(
            transcriptionEngine,
            stageRunStore: stageRunStore,
            artifactStore: artifactStore,
            speakerRepository: speakerRepository);
        TranscriptGenerationContext context = CreateContext();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        const string sharedVadSha256 = "ed5ae9e715969f51fc330fdb2912c1e0b2f7c86642890e59c4bfc8c32e21f66c";
        ProjectArtifact diarizationVadAudio = context.NormalizedAudioArtifact with
        {
            Id = Guid.NewGuid(),
            Sha256 = sharedVadSha256,
        };
        ProjectArtifact asrVadAudio = context.NormalizedAudioArtifact with
        {
            Id = Guid.NewGuid(),
            Sha256 = sharedVadSha256,
        };
        TranscriptAudioRoutingPlan asrRoutingPlan = TranscriptAudioRoutingPlan.Raw(
            asrVadAudio,
            SpeechAudioSourceKind.FullMix);
        StageRunRecord diarizationVadRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Vad, now.AddSeconds(-2))
            .Complete(now.AddSeconds(-2));
        StageRunRecord refreshedVadRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Vad, now)
            .Complete(now);
        await stageRunStore.CreateAsync(diarizationVadRun, TestContext.Current.CancellationToken);
        await stageRunStore.CreateAsync(refreshedVadRun, TestContext.Current.CancellationToken);
        await artifactWriter.WriteSpeechRegionsArtifactAsync(
            new SpeechRegionsArtifactWriteRequest(
                context.Project,
                context.MediaAsset,
                [new SpeechRegion(0, 0.6d, 0.9d)],
                diarizationVadRun,
                diarizationVadAudio),
            TestContext.Current.CancellationToken);
        artifactStore.Seed(
            ProjectArtifactPaths.GetSpeechRegionsRelativePath(diarizationVadRun.Id),
            System.Text.Encoding.UTF8.GetBytes(
                $$"""
                {"StageRunId":"{{diarizationVadRun.Id}}","Regions":[null],"GeneratedAtUtc":"{{now:O}}"}
                """));
        await artifactWriter.WriteSpeechRegionsArtifactAsync(
            new SpeechRegionsArtifactWriteRequest(
                context.Project,
                context.MediaAsset,
                [new SpeechRegion(0, 0.1d, 0.3d)],
                refreshedVadRun,
                asrVadAudio),
            TestContext.Current.CancellationToken);

        ProjectSpeaker speaker = ProjectSpeaker.Create(context.Project.Id, "Speaker 1", now);
        speakerRepository.Seed([speaker]);
        await artifactWriter.WriteDiarizationArtifactAsync(
            new DiarizationArtifactWriteRequest
            {
                ProjectId = context.Project.Id,
                MediaAsset = context.MediaAsset,
                Speakers = [speaker],
                Turns = [SpeakerTurn.Create(context.Project.Id, speaker.Id, 0.6d, 0.9d)],
                StageRunId = Guid.NewGuid(),
                VadStageRunId = diarizationVadRun.Id
            },
            TestContext.Current.CancellationToken);

        await service.GenerateTranscriptStageAsync(
            context.Project,
            context.MediaAsset,
            context.NormalizedAudioArtifact,
            asrRoutingPlan,
            StageNames.Asr,
            enableSpeakerDiarization: true,
            InferenceModelPreferences.Empty,
            TestContext.Current.CancellationToken);

        SpeechRegion received = Assert.Single(transcriptionEngine.ReceivedRegions);
        Assert.Equal(0.1d, received.StartSeconds, 6);
        Assert.Equal(0.3d, received.EndSeconds, 6);
    }

    [Fact]
    public async Task TryReadSpeechRegionsSnapshotForStageRunAsync_rejects_document_from_another_run()
    {
        var artifactStore = new FakeArtifactStore();
        var mediaRepository = new FakeMediaAssetRepository();
        var writer = new TranscriptArtifactWriter(
            artifactStore,
            new FakeFileFingerprintService(new FileFingerprint("hash", 1, DateTimeOffset.UtcNow)),
            mediaRepository);
        TranscriptGenerationContext context = CreateContext();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        SpeechRegion[] regions = [new(0, 0.1d, 0.9d)];
        StageRunRecord vadRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Vad, now)
            .Complete(now);
        await writer.WriteSpeechRegionsArtifactAsync(
            new SpeechRegionsArtifactWriteRequest(
                context.Project,
                context.MediaAsset,
                regions,
                vadRun,
                context.NormalizedAudioArtifact),
            TestContext.Current.CancellationToken);
        artifactStore.Seed(
            ProjectArtifactPaths.GetSpeechRegionsRelativePath(vadRun.Id),
            System.Text.Encoding.UTF8.GetBytes(
                $$"""
                {"StageRunId":"{{Guid.NewGuid()}}","Regions":[{"Index":0,"StartSeconds":0.1,"EndSeconds":0.9}],"GeneratedAtUtc":"{{now:O}}"}
                """));

        SpeechRegionsArtifactSnapshot? snapshot = await writer.TryReadSpeechRegionsSnapshotForStageRunAsync(
            context.Project.Id,
            vadRun.Id,
            context.NormalizedAudioArtifact,
            TestContext.Current.CancellationToken);

        Assert.Null(snapshot);
    }

    private static Task SetArtifactCreatedAtAsync(
        FakeMediaAssetRepository mediaRepository,
        ArtifactKind kind,
        Guid stageRunId,
        DateTimeOffset createdAtUtc)
    {
        ProjectArtifact artifact = mediaRepository.Artifacts.Single(
            candidate => candidate.Kind == kind && candidate.StageRunId == stageRunId);
        return mediaRepository.SaveArtifactAsync(
            artifact with { CreatedAtUtc = createdAtUtc },
            TestContext.Current.CancellationToken);
    }

    [Fact]
    public async Task GenerateTranscriptStageAsync_asr_uses_latest_vad_snapshot_when_audio_artifact_id_refreshed()
    {
        var detector = new FakeSpeechRegionDetector();
        detector.SetException(new InvalidOperationException("VAD should not rerun for a matching source hash."));
        var transcriptionEngine = new MultiRegionTranscriptionEngine();
        FakeArtifactStore artifactStore = CreateArtifactStoreWithAudio();
        var stageRunStore = new FakeProjectStageRunStore();
        (TranscriptGenerationService service, TranscriptArtifactWriter artifactWriter, _) = CreateMinimalService(
            transcriptionEngine,
            stageRunStore: stageRunStore,
            vadDetector: detector,
            artifactStore: artifactStore);
        TranscriptGenerationContext context = CreateContext();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        const string sharedVadSha256 = "ed5ae9e715969f51fc330fdb2912c1e0b2f7c86642890e59c4bfc8c32e21f66c";
        ProjectArtifact historicalVadAudio = context.NormalizedAudioArtifact with
        {
            Id = Guid.NewGuid(),
            Sha256 = sharedVadSha256,
        };
        ProjectArtifact refreshedVadAudio = context.NormalizedAudioArtifact with
        {
            Id = Guid.NewGuid(),
            Sha256 = sharedVadSha256,
        };
        TranscriptAudioRoutingPlan asrRoutingPlan = TranscriptAudioRoutingPlan.Raw(
            refreshedVadAudio,
            SpeechAudioSourceKind.FullMix);
        SpeechRegion[] regions =
        [
            new(0, 0.35d, 0.77d),
            new(1, 1.0d, 2.5d),
        ];
        StageRunRecord vadRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Vad, now)
            .Complete(now);
        await stageRunStore.CreateAsync(vadRun, TestContext.Current.CancellationToken);
        await artifactWriter.WriteSpeechRegionsArtifactAsync(
            new SpeechRegionsArtifactWriteRequest(
                context.Project,
                context.MediaAsset,
                regions,
                vadRun,
                historicalVadAudio),
            TestContext.Current.CancellationToken);

        await service.GenerateTranscriptStageAsync(
            context.Project,
            context.MediaAsset,
            context.NormalizedAudioArtifact,
            asrRoutingPlan,
            StageNames.Asr,
            enableSpeakerDiarization: false,
            InferenceModelPreferences.Empty,
            TestContext.Current.CancellationToken);

        Assert.Equal(0, detector.DetectCallCount);
        Assert.Equal(regions, transcriptionEngine.ReceivedRegions);
    }

    [Theory]
    [InlineData("generated-vad:source-audio=11111111-1111-1111-1111-111111111111:source-sha256=ed5ae9e715969f51fc330fdb2912c1e0b2f7c86642890e59c4bfc8c32e21f66c", "ed5ae9e715969f51fc330fdb2912c1e0b2f7c86642890e59c4bfc8c32e21f66c")]
    [InlineData("generated-vad:source-audio=11111111-1111-1111-1111-111111111111:source-sha256=ed5ae9e715969f51fc330fdb2912c1e0b2f7c86642890e59c4bfc8c32e21f66c:version=2", "ed5ae9e715969f51fc330fdb2912c1e0b2f7c86642890e59c4bfc8c32e21f66c")]
    [InlineData("generated-vad:source-audio=11111111-1111-1111-1111-111111111111:source-sha256=short", null)]
    public void GetSpeechRegionsSourceSha256FromProvenance_extracts_exact_sha256(string provenance, string? expected)
    {
        Assert.Equal(expected, TranscriptArtifactWriter.GetSpeechRegionsSourceSha256FromProvenance(provenance));
    }

    [Fact]
    public async Task GenerateTranscriptStageAsync_asr_ignores_diarization_when_vad_timeline_changed()
    {
        var transcriptionEngine = new MultiRegionTranscriptionEngine();
        var speakerRepository = new FakeSpeakerRepository();
        FakeArtifactStore artifactStore = CreateArtifactStoreWithAudio();
        var stageRunStore = new FakeProjectStageRunStore();
        (TranscriptGenerationService service, TranscriptArtifactWriter artifactWriter, FakeTranscriptRepository transcriptRepository) = CreateMinimalService(
            transcriptionEngine,
            stageRunStore: stageRunStore,
            artifactStore: artifactStore,
            speakerRepository: speakerRepository);
        TranscriptGenerationContext context = CreateContext();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        const string sharedVadSha256 = "ed5ae9e715969f51fc330fdb2912c1e0b2f7c86642890e59c4bfc8c32e21f66c";
        ProjectArtifact diarizationVadAudio = context.NormalizedAudioArtifact with
        {
            Id = Guid.NewGuid(),
            Sha256 = sharedVadSha256,
        };
        ProjectArtifact asrVadAudio = context.NormalizedAudioArtifact with
        {
            Id = Guid.NewGuid(),
            Sha256 = sharedVadSha256,
        };
        TranscriptAudioRoutingPlan asrRoutingPlan = TranscriptAudioRoutingPlan.Raw(
            asrVadAudio,
            SpeechAudioSourceKind.FullMix);
        StageRunRecord diarizationVadRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Vad, now.AddSeconds(-2))
            .Complete(now.AddSeconds(-2));
        StageRunRecord refreshedVadRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Vad, now)
            .Complete(now);
        await stageRunStore.CreateAsync(diarizationVadRun, TestContext.Current.CancellationToken);
        await stageRunStore.CreateAsync(refreshedVadRun, TestContext.Current.CancellationToken);
        await artifactWriter.WriteSpeechRegionsArtifactAsync(
            new SpeechRegionsArtifactWriteRequest(
                context.Project,
                context.MediaAsset,
                [new SpeechRegion(0, 0.6d, 0.9d)],
                diarizationVadRun,
                diarizationVadAudio),
            TestContext.Current.CancellationToken);
        await artifactWriter.WriteSpeechRegionsArtifactAsync(
            new SpeechRegionsArtifactWriteRequest(
                context.Project,
                context.MediaAsset,
                [new SpeechRegion(0, 0.1d, 0.3d)],
                refreshedVadRun,
                asrVadAudio),
            TestContext.Current.CancellationToken);

        ProjectSpeaker defaultSpeaker = ProjectSpeaker.Create(context.Project.Id, "Default speaker", now.AddSeconds(-1));
        var speakerOne = ProjectSpeaker.Create(context.Project.Id, "Speaker 1", now);
        var speakerTwo = ProjectSpeaker.Create(context.Project.Id, "Speaker 2", now.AddMilliseconds(1));
        speakerRepository.Seed([defaultSpeaker, speakerOne, speakerTwo]);
        await artifactWriter.WriteDiarizationArtifactAsync(
            new DiarizationArtifactWriteRequest
            {
                ProjectId = context.Project.Id,
                MediaAsset = context.MediaAsset,
                Speakers = [speakerOne, speakerTwo],
                Turns =
                [
                    SpeakerTurn.Create(context.Project.Id, speakerOne.Id, 0.6d, 0.7d),
                    SpeakerTurn.Create(context.Project.Id, speakerTwo.Id, 0.75d, 0.9d),
                ],
                StageRunId = Guid.NewGuid(),
                VadStageRunId = diarizationVadRun.Id
            },
            TestContext.Current.CancellationToken);

        await service.GenerateTranscriptStageAsync(
            context.Project,
            context.MediaAsset,
            context.NormalizedAudioArtifact,
            asrRoutingPlan,
            StageNames.Asr,
            enableSpeakerDiarization: true,
            InferenceModelPreferences.Empty,
            TestContext.Current.CancellationToken);

        TranscriptRevision revision = Assert.Single(transcriptRepository.Revisions);
        IReadOnlyList<TranscriptSegment> saved = await transcriptRepository.GetSegmentsAsync(
            revision.Id,
            TestContext.Current.CancellationToken);
        Assert.Single(saved);
        Guid assignedSpeaker = Assert.Single(
            saved.Select(static segment => segment.SpeakerId ?? Guid.Empty).Distinct());
        Assert.NotEqual(Guid.Empty, assignedSpeaker);
        Assert.NotEqual(speakerOne.Id, assignedSpeaker);
        Assert.NotEqual(speakerTwo.Id, assignedSpeaker);
    }

    [Fact]
    public async Task GenerateTranscriptStageAsync_text_refinement_rejects_raw_asr_from_another_audio_route()
    {
        FakeArtifactStore artifactStore = CreateArtifactStoreWithAudio();
        (TranscriptGenerationService service, TranscriptArtifactWriter artifactWriter, _) = CreateMinimalService(
            artifactStore: artifactStore);
        TranscriptGenerationContext context = CreateContext();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        StageRunRecord vadRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Vad, now)
            .Complete(now);
        await artifactWriter.WriteSpeechRegionsArtifactAsync(
            new SpeechRegionsArtifactWriteRequest(
                context.Project,
                context.MediaAsset,
                [new SpeechRegion(0, 0.1d, 0.3d)],
                vadRun,
                context.AudioRoutingPlan.VadAudioArtifact),
            TestContext.Current.CancellationToken);
        var staleAsrRun = StageRunRecord.Start(context.Project.Id, StageNames.Asr, now.AddSeconds(1)).Complete(now.AddSeconds(1));
        await artifactWriter.WriteRawAsrTranscriptArtifactAsync(
            new RawAsrTranscriptArtifactWriteRequest
            {
                ProjectId = context.Project.Id,
                MediaAsset = context.MediaAsset,
                Segments = [new RecognizedTranscriptSegment(0, 0.1d, 0.3d, "stale audio", "en")],
                StageRunId = staleAsrRun.Id,
                Lineage = RawAsrTranscriptArtifactLineage.Create(
                    context.AudioRoutingPlan.AsrAudioArtifact with { Id = Guid.NewGuid() },
                    context.AudioRoutingPlan.VadAudioArtifact,
                    vadRun.Id)
            },
            TestContext.Current.CancellationToken);

        InvalidOperationException error = await Assert.ThrowsAsync<InvalidOperationException>(() =>
            service.GenerateTranscriptStageAsync(
                context.Project,
                context.MediaAsset,
                context.NormalizedAudioArtifact,
                context.AudioRoutingPlan,
                StageNames.TextRefinementAsr,
                enableSpeakerDiarization: false,
                new InferenceModelPreferences(EnableAsrTextRefinement: true),
                TestContext.Current.CancellationToken));

        Assert.Contains("Run the ASR stage first", error.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task GenerateTranscriptStageAsync_disabled_text_refinement_does_not_prepare_vad()
    {
        var detector = new FakeSpeechRegionDetector();
        var stageRunStore = new FakeProjectStageRunStore();
        FakeArtifactStore artifactStore = CreateArtifactStoreWithAudio();
        (TranscriptGenerationService service, _, _) = CreateMinimalService(
            stageRunStore: stageRunStore,
            vadDetector: detector,
            artifactStore: artifactStore);
        TranscriptGenerationContext context = CreateContext();

        await service.GenerateTranscriptStageAsync(
            context.Project,
            context.MediaAsset,
            context.NormalizedAudioArtifact,
            context.AudioRoutingPlan,
            StageNames.TextRefinementAsr,
            enableSpeakerDiarization: false,
            InferenceModelPreferences.Empty,
            TestContext.Current.CancellationToken);

        Assert.Equal(0, detector.DetectCallCount);
        Assert.Empty(stageRunStore.All);
    }

    [Fact]
    public async Task GenerateTranscriptStageAsync_asr_short_audio_fallback_ignores_existing_diarization_plan()
    {
        var transcriptionEngine = new SegmentReturningTranscriptionEngine();
        var stageRunStore = new FakeProjectStageRunStore();
        (TranscriptGenerationService service, TranscriptArtifactWriter artifactWriter, _) = CreateMinimalService(
            transcriptionEngine,
            stageRunStore: stageRunStore);
        TranscriptGenerationContext context = CreateContext();
        Guid emptyVadRunId = await SeedEmptyVadAndStaleDiarizationAsync(
            context,
            artifactWriter,
            stageRunStore,
            TestContext.Current.CancellationToken);

        await service.GenerateTranscriptStageAsync(
            context.Project,
            context.MediaAsset,
            context.NormalizedAudioArtifact,
            context.AudioRoutingPlan,
            StageNames.Asr,
            enableSpeakerDiarization: false,
            InferenceModelPreferences.Empty,
            TestContext.Current.CancellationToken);

        SpeechRegion fallbackRegion = Assert.Single(transcriptionEngine.ReceivedRegions);
        Assert.Equal(0, fallbackRegion.Index);
        Assert.Equal(0d, fallbackRegion.StartSeconds);
        Assert.Equal(context.MediaAsset.DurationSeconds, fallbackRegion.EndSeconds);

        await AssertRawAsrLineageUsesShortAudioFallbackAsync(
            context,
            artifactWriter,
            emptyVadRunId,
            TestContext.Current.CancellationToken);
    }

    private static async Task<Guid> SeedEmptyVadAndStaleDiarizationAsync(
        TranscriptGenerationContext context,
        TranscriptArtifactWriter artifactWriter,
        FakeProjectStageRunStore stageRunStore,
        CancellationToken cancellationToken)
    {
        DateTimeOffset now = DateTimeOffset.UtcNow;
        StageRunRecord emptyVadRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Vad, now)
            .Complete(now);
        await stageRunStore.CreateAsync(emptyVadRun, cancellationToken);
        await artifactWriter.WriteSpeechRegionsArtifactAsync(
            new SpeechRegionsArtifactWriteRequest(
                context.Project,
                context.MediaAsset,
                [],
                emptyVadRun,
                context.AudioRoutingPlan.VadAudioArtifact),
            cancellationToken);

        ProjectSpeaker speaker = ProjectSpeaker.Create(context.Project.Id, "Existing speaker", now);
        SpeakerTurn staleTurn = SpeakerTurn.Create(
            context.Project.Id,
            speaker.Id,
            startSeconds: 0.25d,
            endSeconds: 0.75d);
        await artifactWriter.WriteDiarizationArtifactAsync(
            new DiarizationArtifactWriteRequest
            {
                ProjectId = context.Project.Id,
                MediaAsset = context.MediaAsset,
                Speakers = [speaker],
                Turns = [staleTurn],
                StageRunId = Guid.NewGuid()
            },
            cancellationToken);
        return emptyVadRun.Id;
    }

    private static async Task AssertRawAsrLineageUsesShortAudioFallbackAsync(
        TranscriptGenerationContext context,
        TranscriptArtifactWriter artifactWriter,
        Guid emptyVadRunId,
        CancellationToken cancellationToken)
    {
        RawAsrTranscriptArtifactLineage fallbackLineage = RawAsrTranscriptArtifactLineage.Create(
            context.AudioRoutingPlan.AsrAudioArtifact,
            context.AudioRoutingPlan.VadAudioArtifact,
            null);
        RawAsrTranscriptArtifact? fallbackTranscript = await artifactWriter.TryReadRawAsrTranscriptAsync(
            new RawAsrTranscriptArtifactReadRequest
            {
                ProjectId = context.Project.Id,
                Lineage = fallbackLineage
            },
            cancellationToken);
        Assert.NotNull(fallbackTranscript);

        RawAsrTranscriptArtifact? staleVadTranscript = await artifactWriter.TryReadRawAsrTranscriptAsync(
            new RawAsrTranscriptArtifactReadRequest
            {
                ProjectId = context.Project.Id,
                Lineage = fallbackLineage with { VadStageRunId = emptyVadRunId }
            },
            cancellationToken);
        Assert.Null(staleVadTranscript);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task GenerateTranscriptStageAsync_asr_polish_stage_run_reflects_flag(bool enableAsrTextRefinement)
    {
        var stageRunStore = new FakeProjectStageRunStore();
        var transcriptionEngine = new SegmentReturningTranscriptionEngine();
        (TranscriptGenerationService service, TranscriptArtifactWriter localArtifactWriter, _) =
            CreateMinimalService(transcriptionEngine: transcriptionEngine, stageRunStore: stageRunStore);
        TranscriptGenerationContext context = CreateContext();
        StageRunRecord vadRun = StageRunRecord
            .Start(context.Project.Id, StageNames.Vad, DateTimeOffset.UtcNow)
            .Complete(DateTimeOffset.UtcNow);
        await stageRunStore.CreateAsync(vadRun, TestContext.Current.CancellationToken);

        await localArtifactWriter.WriteSpeechRegionsArtifactAsync(
            new SpeechRegionsArtifactWriteRequest(
                context.Project,
                context.MediaAsset,
                [new SpeechRegion(0, 0.0d, 1.0d)],
                vadRun,
                context.AudioRoutingPlan.VadAudioArtifact),
            TestContext.Current.CancellationToken);

        await service.GenerateTranscriptStageAsync(
            context.Project,
            context.MediaAsset,
            context.NormalizedAudioArtifact,
            context.AudioRoutingPlan,
            StageNames.Asr,
            enableSpeakerDiarization: false,
            new InferenceModelPreferences(EnableAsrTextRefinement: enableAsrTextRefinement),
            TestContext.Current.CancellationToken);

        StageRunRecord? polishRun = stageRunStore.All
            .FirstOrDefault(run => string.Equals(run.StageName, StageNames.TextRefinementAsr, StringComparison.OrdinalIgnoreCase));
        if (enableAsrTextRefinement)
        {
            Assert.NotNull(polishRun);
            Assert.Equal(StageRunStatus.Completed, polishRun.Status);
        }
        else
        {
            Assert.Null(polishRun);
        }
    }

    private (TranscriptGenerationService Service, TranscriptArtifactWriter ArtifactWriter, FakeTranscriptRepository TranscriptRepository) CreateMinimalService(
        IAudioTranscriptionEngine? transcriptionEngine = null,
        FakeProjectStageRunStore? stageRunStore = null,
        FakeSpeechRegionDetector? vadDetector = null,
        FakeArtifactStore? artifactStore = null,
        FakeTranscriptRepository? transcriptRepository = null,
        FakeSpeakerRepository? speakerRepository = null)
    {
        artifactStore ??= new FakeArtifactStore();
        var mediaRepository = new FakeMediaAssetRepository();
        stageRunStore ??= new FakeProjectStageRunStore();
        speakerRepository ??= new FakeSpeakerRepository();
        var artifactWriter = new TranscriptArtifactWriter(
            artifactStore,
            new FakeFileFingerprintService(new FileFingerprint("hash", 1, DateTimeOffset.UtcNow)),
            mediaRepository,
            speakerRepository);
        transcriptRepository ??= new FakeTranscriptRepository();
        var asrHandler = new AsrStageHandler(transcriptionEngine ?? new StubAudioTranscriptionEngine(), stageRunStore);
        var speakerAssignmentService = new SpeakerAssignmentService(
            speakerRepository,
            transcriptRepository,
            new SegmentEditingService(transcriptRepository, new FakeTtsTakeRepository(), artifactWriter),
            artifactStore,
            stageRunStore,
            new FakeDiarizationEngine(),
            new SpeakerReferenceClipService(
                artifactStore,
                new StubAudioClipExtractor(),
                new FakeFileFingerprintService(new FileFingerprint("hash", 1, DateTimeOffset.UtcNow)),
                mediaRepository,
                new FakeVoiceAssignmentRepository(),
                new FakeTtsTakeRepository(),
                new FakeReferenceClipAnalyzer(),
                new FakeReferenceClipTrimmer()),
            artifactWriter,
            new DiarizationStageHandler(
                new FakeDiarizationEngine(),
                new StubModelDownloader()));

        return (new TranscriptGenerationService(
            transcriptRepository,
            artifactStore,
            asrHandler,
            artifactWriter,
            new VadGenerationStage(
                new VadStageHandler(vadDetector ?? new FakeSpeechRegionDetector(), stageRunStore),
                artifactWriter,
                artifactStore),
            new FakeEnhancementStage(),
            new SpeakerDiarizationStage(
                speakerAssignmentService,
                artifactWriter,
                artifactStore,
                stageRunStore),
            new AsrGenerationStage(asrHandler, artifactStore, stageRunStore),
            new TextRefinementGenerationStage(
                new TextRefinementStageHandler(new FakeTextRefinementEngine(), stageRunStore),
                stageRunStore),
            new SpeakerAssignmentAndPersistenceStage(
                speakerAssignmentService,
                transcriptRepository,
                artifactWriter,
                artifactStore,
                stageRunStore),
            new FakePipelinePreFlightChecker(),
            stageRunStore,
            mediaRepository,
            speakerRepository), artifactWriter, transcriptRepository);
    }

    private FakeArtifactStore CreateArtifactStoreWithAudio()
    {
        var artifactStore = new FakeArtifactStore(tempRoot);
        artifactStore.Seed("artifacts/audio.wav", FakeWavHelper.MinimalPcm16(durationSeconds: 1.0));
        return artifactStore;
    }

    public void Dispose()
    {
        if (Directory.Exists(tempRoot))
        {
            Directory.Delete(tempRoot, recursive: true);
        }
    }

    private static TranscriptGenerationContext CreateContext(double durationSeconds = 1.0d)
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
            durationSeconds,
            HasAudio: true,
            HasVideo: true,
            now);
        var audioArtifact = new ProjectArtifact(
            Guid.NewGuid(),
            projectId,
            mediaAssetId,
            ArtifactKind.NormalizedAudio,
            "artifacts/audio.wav",
            "audio-hash",
            100,
            durationSeconds,
            16000,
            1,
            now);

        return new TranscriptGenerationContext(
            project,
            mediaAsset,
            audioArtifact,
            TranscriptAudioRoutingPlan.Raw(audioArtifact, SpeechAudioSourceKind.FullMix),
            enableSpeakerDiarization: false,
            sourceLanguage: "en");
    }

    private sealed class StubAudioTranscriptionEngine : IAudioTranscriptionEngine
    {
        public Task<IReadOnlyList<RecognizedTranscriptSegment>> TranscribeAsync(
            string normalizedAudioPath,
            IReadOnlyList<SpeechRegion> regions,
            CancellationToken cancellationToken) =>
            Task.FromResult<IReadOnlyList<RecognizedTranscriptSegment>>([]);
    }

    private sealed class CapturingTranscriptionEngine : IAudioTranscriptionEngine
    {
        public IReadOnlyList<SpeechRegion> ReceivedRegions { get; private set; } = [];

        public Task<IReadOnlyList<RecognizedTranscriptSegment>> TranscribeAsync(
            string normalizedAudioPath,
            IReadOnlyList<SpeechRegion> regions,
            CancellationToken cancellationToken)
        {
            ReceivedRegions = [.. regions];
            return Task.FromResult<IReadOnlyList<RecognizedTranscriptSegment>>([]);
        }
    }

    private sealed class MultiRegionTranscriptionEngine : IAudioTranscriptionEngine
    {
        public IReadOnlyList<SpeechRegion> ReceivedRegions { get; private set; } = [];

        public Task<IReadOnlyList<RecognizedTranscriptSegment>> TranscribeAsync(
            string normalizedAudioPath,
            IReadOnlyList<SpeechRegion> regions,
            CancellationToken cancellationToken)
        {
            ReceivedRegions = [.. regions];
            List<RecognizedTranscriptSegment> segments = regions
                .OrderBy(static region => region.Index)
                .Select(static region => new RecognizedTranscriptSegment(
                    region.Index,
                    region.StartSeconds,
                    region.EndSeconds,
                    $"segment-{region.Index}",
                    "en",
                    []))
                .ToList();
            return Task.FromResult<IReadOnlyList<RecognizedTranscriptSegment>>(segments);
        }
    }

    private sealed class SegmentReturningTranscriptionEngine : IAudioTranscriptionEngine
    {
        public IReadOnlyList<SpeechRegion> ReceivedRegions { get; private set; } = [];

        public Task<IReadOnlyList<RecognizedTranscriptSegment>> TranscribeAsync(
            string normalizedAudioPath,
            IReadOnlyList<SpeechRegion> regions,
            CancellationToken cancellationToken)
        {
            ReceivedRegions = [.. regions];
            SpeechRegion region = regions.Single();
            return Task.FromResult<IReadOnlyList<RecognizedTranscriptSegment>>(
            [
                new RecognizedTranscriptSegment(
                    region.Index,
                    region.StartSeconds,
                    region.EndSeconds,
                    "Short audio fallback transcript.",
                    "en",
                    [])
            ]);
        }
    }

    private sealed class StubAudioClipExtractor : IAudioClipExtractor
    {
        public Task<AudioClipExtractionResult> ExtractAsync(
            string sourceWavePath,
            double startSeconds,
            double endSeconds,
            string destinationPath,
            CancellationToken cancellationToken) =>
            Task.FromResult(new AudioClipExtractionResult(destinationPath, endSeconds - startSeconds, 48000, 2));

        public Task<AudioClipExtractionResult> ExtractAsync(
            string sourceWavePath,
            IReadOnlyList<AudioClipRange> ranges,
            string destinationPath,
            CancellationToken cancellationToken) =>
            Task.FromResult(new AudioClipExtractionResult(
                destinationPath,
                ranges.Sum(static range => range.EndSeconds - range.StartSeconds),
                48000,
                2));
    }

    private sealed class StubModelDownloader : IModelDownloaderContract
    {
        public Task<bool> DownloadAsync(
            string modelId,
            string fileName,
            string destinationPath,
            IProgress<ModelDownloadProgress>? progress = null,
            CancellationToken cancellationToken = default,
            string? revision = null) =>
            Task.FromResult(true);

        public Task<bool> DownloadUriAsync(
            Uri sourceUri,
            string destinationPath,
            IProgress<ModelDownloadProgress>? progress = null,
            CancellationToken cancellationToken = default) =>
            Task.FromResult(true);

        public Task<bool> VerifyHashAsync(
            string filePath,
            string expectedHash,
            CancellationToken cancellationToken = default) =>
            Task.FromResult(true);
    }

    private sealed class FakeEnhancementStage : Trackdub.Application.Transcripts.Pipeline.ITranscriptGenerationStage
    {
        public string StageName => Trackdub.Domain.StageRuns.StageNames.SpeechEnhancement;

        public Task<Trackdub.Application.Transcripts.Pipeline.TranscriptGenerationContext> ExecuteAsync(
            Trackdub.Application.Transcripts.Pipeline.TranscriptGenerationContext context,
            CancellationToken cancellationToken,
            IProgress<Trackdub.Contracts.Pipeline.PipelineProgressEvent>? progress = null) =>
            Task.FromResult(context);
    }
}
