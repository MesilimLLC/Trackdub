using Trackdub.Application.Projects;
using Trackdub.Application.Transcripts;
using Trackdub.Application.Transcripts.Pipeline;
using Trackdub.Application.Transcripts.Stages;
using Trackdub.Contracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain.AudioQuality;
using Trackdub.Domain.Media;
using Trackdub.Domain.Projects;
using Trackdub.Domain.Speakers;
using Trackdub.Domain.StageRuns;
using Trackdub.Domain.Transcript;
using Trackdub.Contracts.Licensing;
using Trackdub.TestDoubles;

namespace Trackdub.Application.Tests;

public sealed class SpeakerAssignmentAndPersistenceStageTests
{
    [Fact]
    public async Task ExecuteAsync_seeds_asr_segment_stage_run_map_on_initial_transcript_completion()
    {
        var artifactStore = new FakeArtifactStore();
        var transcriptRepository = new FakeTranscriptRepository();
        var mediaAssetRepository = new FakeMediaAssetRepository();
        var fingerprintService = new FakeFileFingerprintService();
        var artifactWriter = new TranscriptArtifactWriter(artifactStore, fingerprintService, mediaAssetRepository);
        var speakerAssignmentService = new SpeakerAssignmentService(
            new FakeSpeakerRepository(),
            transcriptRepository,
            new SegmentEditingService(transcriptRepository, new FakeTtsTakeRepository(), artifactWriter),
            artifactStore,
            new FakeProjectStageRunStore(),
            new FakeDiarizationEngine(),
            new SpeakerReferenceClipService(
                artifactStore,
                new FakeAudioClipExtractor(),
                fingerprintService,
                mediaAssetRepository,
                new FakeVoiceAssignmentRepository(),
                new FakeTtsTakeRepository(),
                new FakeReferenceClipAnalyzer(),
                new FakeReferenceClipTrimmer()),
            artifactWriter,
            new DiarizationStageHandler(
                new FakeDiarizationEngine(),
                new WritingModelDownloader(),
                modelCacheRoot: Path.Join(Path.GetTempPath(), "trackdub-tests", Guid.NewGuid().ToString("N")),
                expectedSha256: SortFormerTestFixtures.ExpectedSha256));
        var stageRunStore = new FakeProjectStageRunStore();
        var stage = new SpeakerAssignmentAndPersistenceStage(
            speakerAssignmentService,
            transcriptRepository,
            artifactWriter,
            artifactStore,
            stageRunStore);

        TranscriptGenerationContext context = CreateContext();
        Guid asrStageRunId = context.AsrResult!.StageRun.Id;
        await artifactStore.WriteJsonAsync(
            ProjectArtifactPaths.ManifestRelativePath,
            ProjectManifest.FromProject(context.Project),
            TestContext.Current.CancellationToken);

        await stage.ExecuteAsync(context, TestContext.Current.CancellationToken);

        ProjectManifest? manifest = await artifactStore.ReadJsonAsync<ProjectManifest>(
            ProjectArtifactPaths.ManifestRelativePath,
            TestContext.Current.CancellationToken);
        Assert.NotNull(manifest?.UiSettings?.SegmentStageRuns?.Asr);
        Assert.Equal(asrStageRunId, manifest.UiSettings.SegmentStageRuns.Asr[0]);
        Assert.Equal(asrStageRunId, manifest.UiSettings.SegmentStageRuns.Asr[1]);
    }

    [Fact]
    public async Task ExecuteAsync_skips_blank_asr_regions_instead_of_failing()
    {
        var artifactStore = new FakeArtifactStore();
        var transcriptRepository = new FakeTranscriptRepository();
        var mediaAssetRepository = new FakeMediaAssetRepository();
        var fingerprintService = new FakeFileFingerprintService();
        var artifactWriter = new TranscriptArtifactWriter(artifactStore, fingerprintService, mediaAssetRepository);
        var speakerAssignmentService = new SpeakerAssignmentService(
            new FakeSpeakerRepository(),
            transcriptRepository,
            new SegmentEditingService(transcriptRepository, new FakeTtsTakeRepository(), artifactWriter),
            artifactStore,
            new FakeProjectStageRunStore(),
            new FakeDiarizationEngine(),
            new SpeakerReferenceClipService(
                artifactStore,
                new FakeAudioClipExtractor(),
                fingerprintService,
                mediaAssetRepository,
                new FakeVoiceAssignmentRepository(),
                new FakeTtsTakeRepository(),
                new FakeReferenceClipAnalyzer(),
                new FakeReferenceClipTrimmer()),
            artifactWriter,
            new DiarizationStageHandler(
                new FakeDiarizationEngine(),
                new WritingModelDownloader(),
                modelCacheRoot: Path.Join(Path.GetTempPath(), "trackdub-tests", Guid.NewGuid().ToString("N")),
                expectedSha256: SortFormerTestFixtures.ExpectedSha256));
        var stage = new SpeakerAssignmentAndPersistenceStage(
            speakerAssignmentService,
            transcriptRepository,
            artifactWriter,
            artifactStore,
            new FakeProjectStageRunStore());

        TranscriptGenerationContext context = CreateContext(
        [
            new RecognizedTranscriptSegment(0, 0.0d, 2.0d, "Hello"),
            new RecognizedTranscriptSegment(1, 2.0d, 3.0d, "   "),
            new RecognizedTranscriptSegment(2, 3.0d, 4.0d, "World"),
        ]);
        var progress = new CollectingProgress();
        await artifactStore.WriteJsonAsync(
            ProjectArtifactPaths.ManifestRelativePath,
            ProjectManifest.FromProject(context.Project),
            TestContext.Current.CancellationToken);

        await stage.ExecuteAsync(context, TestContext.Current.CancellationToken, progress);

        TranscriptRevision revision = Assert.Single(transcriptRepository.Revisions);
        IReadOnlyList<TranscriptSegment> saved = await transcriptRepository.GetSegmentsAsync(
            revision.Id,
            TestContext.Current.CancellationToken);
        Assert.Equal(2, saved.Count);
        Assert.Equal("Hello", saved[0].Text);
        Assert.Equal("World", saved[1].Text);
        Assert.Equal(0, saved[0].SegmentIndex);
        Assert.Equal(2, saved[1].SegmentIndex);

        PipelineProgressEvent output = Assert.Single(progress.Events, e => e.OutputKind is not null);
        Assert.Equal(PipelineOutputKind.TranscriptSegmentPersisted, output.OutputKind);
        Assert.Equal(saved[0].SegmentIndex, output.ItemIndex);
        Assert.Equal(revision.Id, output.RevisionId);
        Assert.Equal(saved[0].Id, output.SegmentId);
    }

    [Fact]
    public async Task ExecuteAsync_assigns_speakers_by_turn_overlap_when_asr_has_more_segments_than_regions()
    {
        var artifactStore = new FakeArtifactStore();
        var transcriptRepository = new FakeTranscriptRepository();
        var mediaAssetRepository = new FakeMediaAssetRepository();
        var fingerprintService = new FakeFileFingerprintService();
        var artifactWriter = new TranscriptArtifactWriter(artifactStore, fingerprintService, mediaAssetRepository);
        var speakerAssignmentService = new SpeakerAssignmentService(
            new FakeSpeakerRepository(),
            transcriptRepository,
            new SegmentEditingService(transcriptRepository, new FakeTtsTakeRepository(), artifactWriter),
            artifactStore,
            new FakeProjectStageRunStore(),
            new FakeDiarizationEngine(),
            new SpeakerReferenceClipService(
                artifactStore,
                new FakeAudioClipExtractor(),
                fingerprintService,
                mediaAssetRepository,
                new FakeVoiceAssignmentRepository(),
                new FakeTtsTakeRepository(),
                new FakeReferenceClipAnalyzer(),
                new FakeReferenceClipTrimmer()),
            artifactWriter,
            new DiarizationStageHandler(
                new FakeDiarizationEngine(),
                new WritingModelDownloader(),
                modelCacheRoot: Path.Join(Path.GetTempPath(), "trackdub-tests", Guid.NewGuid().ToString("N")),
                expectedSha256: SortFormerTestFixtures.ExpectedSha256));
        var stage = new SpeakerAssignmentAndPersistenceStage(
            speakerAssignmentService,
            transcriptRepository,
            artifactWriter,
            artifactStore,
            new FakeProjectStageRunStore());

        Guid projectId = Guid.NewGuid();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        var speakerOne = ProjectSpeaker.Create(projectId, "Speaker 1", now);
        var speakerTwo = ProjectSpeaker.Create(projectId, "Speaker 2", now.AddMilliseconds(1));
        var diarization = new DiarizationResult(
            [speakerOne, speakerTwo],
            [
                SpeakerTurn.Create(projectId, speakerOne.Id, 0.319d, 7.418d),
                SpeakerTurn.Create(projectId, speakerTwo.Id, 7.737d, 13.002d),
                SpeakerTurn.Create(projectId, speakerTwo.Id, 13.799d, 24.328d),
            ]);
        TranscriptRegionPlan regionPlan = TranscriptWorkflowUtilities.BuildTranscriptRegionPlan(
            [new SpeechRegion(0, 0.0d, 24.5d)],
            diarization,
            durationSeconds: 24.5d);

        TranscriptGenerationContext context = CreateContext(
        [
            new RecognizedTranscriptSegment(0, 0.354d, 0.766d, "¿Qué es esto?"),
            new RecognizedTranscriptSegment(1, 1.0d, 2.5d, "Hola"),
            new RecognizedTranscriptSegment(2, 4.0d, 6.5d, "amiga"),
            new RecognizedTranscriptSegment(3, 8.0d, 10.0d, "Segunda voz"),
            new RecognizedTranscriptSegment(4, 11.0d, 12.5d, "continúa"),
            new RecognizedTranscriptSegment(5, 14.5d, 18.0d, "otra vez"),
        ]) with
        {
            DiarizationResult = diarization,
            RegionPlan = regionPlan,
        };

        await artifactStore.WriteJsonAsync(
            ProjectArtifactPaths.ManifestRelativePath,
            ProjectManifest.FromProject(context.Project),
            TestContext.Current.CancellationToken);

        TranscriptGenerationContext result = await stage.ExecuteAsync(
            context,
            TestContext.Current.CancellationToken);

        TranscriptRevision revision = Assert.Single(transcriptRepository.Revisions);
        IReadOnlyList<TranscriptSegment> saved = await transcriptRepository.GetSegmentsAsync(
            revision.Id,
            TestContext.Current.CancellationToken);
        Assert.Equal(6, saved.Count);
        Assert.All(saved.Take(3), segment => Assert.Equal(speakerOne.Id, segment.SpeakerId));
        Assert.All(saved.Skip(3), segment => Assert.Equal(speakerTwo.Id, segment.SpeakerId));
        Assert.Contains(saved, segment => segment.SpeakerId == speakerTwo.Id);
        Assert.False(saved.All(segment => segment.SpeakerId == speakerOne.Id));
        Assert.NotNull(result.SpeakerAssignment);
    }

    [Fact]
    public async Task ExecuteAsync_keeps_planned_speaker_when_asr_preserves_region_boundaries()
    {
        var artifactStore = new FakeArtifactStore();
        var transcriptRepository = new FakeTranscriptRepository();
        var mediaAssetRepository = new FakeMediaAssetRepository();
        var fingerprintService = new FakeFileFingerprintService();
        var artifactWriter = new TranscriptArtifactWriter(artifactStore, fingerprintService, mediaAssetRepository);
        var speakerAssignmentService = new SpeakerAssignmentService(
            new FakeSpeakerRepository(),
            transcriptRepository,
            new SegmentEditingService(transcriptRepository, new FakeTtsTakeRepository(), artifactWriter),
            artifactStore,
            new FakeProjectStageRunStore(),
            new FakeDiarizationEngine(),
            new SpeakerReferenceClipService(
                artifactStore,
                new FakeAudioClipExtractor(),
                fingerprintService,
                mediaAssetRepository,
                new FakeVoiceAssignmentRepository(),
                new FakeTtsTakeRepository(),
                new FakeReferenceClipAnalyzer(),
                new FakeReferenceClipTrimmer()),
            artifactWriter,
            new DiarizationStageHandler(
                new FakeDiarizationEngine(),
                new WritingModelDownloader(),
                modelCacheRoot: Path.Join(Path.GetTempPath(), "trackdub-tests", Guid.NewGuid().ToString("N")),
                expectedSha256: SortFormerTestFixtures.ExpectedSha256));
        var stage = new SpeakerAssignmentAndPersistenceStage(
            speakerAssignmentService,
            transcriptRepository,
            artifactWriter,
            artifactStore,
            new FakeProjectStageRunStore());

        Guid projectId = Guid.NewGuid();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        var speakerA = ProjectSpeaker.Create(projectId, "Speaker A", now);
        var speakerB = ProjectSpeaker.Create(projectId, "Speaker B", now.AddMilliseconds(1));
        var speakerC = ProjectSpeaker.Create(projectId, "Speaker C", now.AddMilliseconds(2));
        var diarization = new DiarizationResult(
            [speakerA, speakerB, speakerC],
            [
                SpeakerTurn.Create(projectId, speakerA.Id, 0d, 10d),
                SpeakerTurn.Create(projectId, speakerB.Id, 4d, 12d),
                SpeakerTurn.Create(projectId, speakerC.Id, 5d, 14d),
            ]);
        TranscriptRegionPlan regionPlan = TranscriptWorkflowUtilities.BuildTranscriptRegionPlan(
            [new SpeechRegion(0, 0.0d, 14.5d)],
            diarization,
            durationSeconds: 30d);
        SpeechRegion middleRegion = Assert.Single(regionPlan.Regions, region => region.Index == 1);
        Assert.Equal(speakerB.Id, regionPlan.SpeakerIdsBySegmentIndex[1]);

        TranscriptGenerationContext context = CreateContext(
        [
            new RecognizedTranscriptSegment(regionPlan.Regions[0].Index, regionPlan.Regions[0].StartSeconds, regionPlan.Regions[0].EndSeconds, "first"),
            new RecognizedTranscriptSegment(middleRegion.Index, middleRegion.StartSeconds, middleRegion.EndSeconds, "middle"),
            new RecognizedTranscriptSegment(regionPlan.Regions[2].Index, regionPlan.Regions[2].StartSeconds, regionPlan.Regions[2].EndSeconds, "last"),
        ]) with
        {
            DiarizationResult = diarization,
            RegionPlan = regionPlan,
        };

        await artifactStore.WriteJsonAsync(
            ProjectArtifactPaths.ManifestRelativePath,
            ProjectManifest.FromProject(context.Project),
            TestContext.Current.CancellationToken);

        await stage.ExecuteAsync(
            context,
            TestContext.Current.CancellationToken);

        TranscriptRevision revision = Assert.Single(transcriptRepository.Revisions);
        IReadOnlyList<TranscriptSegment> saved = await transcriptRepository.GetSegmentsAsync(
            revision.Id,
            TestContext.Current.CancellationToken);
        Assert.Equal(speakerB.Id, Assert.Single(saved, segment => segment.SegmentIndex == middleRegion.Index).SpeakerId);
    }

    [Fact]
    public async Task ExecuteAsync_emits_no_persisted_output_when_transcript_artifact_write_fails()
    {
        var artifactStore = new FakeArtifactStore
        {
            // The persisted-output event must never precede a failed artifact write.
            FailingJsonWriteFileName = "transcript-revision-0001.json",
        };
        var transcriptRepository = new FakeTranscriptRepository();
        var mediaAssetRepository = new FakeMediaAssetRepository();
        var fingerprintService = new FakeFileFingerprintService();
        var artifactWriter = new TranscriptArtifactWriter(artifactStore, fingerprintService, mediaAssetRepository);
        var speakerAssignmentService = new SpeakerAssignmentService(
            new FakeSpeakerRepository(),
            transcriptRepository,
            new SegmentEditingService(transcriptRepository, new FakeTtsTakeRepository(), artifactWriter),
            artifactStore,
            new FakeProjectStageRunStore(),
            new FakeDiarizationEngine(),
            new SpeakerReferenceClipService(
                artifactStore,
                new FakeAudioClipExtractor(),
                fingerprintService,
                mediaAssetRepository,
                new FakeVoiceAssignmentRepository(),
                new FakeTtsTakeRepository(),
                new FakeReferenceClipAnalyzer(),
                new FakeReferenceClipTrimmer()),
            artifactWriter,
            new DiarizationStageHandler(
                new FakeDiarizationEngine(),
                new WritingModelDownloader(),
                modelCacheRoot: Path.Join(Path.GetTempPath(), "trackdub-tests", Guid.NewGuid().ToString("N")),
                expectedSha256: SortFormerTestFixtures.ExpectedSha256));
        var stage = new SpeakerAssignmentAndPersistenceStage(
            speakerAssignmentService,
            transcriptRepository,
            artifactWriter,
            artifactStore,
            new FakeProjectStageRunStore());

        TranscriptGenerationContext context = CreateContext();
        var progress = new CollectingProgress();
        await artifactStore.WriteJsonAsync(
            ProjectArtifactPaths.ManifestRelativePath,
            ProjectManifest.FromProject(context.Project),
            TestContext.Current.CancellationToken);

        await Assert.ThrowsAsync<IOException>(() =>
            stage.ExecuteAsync(context, TestContext.Current.CancellationToken, progress));

        Assert.DoesNotContain(progress.Events, e => e.OutputKind is not null);
    }

    private sealed class CollectingProgress : IProgress<PipelineProgressEvent>
    {
        public List<PipelineProgressEvent> Events { get; } = [];

        public void Report(PipelineProgressEvent value)
        {
            lock (Events)
            {
                Events.Add(value);
            }
        }
    }

    private static TranscriptGenerationContext CreateContext(
        IReadOnlyList<RecognizedTranscriptSegment>? asrSegments = null)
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
            10.0d,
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
            10.0d,
            16000,
            1,
            now);
        var asrStageRun = StageRunRecord.Start(projectId, StageNames.Asr, now);
        var asrResult = new AsrStageResult(
            asrStageRun,
            asrSegments ??
            [
                new RecognizedTranscriptSegment(0, 0.0d, 2.0d, "Hello"),
                new RecognizedTranscriptSegment(1, 2.0d, 4.0d, "World"),
            ]);
        TranscriptAudioRoutingPlan routingPlan = TranscriptAudioRoutingPlan.Raw(
            audioArtifact,
            SpeechAudioSourceKind.FullMix);
        TranscriptRegionPlan regionPlan = TranscriptWorkflowUtilities.BuildTranscriptRegionPlan(
            [new SpeechRegion(0, 0.0d, 10.0d)],
            diarizationResult: null,
            durationSeconds: 10.0d);

        return new TranscriptGenerationContext(
            project,
            mediaAsset,
            audioArtifact,
            routingPlan,
            enableSpeakerDiarization: false,
            sourceLanguage: "en")
        {
            AsrResult = asrResult,
            RegionPlan = regionPlan,
        };
    }

    private sealed class WritingModelDownloader : IModelDownloaderContract
    {
        public async Task<bool> DownloadAsync(
            string modelId,
            string fileName,
            string destinationPath,
            IProgress<ModelDownloadProgress>? progress = null,
            CancellationToken cancellationToken = default,
            string? revision = null)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(destinationPath)!);
            await File.WriteAllBytesAsync(destinationPath, SortFormerTestFixtures.ModelBytes, cancellationToken);
            return true;
        }

        public Task<bool> DownloadUriAsync(
            Uri sourceUri,
            string destinationPath,
            IProgress<ModelDownloadProgress>? progress = null,
            CancellationToken cancellationToken = default) =>
            throw new NotSupportedException();

        public Task<bool> VerifyHashAsync(
            string filePath,
            string expectedHash,
            CancellationToken cancellationToken = default) =>
            Task.FromResult(true);
    }
}
