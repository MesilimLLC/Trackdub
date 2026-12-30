using Trackdub.Application.Projects;
using Trackdub.Application.Transcripts;
using Trackdub.Application.Transcripts.Pipeline;
using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.Projects;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain;
using Trackdub.Domain.StageRuns;
using Trackdub.Domain.Media;
using Trackdub.Domain.Projects;
using Trackdub.Domain.Tts;
using Trackdub.Domain.Speakers;
using Trackdub.Domain.Transcript;

namespace Trackdub.Application.Tests;

public sealed class TranscriptWorkflowUtilitiesTests
{
    [Fact]
    public void BuildTranscriptRegionPlan_nested_overlapping_turns_does_not_throw()
    {
        Guid projectId = Guid.NewGuid();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        ProjectSpeaker speakerOne = ProjectSpeaker.Create(projectId, "Speaker 1", now);
        ProjectSpeaker speakerTwo = ProjectSpeaker.Create(projectId, "Speaker 2", now.AddMilliseconds(1));
        ProjectSpeaker speakerThree = ProjectSpeaker.Create(projectId, "Speaker 3", now.AddMilliseconds(2));
        var diarization = new DiarizationResult(
            [speakerOne, speakerTwo, speakerThree],
            [
                SpeakerTurn.Create(projectId, speakerOne.Id, 0d, 20d),
                SpeakerTurn.Create(projectId, speakerTwo.Id, 1d, 5d),
                SpeakerTurn.Create(projectId, speakerThree.Id, 2d, 3d),
            ]);

        TranscriptRegionPlan plan = TranscriptWorkflowUtilities.BuildTranscriptRegionPlan(
            [new SpeechRegion(0, 0d, 20d)],
            diarization,
            durationSeconds: 24.5d);

        Assert.NotEmpty(plan.Regions);
        Assert.All(plan.Regions, region => Assert.True(region.EndSeconds > region.StartSeconds));
        for (int index = 1; index < plan.Regions.Count; index++)
        {
            Assert.True(plan.Regions[index].StartSeconds >= plan.Regions[index - 1].EndSeconds);
        }

        // The outer 0-20s turn is padded to 20.5s; nested turns must carve out their
        // spans without dropping the outer turn's remaining coverage.
        Assert.Equal(5, plan.Regions.Count);
        Assert.Equal((0d, 0.5d), (plan.Regions[0].StartSeconds, plan.Regions[0].EndSeconds));
        Assert.Equal((0.5d, 1.5d), (plan.Regions[1].StartSeconds, plan.Regions[1].EndSeconds));
        Assert.Equal((1.5d, 3.5d), (plan.Regions[2].StartSeconds, plan.Regions[2].EndSeconds));
        Assert.Equal((3.5d, 5.5d), (plan.Regions[3].StartSeconds, plan.Regions[3].EndSeconds));
        Assert.Equal((5.5d, 20.5d), (plan.Regions[4].StartSeconds, plan.Regions[4].EndSeconds));
        Assert.Equal(speakerOne.Id, plan.SpeakerIdsBySegmentIndex[0]);
        Assert.Equal(speakerTwo.Id, plan.SpeakerIdsBySegmentIndex[1]);
        Assert.Equal(speakerThree.Id, plan.SpeakerIdsBySegmentIndex[2]);
        Assert.Equal(speakerTwo.Id, plan.SpeakerIdsBySegmentIndex[3]);
        Assert.Equal(speakerOne.Id, plan.SpeakerIdsBySegmentIndex[4]);
        Assert.Equal(
            20.5d,
            plan.Regions.Sum(static region => region.EndSeconds - region.StartSeconds),
            6);
    }

    [Fact]
    public void BuildTranscriptRegionPlan_partial_overlap_then_earlier_nested_turn_does_not_throw()
    {
        Guid projectId = Guid.NewGuid();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        ProjectSpeaker speakerOne = ProjectSpeaker.Create(projectId, "Speaker 1", now);
        ProjectSpeaker speakerTwo = ProjectSpeaker.Create(projectId, "Speaker 2", now.AddMilliseconds(1));
        var diarization = new DiarizationResult(
            [speakerOne, speakerTwo],
            [
                SpeakerTurn.Create(projectId, speakerOne.Id, 0d, 10d),
                SpeakerTurn.Create(projectId, speakerTwo.Id, 4d, 20d),
                SpeakerTurn.Create(projectId, speakerOne.Id, 5d, 6d),
            ]);

        TranscriptRegionPlan plan = TranscriptWorkflowUtilities.BuildTranscriptRegionPlan(
            [new SpeechRegion(0, 0d, 20d)],
            diarization,
            durationSeconds: 30d);

        Assert.NotEmpty(plan.Regions);
        Assert.All(plan.Regions, region => Assert.True(region.EndSeconds > region.StartSeconds));
        for (int index = 1; index < plan.Regions.Count; index++)
        {
            Assert.True(plan.Regions[index].StartSeconds >= plan.Regions[index - 1].EndSeconds);
        }

        Assert.Equal(0d, plan.Regions[0].StartSeconds, 6);
        Assert.True(plan.Regions[^1].EndSeconds >= 20d);
    }

    [Fact]
    public void BuildTranscriptRegionPlan_equal_start_overlap_does_not_loop()
    {
        Guid projectId = Guid.NewGuid();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        ProjectSpeaker speakerA = ProjectSpeaker.Create(projectId, "Speaker A", now);
        ProjectSpeaker speakerB = ProjectSpeaker.Create(projectId, "Speaker B", now.AddMilliseconds(1));
        ProjectSpeaker speakerC = ProjectSpeaker.Create(projectId, "Speaker C", now.AddMilliseconds(2));
        var turns = new List<SpeakerTurn>();
        for (int index = 0; index < 7; index++)
        {
            turns.Add(SpeakerTurn.Create(projectId, speakerA.Id, index * 3d, (index * 3d) + 1d));
        }

        turns.Add(SpeakerTurn.Create(projectId, speakerA.Id, 40d, 50d));
        turns.Add(SpeakerTurn.Create(projectId, speakerB.Id, 44d, 60d));
        turns.Add(SpeakerTurn.Create(projectId, speakerC.Id, 47.5d, 48d));
        for (int index = 0; index < 7; index++)
        {
            turns.Add(SpeakerTurn.Create(projectId, speakerA.Id, 70d + (index * 3d), 71d + (index * 3d)));
        }

        var diarization = new DiarizationResult([speakerA, speakerB, speakerC], turns);
        TranscriptRegionPlan plan = TranscriptWorkflowUtilities.BuildTranscriptRegionPlan(
            [new SpeechRegion(0, 0d, 90d)],
            diarization,
            durationSeconds: 90d);

        Assert.NotEmpty(plan.Regions);
        Assert.All(plan.Regions, region => Assert.True(region.EndSeconds > region.StartSeconds));
        for (int index = 1; index < plan.Regions.Count; index++)
        {
            Assert.True(plan.Regions[index].StartSeconds >= plan.Regions[index - 1].EndSeconds);
        }

        Assert.True(Covers(plan.Regions, 40d, 60d));
    }

    [Fact]
    public void Single_speaker_default_does_not_override_a_manual_unassignment()
    {
        var speaker = ProjectSpeaker.Create(Guid.NewGuid(), "Speaker 1", DateTimeOffset.UtcNow);
        var segment = TranscriptSegment.Create(Guid.NewGuid(), 0, 0, 1, "Hello",
            speakerAssignmentOrigin: SpeakerAssignmentOrigin.Manual);

        var actual = Assert.Single(TranscriptWorkflowUtilities.ApplySingleSpeakerDefaultAssignments([segment], [speaker]));
        Assert.Null(actual.SpeakerId);
        Assert.Equal(SpeakerAssignmentOrigin.Manual, actual.SpeakerAssignmentOrigin);
    }

    [Theory]
    [InlineData(StageRunStatus.Completed, true, true, true, true)]
    [InlineData(StageRunStatus.Failed, true, true, true, false)]
    [InlineData(StageRunStatus.Canceled, true, true, true, false)]
    [InlineData(StageRunStatus.Running, true, true, true, false)]
    [InlineData(StageRunStatus.Completed, false, true, true, false)]
    [InlineData(StageRunStatus.Completed, true, false, true, false)]
    [InlineData(StageRunStatus.Completed, true, true, false, false)]
    public void Stem_selection_requires_producer_evidence_and_both_required_outputs(
        StageRunStatus status, bool includeProducer, bool includeAmbiance, bool sameMedia, bool accepted)
    {
        MediaAsset media = CreateMediaAsset();
        StageRunRecord run = StageRunRecord.Start(media.ProjectId, StageNames.Separation, DateTimeOffset.UtcNow) with { Status = status };
        ProjectArtifact vocals = new(Guid.NewGuid(), media.ProjectId, media.Id, ArtifactKind.Vocals,
            "stems/vocals.wav", "vocals", 100, 1d, 44100, 1, DateTimeOffset.UtcNow,
            StageRunId: run.Id, Provenance: "generated-spleeter-vocals");
        ProjectArtifact ambiance = vocals with
        {
            Id = Guid.NewGuid(),
            Kind = ArtifactKind.Ambiance,
            RelativePath = "stems/ambiance.wav",
            MediaAssetId = sameMedia ? media.Id : Guid.NewGuid()
        };
        ProjectArtifact[] artifacts = includeAmbiance ? [vocals, ambiance] : [vocals];
        StageRunRecord[]? runs = includeProducer ? [run] : null;

        Assert.Equal(accepted ? vocals : null, TranscriptWorkflowUtilities.GetLatestAcceptedVocalStem(artifacts, runs));
        Assert.Equal(accepted ? ambiance : null, TranscriptWorkflowUtilities.GetLatestAcceptedAmbianceStem(artifacts, runs));
    }

    [Fact]
    public void Optional_stems_are_selected_only_from_the_accepted_required_stem_run()
    {
        MediaAsset media = CreateMediaAsset();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        StageRunRecord oldRun = StageRunRecord.Start(media.ProjectId, StageNames.Separation, now.AddMinutes(-2)).Complete(now.AddMinutes(-1));
        StageRunRecord newRun = StageRunRecord.Start(media.ProjectId, StageNames.Separation, now).Complete(now.AddSeconds(1));
        ProjectArtifact vocals = new(Guid.NewGuid(), media.ProjectId, media.Id, ArtifactKind.Vocals,
            "old/vocals.wav", "vocals", 100, 1d, 44100, 1, now.AddMinutes(-1),
            StageRunId: oldRun.Id, Provenance: "generated-spleeter-vocals");
        ProjectArtifact ambiance = vocals with { Id = Guid.NewGuid(), Kind = ArtifactKind.Ambiance, RelativePath = "old/ambiance.wav" };
        ProjectArtifact oldMusic = vocals with { Id = Guid.NewGuid(), Kind = ArtifactKind.Music, RelativePath = "old/music.wav" };
        ProjectArtifact oldSfx = vocals with { Id = Guid.NewGuid(), Kind = ArtifactKind.SoundEffects, RelativePath = "old/sfx.wav" };
        ProjectArtifact newVocals = vocals with { Id = Guid.NewGuid(), StageRunId = newRun.Id, RelativePath = "new/vocals.wav" };
        ProjectArtifact newAmbiance = ambiance with { Id = Guid.NewGuid(), StageRunId = newRun.Id, RelativePath = "new/ambiance.wav" };
        ProjectArtifact newMusic = oldMusic with { Id = Guid.NewGuid(), StageRunId = newRun.Id, RelativePath = "new/music.wav" };
        ProjectArtifact[] artifacts = [vocals, ambiance, oldMusic, oldSfx, newVocals, newAmbiance];

        IReadOnlyList<ProjectArtifact> selected = TranscriptWorkflowUtilities.GetAcceptedStemArtifacts(artifacts, [oldRun, newRun]);

        Assert.Equal(2, selected.Count);
        Assert.All(selected, artifact => Assert.Equal(newRun.Id, artifact.StageRunId));
        selected = TranscriptWorkflowUtilities.GetAcceptedStemArtifacts([.. artifacts, newMusic], [oldRun, newRun]);
        Assert.Contains(newMusic, selected);
        Assert.DoesNotContain(oldMusic, selected);
        Assert.DoesNotContain(oldSfx, selected);
    }

    [Fact]
    public void ResolveDetectedTranscriptLanguage_ignores_punctuation_only_detection()
    {
        RecognizedTranscriptSegment[] segments =
        [
            new(0, 0.0d, 2.0d, "。 。 。 。 。", DetectedLanguage: "zh")
        ];

        Assert.Null(TranscriptWorkflowUtilities.ResolveDetectedTranscriptLanguage(segments));
    }

    [Fact]
    public void ResolveDetectedTranscriptLanguage_ignores_cjk_detection_for_mostly_latin_text()
    {
        RecognizedTranscriptSegment[] segments =
        [
            new(0, 0.0d, 3.0d, "拉斯, las veremos en cine, television y video.", DetectedLanguage: "zh")
        ];

        Assert.Null(TranscriptWorkflowUtilities.ResolveDetectedTranscriptLanguage(segments));
    }

    [Fact]
    public void ResolveDetectedTranscriptLanguage_keeps_spanish_detection_for_latin_text()
    {
        RecognizedTranscriptSegment[] segments =
        [
            new(0, 0.0d, 3.0d, "Las veremos en cine, television y video.", DetectedLanguage: "es")
        ];

        Assert.Equal("es", TranscriptWorkflowUtilities.ResolveDetectedTranscriptLanguage(segments));
    }

    [Fact]
    public void BuildStemAudioRoute_accepts_current_spleeter_stems_for_asr_and_mix()
    {
        MediaAsset mediaAsset = CreateMediaAsset();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        ProjectArtifact normalized = new(
            Guid.NewGuid(),
            mediaAsset.ProjectId,
            mediaAsset.Id,
            ArtifactKind.NormalizedAudio,
            ProjectArtifactPaths.NormalizedAudioRelativePath,
            "sha-normalized",
            100,
            mediaAsset.DurationSeconds,
            44100,
            2,
            now);
        ProjectArtifact vocals = new(
            Guid.NewGuid(),
            mediaAsset.ProjectId,
            mediaAsset.Id,
            ArtifactKind.Vocals,
            "artifacts/stems/spleeter/vocals.wav",
            "sha-vocals",
            100,
            mediaAsset.DurationSeconds,
            44100,
            1,
            now.AddSeconds(1),
            Provenance: "generated-spleeter-vocals;engine_family=spleeter;model=spleeter");
        ProjectArtifact ambiance = new(
            Guid.NewGuid(),
            mediaAsset.ProjectId,
            mediaAsset.Id,
            ArtifactKind.Ambiance,
            "artifacts/stems/spleeter/ambiance.wav",
            "sha-ambiance",
            100,
            mediaAsset.DurationSeconds,
            44100,
            1,
            now.AddSeconds(2),
            Provenance: "generated-spleeter-ambiance;engine_family=spleeter;model=spleeter");

        StageRunRecord run = StageRunRecord.Start(mediaAsset.ProjectId, StageNames.Separation, now)
            .Complete(now.AddSeconds(3));
        vocals = vocals with { StageRunId = run.Id };
        ambiance = ambiance with { StageRunId = run.Id };
        StemAudioRoute route = TranscriptWorkflowUtilities.BuildStemAudioRoute(
            [normalized, vocals, ambiance], [run]);

        Assert.Equal(vocals.RelativePath, route.AsrAudioRelativePath);
        Assert.Equal(ambiance.RelativePath, route.MixSourceAudioRelativePath);
        Assert.Null(route.WarningMessage);
    }

    [Fact]
    public void BuildStemAudioRoute_accepts_current_sam_audio_stems_for_asr_and_mix()
    {
        MediaAsset mediaAsset = CreateMediaAsset();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        ProjectArtifact normalized = new(
            Guid.NewGuid(),
            mediaAsset.ProjectId,
            mediaAsset.Id,
            ArtifactKind.NormalizedAudio,
            ProjectArtifactPaths.NormalizedAudioRelativePath,
            "sha-normalized",
            100,
            mediaAsset.DurationSeconds,
            44100,
            2,
            now);
        ProjectArtifact vocals = new(
            Guid.NewGuid(),
            mediaAsset.ProjectId,
            mediaAsset.Id,
            ArtifactKind.Vocals,
            "artifacts/stems/sam-audio/vocals.wav",
            "sha-vocals",
            100,
            mediaAsset.DurationSeconds,
            48000,
            1,
            now.AddSeconds(1),
            Provenance: "generated-sam-audio-vocals;bed=native-residual;engine_family=sam-audio;model=sam-audio");
        ProjectArtifact ambiance = new(
            Guid.NewGuid(),
            mediaAsset.ProjectId,
            mediaAsset.Id,
            ArtifactKind.Ambiance,
            "artifacts/stems/sam-audio/ambiance.wav",
            "sha-ambiance",
            100,
            mediaAsset.DurationSeconds,
            48000,
            2,
            now.AddSeconds(2),
            Provenance: "generated-sam-audio-ambiance;bed=native-residual;engine_family=sam-audio;model=sam-audio");

        StageRunRecord run = StageRunRecord.Start(mediaAsset.ProjectId, StageNames.Separation, now)
            .Complete(now.AddSeconds(3));
        vocals = vocals with { StageRunId = run.Id };
        ambiance = ambiance with { StageRunId = run.Id };
        StemAudioRoute route = TranscriptWorkflowUtilities.BuildStemAudioRoute(
            [normalized, vocals, ambiance], [run]);

        Assert.Equal(ambiance.RelativePath, route.MixSourceAudioRelativePath);
        Assert.Null(route.WarningMessage);
    }

    [Fact]
    public void BuildStemAudioRoute_warns_when_only_legacy_hush_stems_exist()
    {
        MediaAsset mediaAsset = CreateMediaAsset();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        ProjectArtifact vocals = new(
            Guid.NewGuid(),
            mediaAsset.ProjectId,
            mediaAsset.Id,
            ArtifactKind.Vocals,
            "artifacts/stems/hush-dialogue/vocals.wav",
            "sha-vocals",
            100,
            mediaAsset.DurationSeconds,
            44100,
            1,
            now,
            Provenance: "generated-hush-dialogue-vocals;engine_family=hush-dialogue");

        StemAudioRoute route = TranscriptWorkflowUtilities.BuildStemAudioRoute([vocals], stageRuns: null);

        Assert.Equal(ProjectArtifactPaths.NormalizedAudioRelativePath, route.AsrAudioRelativePath);
        Assert.Equal(ProjectArtifactPaths.NormalizedAudioRelativePath, route.MixSourceAudioRelativePath);
        Assert.Contains("older/non-current separator", route.WarningMessage, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void ResolveLipSynthesisDriverAudioArtifact_returns_current_export_audio()
    {
        DateTimeOffset takeCreated = DateTimeOffset.UtcNow.AddMinutes(-10);
        DateTimeOffset exportCreated = DateTimeOffset.UtcNow.AddMinutes(-5);
        MediaAsset mediaAsset = CreateMediaAsset();
        TtsTake completedTake = TtsTake.CreateStock(mediaAsset.ProjectId, Guid.NewGuid())
            .Complete(Guid.NewGuid(), Guid.NewGuid(), 44_100, 44_100, "fake", "model", "voice", null)
            with
        { CreatedAtUtc = takeCreated };
        ProjectArtifact exportAudio = CreateArtifact(
            mediaAsset,
            ArtifactKind.ExportAudio,
            "artifacts/export/audio.wav",
            exportCreated);
        TranscriptProjectState state = CreateProjectState(mediaAsset, [exportAudio], [completedTake]);

        ProjectArtifact? driver = TranscriptWorkflowUtilities.ResolveLipSynthesisDriverAudioArtifact(state);

        Assert.NotNull(driver);
        Assert.Equal(exportAudio.RelativePath, driver.RelativePath);
    }

    [Fact]
    public void ResolveLipSynthesisDriverAudioArtifact_returns_null_when_cached_take_reselected_after_export()
    {
        DateTimeOffset now = DateTimeOffset.UtcNow;
        MediaAsset mediaAsset = CreateMediaAsset();
        TtsTake take = TtsTake.CreateStock(mediaAsset.ProjectId, Guid.NewGuid())
            .Complete(Guid.NewGuid(), Guid.NewGuid(), 44_100, 44_100, "fake", "model", "voice", null)
            with
        { CreatedAtUtc = now.AddMinutes(-10), LastSelectedAtUtc = now };
        ProjectArtifact exportAudio = CreateArtifact(mediaAsset, ArtifactKind.ExportAudio, "artifacts/export/audio.wav", now.AddMinutes(-5));
        TranscriptProjectState state = CreateProjectState(mediaAsset, [exportAudio], [take]);

        Assert.Null(TranscriptWorkflowUtilities.ResolveLipSynthesisDriverAudioArtifact(state));
    }

    [Fact]
    public void ResolveLipSynthesisDriverAudioArtifact_returns_null_when_export_predates_latest_take()
    {
        DateTimeOffset exportCreated = DateTimeOffset.UtcNow.AddMinutes(-10);
        DateTimeOffset takeCreated = DateTimeOffset.UtcNow.AddMinutes(-5);
        MediaAsset mediaAsset = CreateMediaAsset();
        TtsTake completedTake = TtsTake.CreateStock(mediaAsset.ProjectId, Guid.NewGuid())
            .Complete(Guid.NewGuid(), Guid.NewGuid(), 44_100, 44_100, "fake", "model", "voice", null)
            with
        { CreatedAtUtc = takeCreated };
        ProjectArtifact exportAudio = CreateArtifact(
            mediaAsset,
            ArtifactKind.ExportAudio,
            "artifacts/export/audio.wav",
            exportCreated);
        TranscriptProjectState state = CreateProjectState(mediaAsset, [exportAudio], [completedTake]);

        Assert.Null(TranscriptWorkflowUtilities.ResolveLipSynthesisDriverAudioArtifact(state));
    }

    [Fact]
    public void ResolveLipSynthesisDriverAudioArtifact_returns_null_when_any_take_is_stale()
    {
        DateTimeOffset now = DateTimeOffset.UtcNow;
        MediaAsset mediaAsset = CreateMediaAsset();
        TtsTake staleTake = TtsTake.CreateStock(mediaAsset.ProjectId, Guid.NewGuid()).MarkStale();
        ProjectArtifact exportAudio = CreateArtifact(
            mediaAsset,
            ArtifactKind.ExportAudio,
            "artifacts/export/audio.wav",
            now);
        TranscriptProjectState state = CreateProjectState(mediaAsset, [exportAudio], [staleTake]);

        Assert.Null(TranscriptWorkflowUtilities.ResolveLipSynthesisDriverAudioArtifact(state));
    }

    [Fact]
    public void BuildLipSynthesisExportCompositingWarning_returns_message_when_take_artifacts_are_not_composable()
    {
        MediaAsset mediaAsset = CreateMediaAsset();
        ProjectArtifact lipTake = CreateArtifact(
            mediaAsset,
            ArtifactKind.LipSynthesisTake,
            "artifacts/lipsynthesis/turn.mp4",
            DateTimeOffset.UtcNow);
        TranscriptProjectState state = CreateProjectState(mediaAsset, [lipTake], []);

        string? warning = TranscriptWorkflowUtilities.BuildLipSynthesisExportCompositingWarning(state);

        Assert.NotNull(warning);
        Assert.Contains("could not be composited", warning, StringComparison.OrdinalIgnoreCase);
    }

    private static TranscriptProjectState CreateProjectState(
        MediaAsset mediaAsset,
        IReadOnlyList<ProjectArtifact> artifacts,
        IReadOnlyList<TtsTake> ttsTakes)
    {
        var project = new TrackdubProject(mediaAsset.ProjectId, "Test", DateTimeOffset.UtcNow, DateTimeOffset.UtcNow);
        var projectState = new OpenProjectResult(
            project,
            mediaAsset,
            null,
            SourceMediaStatus.Available,
            null,
            artifacts,
            "en");

        return new TranscriptProjectState(
            projectState,
            CurrentTranscriptRevision: null,
            TranscriptSegments: [],
            Speakers: [],
            SpeakerTurns: [],
            CurrentTranslationRevision: null,
            TranslatedSegments: [],
            IsTranslationStale: false,
            TranscriptLanguage: "en",
            StageRuns: [],
            SupportedTargetLanguages: [],
            SelectedTranslationTargetLanguage: null,
            StaleTranslatedSegmentIndices: new HashSet<int>(),
            WaveformSummary: null,
            AvailableVoices: [],
            VoiceAssignments: [],
            TtsTakes: ttsTakes,
            TtsSegmentStates: [],
            VoiceAssignmentWarnings: []);
    }

    private static ProjectArtifact CreateArtifact(
        MediaAsset mediaAsset,
        ArtifactKind kind,
        string relativePath,
        DateTimeOffset createdAtUtc) =>
        new(
            Guid.NewGuid(),
            mediaAsset.ProjectId,
            mediaAsset.Id,
            kind,
            relativePath,
            "sha",
            100,
            mediaAsset.DurationSeconds,
            44_100,
            2,
            createdAtUtc);

    private static MediaAsset CreateMediaAsset()
    {
        Guid projectId = Guid.NewGuid();
        Guid mediaAssetId = Guid.NewGuid();
        return new MediaAsset(
            mediaAssetId,
            projectId,
            @"C:\media\sample.mp4",
            "sample.mp4",
            "media-hash",
            1024,
            DateTimeOffset.UtcNow,
            "mp4",
            12d,
            HasAudio: true,
            HasVideo: true,
            DateTimeOffset.UtcNow);
    }

    private static bool Covers(IReadOnlyList<SpeechRegion> regions, double startSeconds, double endSeconds)
    {
        double cursor = startSeconds;
        foreach (SpeechRegion region in regions.OrderBy(static region => region.StartSeconds))
        {
            if (region.EndSeconds <= cursor)
            {
                continue;
            }

            if (region.StartSeconds > cursor + 0.01d)
            {
                return false;
            }

            cursor = Math.Max(cursor, region.EndSeconds);
            if (cursor + 0.01d >= endSeconds)
            {
                return true;
            }
        }

        return cursor + 0.01d >= endSeconds;
    }
}
