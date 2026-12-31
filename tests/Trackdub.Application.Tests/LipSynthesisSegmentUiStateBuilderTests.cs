using Trackdub.Application.LipSynthesis;
using Trackdub.Application.Transcripts;
using Trackdub.Contracts.Projects;
using Trackdub.Domain;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Domain.Media;
using Trackdub.Domain.Projects;
using Trackdub.Domain.Speakers;
using Trackdub.Domain.StageRuns;
using Trackdub.Domain.Transcript;
using Trackdub.TestDoubles;

namespace Trackdub.Application.Tests;

public sealed class LipSynthesisSegmentUiStateBuilderTests
{
    [Fact]
    public void Build_maps_overlapping_speaker_turn_to_transcript_segment()
    {
        var scenario = new UiScenario();
        Guid turnId = scenario.TurnIds[0];
        StageRunRecord run = scenario.AddCompletedRun(scenario.Now);
        scenario.AddTake(run, 0, scenario.Now);
        scenario.AddSegment(run, 0, LipSynthesisSegmentStatus.Synthesized, scenario.Now);

        IReadOnlyList<LipSynthesisSegmentUiState>? uiStates = BuildUi(scenario);

        LipSynthesisSegmentUiState uiState = Assert.Single(uiStates!);
        Assert.Equal(0, uiState.SegmentIndex);
        Assert.Equal(LipSynthesisSegmentStatus.Synthesized, uiState.Status);
        Assert.True(uiState.UsedExperimentalProvider);
    }

    [Fact]
    public void Build_prefers_earlier_synthesized_over_newer_skipped_target_not_selected()
    {
        var scenario = new UiScenario();
        StageRunRecord earlierRun = scenario.AddCompletedRun(scenario.Now.AddMinutes(-2));
        StageRunRecord targetedRun = scenario.AddPartiallyCompletedRun(scenario.Now);
        scenario.AddTake(earlierRun, 0, scenario.Now.AddMinutes(-2));
        scenario.AddSegment(earlierRun, 0, LipSynthesisSegmentStatus.Synthesized, scenario.Now.AddMinutes(-2));
        scenario.AddTake(targetedRun, 0, scenario.Now);
        scenario.AddSegment(targetedRun, 0, LipSynthesisSegmentStatus.SkippedTargetNotSelected, scenario.Now);

        IReadOnlyList<LipSynthesisSegmentUiState>? uiStates = BuildUi(scenario);

        Assert.Equal(LipSynthesisSegmentStatus.Synthesized, Assert.Single(uiStates!).Status);
    }

    [Fact]
    public void Build_shows_newer_skipped_no_face_over_earlier_synthesized()
    {
        var scenario = new UiScenario();
        StageRunRecord earlierRun = scenario.AddCompletedRun(scenario.Now.AddMinutes(-2));
        StageRunRecord targetedRun = scenario.AddPartiallyCompletedRun(scenario.Now);
        scenario.AddTake(earlierRun, 0, scenario.Now.AddMinutes(-2));
        scenario.AddSegment(earlierRun, 0, LipSynthesisSegmentStatus.Synthesized, scenario.Now.AddMinutes(-2));
        scenario.AddSegment(targetedRun, 0, LipSynthesisSegmentStatus.SkippedNoFace, scenario.Now, skipReason: "no face");

        LipSynthesisSegmentUiState uiState = Assert.Single(BuildUi(scenario)!);
        Assert.Equal(LipSynthesisSegmentStatus.SkippedNoFace, uiState.Status);
        Assert.Equal("no face", uiState.SkipReason);
    }

    [Fact]
    public void Build_shows_newer_failed_over_earlier_synthesized()
    {
        var scenario = new UiScenario();
        StageRunRecord earlierRun = scenario.AddCompletedRun(scenario.Now.AddMinutes(-2));
        StageRunRecord failedRun = scenario.AddFailedRun(scenario.Now);
        scenario.AddTake(earlierRun, 0, scenario.Now.AddMinutes(-2));
        scenario.AddSegment(earlierRun, 0, LipSynthesisSegmentStatus.Synthesized, scenario.Now.AddMinutes(-2));
        scenario.AddSegment(failedRun, 0, LipSynthesisSegmentStatus.Failed, scenario.Now, failureReason: "failed on rerun");

        LipSynthesisSegmentUiState uiState = Assert.Single(BuildUi(scenario)!);
        Assert.Equal(LipSynthesisSegmentStatus.Failed, uiState.Status);
        Assert.Equal("failed on rerun", uiState.FailureReason);
    }

    [Fact]
    public void Build_shows_newest_skipped_target_not_selected_when_no_earlier_repair_exists()
    {
        var scenario = new UiScenario();
        StageRunRecord skippedRun = scenario.AddSkippedRun(scenario.Now.AddMinutes(-2));
        StageRunRecord laterSkippedRun = scenario.AddSkippedRun(scenario.Now);
        scenario.AddSegment(skippedRun, 0, LipSynthesisSegmentStatus.SkippedTargetNotSelected, scenario.Now.AddMinutes(-2), skipReason: "older");
        scenario.AddSegment(laterSkippedRun, 0, LipSynthesisSegmentStatus.SkippedTargetNotSelected, scenario.Now, skipReason: "newer");

        LipSynthesisSegmentUiState uiState = Assert.Single(BuildUi(scenario)!);
        Assert.Equal(LipSynthesisSegmentStatus.SkippedTargetNotSelected, uiState.Status);
        Assert.Equal("newer", uiState.SkipReason);
    }

    [Fact]
    public void Build_shows_latest_outcome_when_no_synthesized_repair_exists()
    {
        var scenario = new UiScenario();
        StageRunRecord failedRun = scenario.AddFailedRun(scenario.Now.AddMinutes(-2));
        StageRunRecord skippedRun = scenario.AddPartiallyCompletedRun(scenario.Now);
        scenario.AddSegment(failedRun, 0, LipSynthesisSegmentStatus.Failed, scenario.Now.AddMinutes(-2), failureReason: "old failure");
        scenario.AddSegment(skippedRun, 0, LipSynthesisSegmentStatus.SkippedNoFace, scenario.Now, skipReason: "current skip");

        LipSynthesisSegmentUiState uiState = Assert.Single(BuildUi(scenario)!);
        Assert.Equal(LipSynthesisSegmentStatus.SkippedNoFace, uiState.Status);
        Assert.Equal("current skip", uiState.SkipReason);
        Assert.Null(uiState.FailureReason);
    }

    [Fact]
    public void Build_breaks_equal_rank_overlapping_turn_ties_by_newest()
    {
        var scenario = new UiScenario(2);
        scenario.Turns[1] = scenario.Turns[1] with { StartSeconds = 3.0, EndSeconds = 5.0 };
        scenario.TranscriptSegments.Clear();
        scenario.TranscriptSegments.Add(
            TranscriptSegment.Create(Guid.NewGuid(), 0, 2.0, 4.0, "hello", Guid.NewGuid()));

        StageRunRecord run = scenario.AddPartiallyCompletedRun(scenario.Now);
        scenario.AddSegment(run, 0, LipSynthesisSegmentStatus.SkippedOccluded, scenario.Now.AddMinutes(-2), skipReason: "older");
        scenario.AddSegment(run, 1, LipSynthesisSegmentStatus.SkippedNoFace, scenario.Now, skipReason: "newer");

        LipSynthesisSegmentUiState uiState = Assert.Single(BuildUi(scenario)!);
        Assert.Equal(LipSynthesisSegmentStatus.SkippedNoFace, uiState.Status);
        Assert.Equal("newer", uiState.SkipReason);
    }

    [Fact]
    public void Build_matches_export_by_not_showing_canceled_run_repair_when_earlier_take_is_used()
    {
        var scenario = new UiScenario();
        StageRunRecord earlierRun = scenario.AddCompletedRun(scenario.Now.AddMinutes(-2));
        StageRunRecord canceledRun = scenario.AddCanceledRun(scenario.Now);
        scenario.AddTake(earlierRun, 0, scenario.Now.AddMinutes(-2));
        scenario.AddSegment(earlierRun, 0, LipSynthesisSegmentStatus.Synthesized, scenario.Now.AddMinutes(-2));
        scenario.AddTake(canceledRun, 0, scenario.Now);
        scenario.AddSegment(canceledRun, 0, LipSynthesisSegmentStatus.Synthesized, scenario.Now);

        Assert.NotNull(LipSynthesisExportRecomposition.TryBuildPlan(scenario.State(), scenario.ArtifactStore));
        Assert.Equal(LipSynthesisSegmentStatus.Synthesized, Assert.Single(BuildUi(scenario)!).Status);
    }

    [Fact]
    public void Build_matches_export_by_not_showing_synthesized_when_qualifying_take_file_is_missing()
    {
        var scenario = new UiScenario();
        StageRunRecord run = scenario.AddCompletedRun(scenario.Now);
        scenario.AddTake(run, 0, scenario.Now, seed: false);
        scenario.AddSegment(run, 0, LipSynthesisSegmentStatus.Synthesized, scenario.Now);

        Assert.Null(LipSynthesisExportRecomposition.TryBuildPlan(scenario.State(), scenario.ArtifactStore));
        Assert.Null(BuildUi(scenario));
    }

    [Fact]
    public void Build_does_not_attribute_legacy_selected_take_to_ignored_canceled_row()
    {
        var scenario = new UiScenario();
        StageRunRecord earlierRun = scenario.AddCompletedRun(scenario.Now.AddMinutes(-2));
        StageRunRecord canceledRun = scenario.AddCanceledRun(scenario.Now);
        scenario.AddTake(earlierRun, 0, scenario.Now.AddMinutes(-2));
        scenario.AddTake(canceledRun, 0, scenario.Now);
        scenario.AddSegment(canceledRun, 0, LipSynthesisSegmentStatus.Synthesized, scenario.Now);

        LipSynthesisSegmentUiState uiState = Assert.Single(BuildUi(scenario)!);
        Assert.Equal(LipSynthesisSegmentStatus.Synthesized, uiState.Status);
        Assert.Null(uiState.ProviderId);
        Assert.Null(uiState.ModelId);
        Assert.False(uiState.UsedExperimentalProvider);
    }

    private static IReadOnlyList<LipSynthesisSegmentUiState>? BuildUi(UiScenario scenario) =>
        LipSynthesisSegmentUiStateBuilder.Build(scenario.State(), scenario.ArtifactStore);

    private sealed class UiScenario
    {
        private readonly Guid speakerId = Guid.NewGuid();

        public UiScenario(int turnCount = 1)
        {
            ProjectId = Guid.NewGuid();
            MediaAssetId = Guid.NewGuid();
            Now = DateTimeOffset.UtcNow;
            ArtifactStore = new FakeArtifactStore(Path.Join(Path.GetTempPath(), Guid.NewGuid().ToString("N")));
            MediaAsset = new MediaAsset(
                MediaAssetId,
                ProjectId,
                @"C:\media\source.mp4",
                "source.mp4",
                "hash",
                100,
                Now,
                "mp4",
                30.0d,
                HasAudio: true,
                HasVideo: true,
                Now);

            for (int i = 0; i < turnCount; i++)
            {
                double startSeconds = (i * 3.0d) + 1.0d;
                Guid turnId = Guid.NewGuid();
                TurnIds.Add(turnId);
                Turns.Add(SpeakerTurn.Create(ProjectId, speakerId, startSeconds, startSeconds + 2) with { Id = turnId });
                TranscriptSegments.Add(
                    TranscriptSegment.Create(Guid.NewGuid(), i, startSeconds + 0.5, startSeconds + 1.5, "hello", Guid.NewGuid()));
            }
        }

        public Guid ProjectId { get; }

        public Guid MediaAssetId { get; }

        public DateTimeOffset Now { get; }

        public FakeArtifactStore ArtifactStore { get; }

        public MediaAsset MediaAsset { get; }

        public List<Guid> TurnIds { get; } = [];

        public List<SpeakerTurn> Turns { get; } = [];

        public List<TranscriptSegment> TranscriptSegments { get; } = [];

        public List<ProjectArtifact> Artifacts { get; } = [];

        public List<StageRunRecord> StageRuns { get; } = [];

        public List<LipSynthesisSegment> Segments { get; } = [];

        public void AddSegment(
            StageRunRecord run,
            int turnIndex,
            LipSynthesisSegmentStatus status,
            DateTimeOffset createdAtUtc,
            string? skipReason = null,
            string? failureReason = null)
        {
            Guid turnId = TurnIds[turnIndex];
            string relativePath = $"artifacts/lipsynthesis/{run.Id:D}/{turnId:D}.mp4";
            Segments.Add(new LipSynthesisSegment(
                turnId,
                status,
                "spk-1",
                TimeSpan.FromSeconds(1),
                TimeSpan.FromSeconds(3),
                FaceConfidence: status == LipSynthesisSegmentStatus.Synthesized ? 0.9 : null,
                PatchedClipRelativePath: status == LipSynthesisSegmentStatus.Synthesized ? relativePath : null,
                skipReason,
                failureReason,
                ProviderId: status == LipSynthesisSegmentStatus.Synthesized ? "latentsync" : null,
                ModelId: status == LipSynthesisSegmentStatus.Synthesized ? "ByteDance/LatentSync-1.6" : null,
                UsedExperimentalProvider: status == LipSynthesisSegmentStatus.Synthesized,
                CreatedAtUtc: createdAtUtc,
                StageRunId: run.Id));
        }

        public StageRunRecord AddCompletedRun(DateTimeOffset startedAtUtc)
        {
            StageRunRecord run = StageRunRecord.Start(ProjectId, StageNames.LipSynthesis, startedAtUtc).Complete(startedAtUtc.AddMinutes(1));
            StageRuns.Add(run);
            return run;
        }

        public StageRunRecord AddPartiallyCompletedRun(DateTimeOffset startedAtUtc)
        {
            StageRunRecord run = StageRunRecord.Start(ProjectId, StageNames.LipSynthesis, startedAtUtc)
                .PartiallyComplete(startedAtUtc.AddMinutes(1), "partial");
            StageRuns.Add(run);
            return run;
        }

        public StageRunRecord AddSkippedRun(DateTimeOffset startedAtUtc)
        {
            StageRunRecord run = StageRunRecord.Start(ProjectId, StageNames.LipSynthesis, startedAtUtc)
                .Skip(startedAtUtc.AddMinutes(1), "skipped");
            StageRuns.Add(run);
            return run;
        }

        public StageRunRecord AddFailedRun(DateTimeOffset startedAtUtc)
        {
            StageRunRecord run = StageRunRecord.Start(ProjectId, StageNames.LipSynthesis, startedAtUtc)
                .Fail(startedAtUtc.AddMinutes(1), "failed");
            StageRuns.Add(run);
            return run;
        }

        public StageRunRecord AddCanceledRun(DateTimeOffset startedAtUtc)
        {
            StageRunRecord run = StageRunRecord.Start(ProjectId, StageNames.LipSynthesis, startedAtUtc)
                .Cancel(startedAtUtc.AddMinutes(1), "canceled");
            StageRuns.Add(run);
            return run;
        }

        public ProjectArtifact AddTake(
            StageRunRecord run,
            int turnIndex,
            DateTimeOffset createdAtUtc,
            bool seed = true)
        {
            Guid turnId = TurnIds[turnIndex];
            string relativePath = $"artifacts/lipsynthesis/{run.Id:D}/{turnId:D}.mp4";
            if (seed)
            {
                ArtifactStore.Seed(relativePath, [0, 0, 0, 12]);
            }

            var artifact = new ProjectArtifact(
                Guid.NewGuid(),
                ProjectId,
                MediaAssetId,
                ArtifactKind.LipSynthesisTake,
                relativePath,
                "hash",
                12,
                2.0d,
                null,
                null,
                createdAtUtc,
                StageRunId: run.Id,
                Provenance: $"lipsynthesis:turn:{turnId:N}");
            Artifacts.Add(artifact);
            return artifact;
        }

        public TranscriptProjectState State()
        {
            DateTimeOffset now = DateTimeOffset.UtcNow;
            var project = new TrackdubProject(ProjectId, "Test", now, now);
            var projectState = new OpenProjectResult(project, MediaAsset, null, SourceMediaStatus.Available, null, Artifacts, "en");

            return new TranscriptProjectState(
                projectState,
                CurrentTranscriptRevision: null,
                TranscriptSegments,
                Speakers: [],
                SpeakerTurns: Turns,
                CurrentTranslationRevision: null,
                TranslatedSegments: [],
                IsTranslationStale: false,
                TranscriptLanguage: "en",
                StageRuns: StageRuns,
                SupportedTargetLanguages: [],
                SelectedTranslationTargetLanguage: null,
                StaleTranslatedSegmentIndices: new HashSet<int>(),
                WaveformSummary: null,
                AvailableVoices: [],
                VoiceAssignments: [],
                TtsTakes: [],
                TtsSegmentStates: [],
                VoiceAssignmentWarnings: [],
                LipSynthesisSegmentStates: null)
            {
                LipSynthesisSegments = Segments
            };
        }
    }
}
