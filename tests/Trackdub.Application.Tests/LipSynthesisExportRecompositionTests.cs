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
using Trackdub.TestDoubles;

namespace Trackdub.Application.Tests;

public sealed class LipSynthesisExportRecompositionTests
{
    [Fact]
    public void TryBuildResolvedPlan_maps_latest_stage_run_takes_to_speaker_turns()
    {
        var artifactStore = new FakeArtifactStore(Path.Join(Path.GetTempPath(), Guid.NewGuid().ToString("N")));
        Guid projectId = Guid.NewGuid();
        Guid mediaAssetId = Guid.NewGuid();
        Guid turnId = Guid.NewGuid();
        Guid speakerId = Guid.NewGuid();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        StageRunRecord lipRun = StageRunRecord.Start(projectId, StageNames.LipSynthesis, now).Complete(now);

        const string relativeClip = "artifacts/lipsynthesis/turn.mp4";
        artifactStore.Seed(relativeClip, [0, 0, 0, 12]);
        string absoluteClip = artifactStore.GetPath(relativeClip);

        var lipArtifact = new ProjectArtifact(
            Guid.NewGuid(),
            projectId,
            mediaAssetId,
            ArtifactKind.LipSynthesisTake,
            relativeClip,
            "hash",
            12,
            2.0d,
            null,
            null,
            now,
            StageRunId: lipRun.Id,
            Provenance: $"lipsynthesis:turn:{turnId:N}");

        var mediaAsset = new MediaAsset(
            mediaAssetId,
            projectId,
            @"C:\media\source.mp4",
            "source.mp4",
            "hash",
            100,
            now,
            "mp4",
            10.0d,
            HasAudio: true,
            HasVideo: true,
            now);

        TranscriptProjectState state = CreateState(
            projectId,
            mediaAsset,
            [lipArtifact],
            [lipRun],
            [SpeakerTurn.Create(projectId, speakerId, 1.0, 3.0) with { Id = turnId }]);

        var plan = LipSynthesisExportRecomposition.TryBuildResolvedPlan(
            state,
            artifactStore,
            mediaAsset.SourceFilePath);

        Assert.NotNull(plan);
        Assert.Single(plan.PatchedTurns);
        Assert.Equal(TimeSpan.FromSeconds(1), plan.PatchedTurns[0].Start);
        Assert.Equal(TimeSpan.FromSeconds(3), plan.PatchedTurns[0].End);
        Assert.Equal(absoluteClip, plan.PatchedTurns[0].PatchedClipPath);
    }

    [Fact]
    public void BuildExportCompositingWarning_returns_null_when_plan_is_composable()
    {
        var artifactStore = new FakeArtifactStore(Path.Join(Path.GetTempPath(), Guid.NewGuid().ToString("N")));
        Guid projectId = Guid.NewGuid();
        Guid mediaAssetId = Guid.NewGuid();
        Guid turnId = Guid.NewGuid();
        Guid speakerId = Guid.NewGuid();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        StageRunRecord lipRun = StageRunRecord.Start(projectId, StageNames.LipSynthesis, now).Complete(now);

        const string relativeClip = "artifacts/lipsynthesis/turn.mp4";
        artifactStore.Seed(relativeClip, [0, 0, 0, 12]);
        string absoluteClip = artifactStore.GetPath(relativeClip);

        var lipArtifact = new ProjectArtifact(
            Guid.NewGuid(),
            projectId,
            mediaAssetId,
            ArtifactKind.LipSynthesisTake,
            relativeClip,
            "hash",
            12,
            2.0d,
            null,
            null,
            now,
            StageRunId: lipRun.Id,
            Provenance: $"lipsynthesis:turn:{turnId:N}");

        var mediaAsset = new MediaAsset(
            mediaAssetId,
            projectId,
            @"C:\media\source.mp4",
            "source.mp4",
            "hash",
            100,
            now,
            "mp4",
            10.0d,
            HasAudio: true,
            HasVideo: true,
            now);

        TranscriptProjectState state = CreateState(
            projectId,
            mediaAsset,
            [lipArtifact],
            [lipRun],
            [SpeakerTurn.Create(projectId, speakerId, 1.0, 3.0) with { Id = turnId }]);

        string? warning = LipSynthesisExportRecomposition.BuildExportCompositingWarning(state, artifactStore);

        Assert.Null(warning);
    }

    [Fact]
    public void Targeted_rerun_keeps_earlier_repairs_of_unselected_turns_in_export_plan()
    {
        var scenario = new RecompositionScenario(3);
        StageRunRecord earlierRun = scenario.AddCompletedRun(scenario.Now);
        StageRunRecord targetedRun = scenario.AddPartiallyCompletedRun(scenario.Now.AddHours(1));
        ProjectArtifact earlierC = scenario.AddTake(earlierRun, 2, scenario.Now);
        scenario.AddTake(earlierRun, 0, scenario.Now);
        ProjectArtifact earlierB = scenario.AddTake(earlierRun, 1, scenario.Now);
        for (int i = 0; i < 3; i++)
        {
            scenario.AddSegment(earlierRun, i, LipSynthesisSegmentStatus.Synthesized, scenario.Now);
        }

        ProjectArtifact rerunA = scenario.AddTake(targetedRun, 0, scenario.Now.AddHours(1));
        scenario.AddSegment(targetedRun, 0, LipSynthesisSegmentStatus.Synthesized, scenario.Now.AddHours(1));
        scenario.AddSegment(targetedRun, 1, LipSynthesisSegmentStatus.SkippedTargetNotSelected, scenario.Now.AddHours(1));
        scenario.AddSegment(targetedRun, 2, LipSynthesisSegmentStatus.SkippedTargetNotSelected, scenario.Now.AddHours(1));

        VideoRecompositionPlan? plan = LipSynthesisExportRecomposition.TryBuildPlan(
            scenario.State(),
            scenario.ArtifactStore);

        Assert.NotNull(plan);
        Assert.Equal(scenario.TurnIds, plan.PatchedTurns.Select(static turn => turn.SegmentId).ToArray());
        IReadOnlyDictionary<Guid, RecomposedTurn> turns = GetTurnsBySegment(plan);
        Assert.Equal(3, turns.Count);
        Assert.Equal(rerunA.RelativePath, turns[scenario.TurnIds[0]].PatchedClipRelativePath);
        Assert.Equal(earlierB.RelativePath, turns[scenario.TurnIds[1]].PatchedClipRelativePath);
        Assert.Equal(earlierC.RelativePath, turns[scenario.TurnIds[2]].PatchedClipRelativePath);
        Assert.Equal(TimeSpan.FromSeconds(4), turns[scenario.TurnIds[1]].Start);
        Assert.Equal(TimeSpan.FromSeconds(6), turns[scenario.TurnIds[1]].End);
    }

    [Fact]
    public void Newer_run_replaces_only_the_turn_it_synthesized()
    {
        var scenario = new RecompositionScenario(3);
        StageRunRecord earlierRun = scenario.AddCompletedRun(scenario.Now);
        StageRunRecord targetedRun = scenario.AddPartiallyCompletedRun(scenario.Now.AddHours(1));
        ProjectArtifact earlierA = scenario.AddTake(earlierRun, 0, scenario.Now);
        scenario.AddTake(earlierRun, 1, scenario.Now);
        ProjectArtifact earlierC = scenario.AddTake(earlierRun, 2, scenario.Now);
        for (int i = 0; i < 3; i++)
        {
            scenario.AddSegment(earlierRun, i, LipSynthesisSegmentStatus.Synthesized, scenario.Now);
        }

        ProjectArtifact replacementB = scenario.AddTake(targetedRun, 1, scenario.Now.AddHours(1));
        scenario.AddSegment(targetedRun, 0, LipSynthesisSegmentStatus.SkippedTargetNotSelected, scenario.Now.AddHours(1));
        scenario.AddSegment(targetedRun, 1, LipSynthesisSegmentStatus.Synthesized, scenario.Now.AddHours(1));
        scenario.AddSegment(targetedRun, 2, LipSynthesisSegmentStatus.SkippedTargetNotSelected, scenario.Now.AddHours(1));

        VideoRecompositionPlan? plan = LipSynthesisExportRecomposition.TryBuildPlan(
            scenario.State(),
            scenario.ArtifactStore);

        Assert.NotNull(plan);
        IReadOnlyDictionary<Guid, RecomposedTurn> turns = GetTurnsBySegment(plan);
        Assert.Equal(3, turns.Count);
        Assert.Equal(earlierA.RelativePath, turns[scenario.TurnIds[0]].PatchedClipRelativePath);
        Assert.Equal(replacementB.RelativePath, turns[scenario.TurnIds[1]].PatchedClipRelativePath);
        Assert.Equal(earlierC.RelativePath, turns[scenario.TurnIds[2]].PatchedClipRelativePath);
    }

    [Fact]
    public void All_skipped_targeted_run_still_uses_earlier_completed_takes()
    {
        var scenario = new RecompositionScenario(2);
        StageRunRecord earlierRun = scenario.AddCompletedRun(scenario.Now);
        StageRunRecord skippedRun = scenario.AddSkippedRun(scenario.Now.AddHours(1));
        ProjectArtifact earlierA = scenario.AddTake(earlierRun, 0, scenario.Now);
        ProjectArtifact earlierB = scenario.AddTake(earlierRun, 1, scenario.Now);
        scenario.AddSegment(earlierRun, 0, LipSynthesisSegmentStatus.Synthesized, scenario.Now);
        scenario.AddSegment(earlierRun, 1, LipSynthesisSegmentStatus.Synthesized, scenario.Now);
        scenario.AddSegment(skippedRun, 0, LipSynthesisSegmentStatus.SkippedTargetNotSelected, scenario.Now.AddHours(1));
        scenario.AddSegment(skippedRun, 1, LipSynthesisSegmentStatus.SkippedTargetNotSelected, scenario.Now.AddHours(1));

        VideoRecompositionPlan? plan = LipSynthesisExportRecomposition.TryBuildPlan(
            scenario.State(),
            scenario.ArtifactStore);

        Assert.NotNull(plan);
        IReadOnlyDictionary<Guid, RecomposedTurn> turns = GetTurnsBySegment(plan);
        Assert.Equal(2, turns.Count);
        Assert.Equal(earlierA.RelativePath, turns[scenario.TurnIds[0]].PatchedClipRelativePath);
        Assert.Equal(earlierB.RelativePath, turns[scenario.TurnIds[1]].PatchedClipRelativePath);
    }

    [Fact]
    public void Missing_earlier_take_file_is_skipped_without_crashing()
    {
        var scenario = new RecompositionScenario(2);
        StageRunRecord earlierRun = scenario.AddCompletedRun(scenario.Now);
        StageRunRecord targetedRun = scenario.AddPartiallyCompletedRun(scenario.Now.AddHours(1));
        scenario.AddTake(earlierRun, 0, scenario.Now);
        scenario.AddTake(earlierRun, 1, scenario.Now, seed: false);
        ProjectArtifact rerunA = scenario.AddTake(targetedRun, 0, scenario.Now.AddHours(1));

        VideoRecompositionPlan? plan = LipSynthesisExportRecomposition.TryBuildPlan(
            scenario.State(),
            scenario.ArtifactStore);

        Assert.NotNull(plan);
        IReadOnlyDictionary<Guid, RecomposedTurn> turns = GetTurnsBySegment(plan);
        Assert.Single(turns);
        Assert.Equal(rerunA.RelativePath, turns[scenario.TurnIds[0]].PatchedClipRelativePath);
        Assert.DoesNotContain(scenario.TurnIds[1], turns.Keys);
    }

    [Fact]
    public void Unknown_segment_and_mismatched_project_or_media_takes_are_ignored()
    {
        var scenario = new RecompositionScenario(1);
        StageRunRecord earlierRun = scenario.AddCompletedRun(scenario.Now);
        ProjectArtifact validA = scenario.AddTake(earlierRun, 0, scenario.Now);
        scenario.AddTake(earlierRun, 0, scenario.Now.AddMinutes(2), segmentId: Guid.NewGuid());
        scenario.AddTake(earlierRun, 0, scenario.Now.AddMinutes(3), mediaAssetId: Guid.NewGuid());
        scenario.AddTake(earlierRun, 0, scenario.Now.AddMinutes(4), projectId: Guid.NewGuid());

        VideoRecompositionPlan? plan = LipSynthesisExportRecomposition.TryBuildPlan(
            scenario.State(),
            scenario.ArtifactStore);

        Assert.NotNull(plan);
        IReadOnlyDictionary<Guid, RecomposedTurn> turns = GetTurnsBySegment(plan);
        Assert.Single(turns);
        Assert.Equal(validA.RelativePath, turns[scenario.TurnIds[0]].PatchedClipRelativePath);
    }

    [Fact]
    public void Duplicate_takes_for_the_same_segment_emit_one_turn()
    {
        var scenario = new RecompositionScenario(1);
        StageRunRecord earlierRun = scenario.AddCompletedRun(scenario.Now);
        scenario.AddTake(earlierRun, 0, scenario.Now);
        ProjectArtifact latestA = scenario.AddTake(earlierRun, 0, scenario.Now.AddMinutes(1));

        VideoRecompositionPlan? plan = LipSynthesisExportRecomposition.TryBuildPlan(
            scenario.State(),
            scenario.ArtifactStore);

        Assert.NotNull(plan);
        IReadOnlyDictionary<Guid, RecomposedTurn> turns = GetTurnsBySegment(plan);
        Assert.Single(turns);
        Assert.Equal(latestA.RelativePath, turns[scenario.TurnIds[0]].PatchedClipRelativePath);
    }

    [Fact]
    public void Missing_newer_take_file_falls_back_to_earlier_existing_take()
    {
        var scenario = new RecompositionScenario(2);
        StageRunRecord earlierRun = scenario.AddCompletedRun(scenario.Now);
        StageRunRecord targetedRun = scenario.AddPartiallyCompletedRun(scenario.Now.AddHours(1));
        ProjectArtifact earlierA = scenario.AddTake(earlierRun, 0, scenario.Now);
        ProjectArtifact earlierB = scenario.AddTake(earlierRun, 1, scenario.Now);
        scenario.AddTake(targetedRun, 0, scenario.Now.AddHours(1), seed: false);

        VideoRecompositionPlan? plan = LipSynthesisExportRecomposition.TryBuildPlan(
            scenario.State(),
            scenario.ArtifactStore);

        Assert.NotNull(plan);
        IReadOnlyDictionary<Guid, RecomposedTurn> turns = GetTurnsBySegment(plan);
        Assert.Equal(2, turns.Count);
        Assert.Equal(earlierA.RelativePath, turns[scenario.TurnIds[0]].PatchedClipRelativePath);
        Assert.Equal(earlierB.RelativePath, turns[scenario.TurnIds[1]].PatchedClipRelativePath);
    }

    [Fact]
    public void Newer_run_skipped_for_another_reason_stops_earlier_take_carry_forward()
    {
        var scenario = new RecompositionScenario(2);
        StageRunRecord earlierRun = scenario.AddCompletedRun(scenario.Now);
        StageRunRecord targetedRun = scenario.AddPartiallyCompletedRun(scenario.Now.AddHours(1));
        scenario.AddTake(earlierRun, 0, scenario.Now);
        scenario.AddTake(earlierRun, 1, scenario.Now);
        scenario.AddSegment(earlierRun, 0, LipSynthesisSegmentStatus.Synthesized, scenario.Now);
        scenario.AddSegment(earlierRun, 1, LipSynthesisSegmentStatus.Synthesized, scenario.Now);
        ProjectArtifact replacementB = scenario.AddTake(targetedRun, 1, scenario.Now.AddHours(1));
        scenario.AddSegment(targetedRun, 0, LipSynthesisSegmentStatus.SkippedNoFace, scenario.Now.AddHours(1));
        scenario.AddSegment(targetedRun, 1, LipSynthesisSegmentStatus.Synthesized, scenario.Now.AddHours(1));

        VideoRecompositionPlan? plan = LipSynthesisExportRecomposition.TryBuildPlan(
            scenario.State(),
            scenario.ArtifactStore);

        Assert.NotNull(plan);
        IReadOnlyDictionary<Guid, RecomposedTurn> turns = GetTurnsBySegment(plan);
        Assert.Single(turns);
        Assert.Equal(replacementB.RelativePath, turns[scenario.TurnIds[1]].PatchedClipRelativePath);
        Assert.DoesNotContain(scenario.TurnIds[0], turns.Keys);
    }

    [Fact]
    public void Newer_failed_outcome_stops_earlier_take_carry_forward()
    {
        var scenario = new RecompositionScenario(1);
        StageRunRecord earlierRun = scenario.AddCompletedRun(scenario.Now);
        StageRunRecord failedRun = scenario.AddFailedRun(scenario.Now.AddHours(1));
        scenario.AddTake(earlierRun, 0, scenario.Now);
        scenario.AddSegment(earlierRun, 0, LipSynthesisSegmentStatus.Synthesized, scenario.Now);
        scenario.AddSegment(failedRun, 0, LipSynthesisSegmentStatus.Failed, scenario.Now.AddHours(1));

        VideoRecompositionPlan? plan = LipSynthesisExportRecomposition.TryBuildPlan(
            scenario.State(),
            scenario.ArtifactStore);

        Assert.Null(plan);
    }

    [Fact]
    public void Missing_newer_synthesized_take_file_does_not_fall_back_to_earlier_take()
    {
        var scenario = new RecompositionScenario(2);
        StageRunRecord earlierRun = scenario.AddCompletedRun(scenario.Now);
        StageRunRecord targetedRun = scenario.AddPartiallyCompletedRun(scenario.Now.AddHours(1));
        scenario.AddTake(earlierRun, 0, scenario.Now);
        ProjectArtifact earlierB = scenario.AddTake(earlierRun, 1, scenario.Now);
        scenario.AddSegment(earlierRun, 0, LipSynthesisSegmentStatus.Synthesized, scenario.Now);
        scenario.AddSegment(earlierRun, 1, LipSynthesisSegmentStatus.Synthesized, scenario.Now);
        scenario.AddTake(targetedRun, 0, scenario.Now.AddHours(1), seed: false);
        scenario.AddSegment(targetedRun, 0, LipSynthesisSegmentStatus.Synthesized, scenario.Now.AddHours(1));
        scenario.AddSegment(targetedRun, 1, LipSynthesisSegmentStatus.SkippedTargetNotSelected, scenario.Now.AddHours(1));

        VideoRecompositionPlan? plan = LipSynthesisExportRecomposition.TryBuildPlan(
            scenario.State(),
            scenario.ArtifactStore);

        Assert.NotNull(plan);
        IReadOnlyDictionary<Guid, RecomposedTurn> turns = GetTurnsBySegment(plan);
        Assert.Single(turns);
        Assert.Equal(earlierB.RelativePath, turns[scenario.TurnIds[1]].PatchedClipRelativePath);
        Assert.DoesNotContain(scenario.TurnIds[0], turns.Keys);
    }

    [Fact]
    public void Loaded_segment_rows_block_carry_forward_when_segments_would_be_missing_from_shell_open()
    {
        var scenario = new RecompositionScenario(2);
        StageRunRecord earlierRun = scenario.AddCompletedRun(scenario.Now);
        StageRunRecord targetedRun = scenario.AddPartiallyCompletedRun(scenario.Now.AddHours(1));
        scenario.AddTake(earlierRun, 0, scenario.Now);
        scenario.AddTake(earlierRun, 1, scenario.Now);
        scenario.AddSegment(earlierRun, 0, LipSynthesisSegmentStatus.Synthesized, scenario.Now);
        scenario.AddSegment(earlierRun, 1, LipSynthesisSegmentStatus.Synthesized, scenario.Now);
        ProjectArtifact replacementB = scenario.AddTake(targetedRun, 1, scenario.Now.AddHours(1));
        scenario.AddSegment(targetedRun, 0, LipSynthesisSegmentStatus.SkippedNoFace, scenario.Now.AddHours(1));
        scenario.AddSegment(targetedRun, 1, LipSynthesisSegmentStatus.Synthesized, scenario.Now.AddHours(1));

        TranscriptProjectState loaded = scenario.State() with { LipSynthesisSegmentStates = null };
        TranscriptProjectState unloaded = scenario.State() with
        {
            LipSynthesisSegments = null,
            LipSynthesisSegmentStates = null
        };

        VideoRecompositionPlan? planWithSegments = LipSynthesisExportRecomposition.TryBuildPlan(
            loaded,
            scenario.ArtifactStore);
        VideoRecompositionPlan? planWithoutSegments = LipSynthesisExportRecomposition.TryBuildPlan(
            unloaded,
            scenario.ArtifactStore);

        Assert.NotNull(planWithSegments);
        IReadOnlyDictionary<Guid, RecomposedTurn> turns = GetTurnsBySegment(planWithSegments);
        RecomposedTurn onlyTurn = Assert.Single(turns.Values);
        Assert.Equal(replacementB.RelativePath, onlyTurn.PatchedClipRelativePath);
        Assert.Equal(scenario.TurnIds[1], onlyTurn.SegmentId);

        Assert.NotNull(planWithoutSegments);
        Assert.Contains(scenario.TurnIds[0], GetTurnsBySegment(planWithoutSegments).Keys);
    }

    [Fact]
    public void Canceled_run_with_only_some_segment_rows_written_still_carries_earlier_takes()
    {
        var scenario = new RecompositionScenario(2);
        StageRunRecord earlierRun = scenario.AddCompletedRun(scenario.Now);
        StageRunRecord canceledRun = scenario.AddCanceledRun(scenario.Now.AddHours(1));
        ProjectArtifact earlierA = scenario.AddTake(earlierRun, 0, scenario.Now);
        ProjectArtifact earlierB = scenario.AddTake(earlierRun, 1, scenario.Now);
        scenario.AddSegment(earlierRun, 0, LipSynthesisSegmentStatus.Synthesized, scenario.Now);
        scenario.AddSegment(earlierRun, 1, LipSynthesisSegmentStatus.Synthesized, scenario.Now);
        scenario.AddTake(canceledRun, 0, scenario.Now.AddHours(1));
        scenario.AddSegment(canceledRun, 0, LipSynthesisSegmentStatus.Synthesized, scenario.Now.AddHours(1));

        VideoRecompositionPlan? plan = LipSynthesisExportRecomposition.TryBuildPlan(
            scenario.State(),
            scenario.ArtifactStore);

        Assert.NotNull(plan);
        IReadOnlyDictionary<Guid, RecomposedTurn> turns = GetTurnsBySegment(plan);
        Assert.Equal(2, turns.Count);
        Assert.Equal(earlierA.RelativePath, turns[scenario.TurnIds[0]].PatchedClipRelativePath);
        Assert.Equal(earlierB.RelativePath, turns[scenario.TurnIds[1]].PatchedClipRelativePath);
    }

    [Fact]
    public void Canceled_run_synthesized_clips_are_ignored_but_earlier_qualifying_takes_remain()
    {
        var scenario = new RecompositionScenario(2);
        StageRunRecord earlierRun = scenario.AddCompletedRun(scenario.Now);
        StageRunRecord canceledRun = scenario.AddCanceledRun(scenario.Now.AddHours(1));
        ProjectArtifact earlierA = scenario.AddTake(earlierRun, 0, scenario.Now);
        ProjectArtifact earlierB = scenario.AddTake(earlierRun, 1, scenario.Now);
        scenario.AddSegment(earlierRun, 0, LipSynthesisSegmentStatus.Synthesized, scenario.Now);
        scenario.AddSegment(earlierRun, 1, LipSynthesisSegmentStatus.Synthesized, scenario.Now);
        scenario.AddTake(canceledRun, 0, scenario.Now.AddHours(1));
        scenario.AddSegment(canceledRun, 0, LipSynthesisSegmentStatus.Synthesized, scenario.Now.AddHours(1));
        scenario.AddSegment(canceledRun, 1, LipSynthesisSegmentStatus.SkippedTargetNotSelected, scenario.Now.AddHours(1));

        VideoRecompositionPlan? plan = LipSynthesisExportRecomposition.TryBuildPlan(
            scenario.State(),
            scenario.ArtifactStore);

        Assert.NotNull(plan);
        IReadOnlyDictionary<Guid, RecomposedTurn> turns = GetTurnsBySegment(plan);
        Assert.Equal(2, turns.Count);
        Assert.Equal(earlierA.RelativePath, turns[scenario.TurnIds[0]].PatchedClipRelativePath);
        Assert.Equal(earlierB.RelativePath, turns[scenario.TurnIds[1]].PatchedClipRelativePath);
    }

    [Fact]
    public void Failed_run_takes_are_not_used_when_no_qualifying_run_exists()
    {
        var scenario = new RecompositionScenario(1);
        StageRunRecord failedRun = scenario.AddFailedRun(scenario.Now);
        scenario.AddTake(failedRun, 0, scenario.Now);

        VideoRecompositionPlan? plan = LipSynthesisExportRecomposition.TryBuildPlan(
            scenario.State(),
            scenario.ArtifactStore);

        Assert.Null(plan);
    }

    private static IReadOnlyDictionary<Guid, RecomposedTurn> GetTurnsBySegment(VideoRecompositionPlan plan)
    {
        Assert.Equal(
            plan.PatchedTurns.Count,
            plan.PatchedTurns.Select(static turn => turn.SegmentId).Distinct().Count());
        return plan.PatchedTurns.ToDictionary(static turn => turn.SegmentId);
    }

    private sealed class RecompositionScenario
    {
        private readonly Guid speakerId = Guid.NewGuid();

        public RecompositionScenario(int turnCount)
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
            }
        }

        public Guid ProjectId { get; }

        public Guid MediaAssetId { get; }

        public DateTimeOffset Now { get; }

        public FakeArtifactStore ArtifactStore { get; }

        public MediaAsset MediaAsset { get; }

        public List<Guid> TurnIds { get; } = [];

        public List<SpeakerTurn> Turns { get; } = [];

        public List<ProjectArtifact> Artifacts { get; } = [];

        public List<StageRunRecord> StageRuns { get; } = [];

        public List<LipSynthesisSegment> Segments { get; } = [];

        public LipSynthesisSegment AddSegment(
            StageRunRecord run,
            int turnIndex,
            LipSynthesisSegmentStatus status,
            DateTimeOffset createdAtUtc,
            Guid? segmentId = null)
        {
            Guid turnId = segmentId ?? TurnIds[turnIndex];
            string relativePath = $"artifacts/lipsynthesis/{run.Id:D}/{turnId:D}.mp4";
            var segment = new LipSynthesisSegment(
                SegmentId: turnId,
                Status: status,
                SpeakerId: "spk-1",
                TurnStart: TimeSpan.FromSeconds(1),
                TurnEnd: TimeSpan.FromSeconds(3),
                FaceConfidence: status == LipSynthesisSegmentStatus.Synthesized ? 0.9 : null,
                PatchedClipRelativePath: status == LipSynthesisSegmentStatus.Synthesized ? relativePath : null,
                SkipReason: status is LipSynthesisSegmentStatus.SkippedTargetNotSelected
                    or LipSynthesisSegmentStatus.SkippedNoFace
                    ? "skip"
                    : null,
                FailureReason: status == LipSynthesisSegmentStatus.Failed ? "failed" : null,
                ProviderId: "prov",
                ModelId: "model",
                UsedExperimentalProvider: false,
                CreatedAtUtc: createdAtUtc,
                StageRunId: run.Id);
            Segments.Add(segment);
            return segment;
        }

        public StageRunRecord AddCompletedRun(DateTimeOffset startedAtUtc)
        {
            StageRunRecord run = StageRunRecord.Start(ProjectId, StageNames.LipSynthesis, startedAtUtc)
                .Complete(startedAtUtc.AddMinutes(1));
            StageRuns.Add(run);
            return run;
        }

        public StageRunRecord AddPartiallyCompletedRun(DateTimeOffset startedAtUtc)
        {
            StageRunRecord run = StageRunRecord.Start(ProjectId, StageNames.LipSynthesis, startedAtUtc)
                .PartiallyComplete(startedAtUtc.AddMinutes(1), "1 synthesized, 2 skipped.");
            StageRuns.Add(run);
            return run;
        }

        public StageRunRecord AddSkippedRun(DateTimeOffset startedAtUtc)
        {
            StageRunRecord run = StageRunRecord.Start(ProjectId, StageNames.LipSynthesis, startedAtUtc)
                .Skip(startedAtUtc.AddMinutes(1), "All speaker turns skipped during lip-synthesis.");
            StageRuns.Add(run);
            return run;
        }

        public StageRunRecord AddFailedRun(DateTimeOffset startedAtUtc)
        {
            StageRunRecord run = StageRunRecord.Start(ProjectId, StageNames.LipSynthesis, startedAtUtc)
                .Fail(startedAtUtc.AddMinutes(1), "Lip synthesis failed mid-run.");
            StageRuns.Add(run);
            return run;
        }

        public StageRunRecord AddCanceledRun(DateTimeOffset startedAtUtc)
        {
            StageRunRecord run = StageRunRecord.Start(ProjectId, StageNames.LipSynthesis, startedAtUtc)
                .Cancel(startedAtUtc.AddMinutes(1), "Lip synthesis canceled.");
            StageRuns.Add(run);
            return run;
        }

        public ProjectArtifact AddTake(
            StageRunRecord run,
            int turnIndex,
            DateTimeOffset createdAtUtc,
            bool seed = true,
            Guid? projectId = null,
            Guid? mediaAssetId = null,
            Guid? segmentId = null)
        {
            Guid turnId = segmentId ?? TurnIds[turnIndex];
            string relativePath = $"artifacts/lipsynthesis/{run.Id:D}/{turnId:D}.mp4";
            if (seed)
            {
                ArtifactStore.Seed(relativePath, [0, 0, 0, 12]);
            }

            var artifact = new ProjectArtifact(
                Guid.NewGuid(),
                projectId ?? ProjectId,
                mediaAssetId ?? MediaAssetId,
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
            TranscriptProjectState state = CreateState(ProjectId, MediaAsset, Artifacts, StageRuns, Turns);
            return Segments.Count == 0 ? state : state with { LipSynthesisSegments = Segments };
        }
    }

    private static TranscriptProjectState CreateState(
        Guid projectId,
        MediaAsset mediaAsset,
        IReadOnlyList<ProjectArtifact> artifacts,
        IReadOnlyList<StageRunRecord> stageRuns,
        IReadOnlyList<SpeakerTurn> speakerTurns)
    {
        DateTimeOffset now = DateTimeOffset.UtcNow;
        var project = new TrackdubProject(projectId, "Test", now, now);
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
            SpeakerTurns: speakerTurns,
            CurrentTranslationRevision: null,
            TranslatedSegments: [],
            IsTranslationStale: false,
            TranscriptLanguage: "en",
            StageRuns: stageRuns,
            SupportedTargetLanguages: [],
            SelectedTranslationTargetLanguage: null,
            StaleTranslatedSegmentIndices: new HashSet<int>(),
            WaveformSummary: null,
            AvailableVoices: [],
            VoiceAssignments: [],
            TtsTakes: [],
            TtsSegmentStates: [],
            VoiceAssignmentWarnings: []);
    }
}
