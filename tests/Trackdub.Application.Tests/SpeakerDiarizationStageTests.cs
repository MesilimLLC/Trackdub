using Trackdub.Contracts;
using Trackdub.Contracts.Licensing;
using Trackdub.Application.Projects;
using Trackdub.Application.Transcripts;
using Trackdub.Application.Transcripts.Pipeline;
using Trackdub.Application.Transcripts.Stages;
using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain.AudioQuality;
using Trackdub.Domain.Media;
using Trackdub.Domain.Projects;
using Trackdub.Domain.Speakers;
using Trackdub.Domain.StageRuns;
using Trackdub.Domain.Transcript;
using Trackdub.Domain.Translation;
using Trackdub.Domain.Tts;
using Trackdub.Domain.VisualTracking;
using Trackdub.Infrastructure.Persistence.Sqlite;
using Trackdub.TestDoubles;

namespace Trackdub.Application.Tests;

public sealed class SpeakerDiarizationStageTests
{
    private readonly FakeArtifactStore artifactStore = new();
    private readonly FakeFileFingerprintService fingerprintService = new();
    private readonly FakeMediaAssetRepository mediaAssetRepository = new();
    private readonly FakeSpeakerRepository speakerRepository = new();
    private readonly FakeProjectStageRunStore stageRunStore = new();
    private readonly FakeDiarizationEngine diarizationEngine = new();
    private readonly FakeTranscriptRepository transcriptRepository = new();
    private readonly FakeTtsTakeRepository ttsTakeRepository = new();
    private readonly FakeVoiceAssignmentRepository voiceAssignmentRepository = new();
    private readonly FakeSpeakerConsentService speakerConsentService = new();
    private readonly FakeReferenceClipAnalyzer referenceClipAnalyzer = new();
    private readonly FakeReferenceClipTrimmer referenceClipTrimmer = new();

    private readonly Guid projectId = Guid.NewGuid();
    private readonly Guid mediaAssetId = Guid.NewGuid();

    private SpeakerReferenceClipService BuildReferenceClipService() =>
        new SpeakerReferenceClipService(
            artifactStore,
            new FakeAudioClipExtractor(),
            fingerprintService,
            mediaAssetRepository,
            voiceAssignmentRepository,
            ttsTakeRepository,
            referenceClipAnalyzer,
            referenceClipTrimmer);

    private SpeakerAssignmentService BuildSpeakerAssignmentService(
        ISpeakerRepository? speakers = null,
        IProjectStageRunStore? stageRuns = null,
        ISpeakerDiarizationEngine? engine = null,
        ITranscriptRepository? transcripts = null,
        ISpeakerConsentService? consents = null,
        IVoiceAssignmentRepository? voices = null,
        IVisualMapRepository? visualMaps = null) =>
        new SpeakerAssignmentService(
            speakers ?? speakerRepository,
            transcripts ?? transcriptRepository,
            new SegmentEditingService(transcripts ?? transcriptRepository, ttsTakeRepository, BuildArtifactWriter()),
            artifactStore,
            stageRuns ?? stageRunStore,
            diarizationEngine,
            BuildReferenceClipService(),
            BuildArtifactWriter(),
            new DiarizationStageHandler(
                engine ?? diarizationEngine,
                new WritingModelDownloader(),
                modelCacheRoot: Path.Join(Path.GetTempPath(), "trackdub-tests", Guid.NewGuid().ToString("N")),
                expectedSha256: SortFormerTestFixtures.ExpectedSha256),
            speakerConsentService: consents ?? speakerConsentService,
            voiceAssignmentRepository: voices ?? voiceAssignmentRepository,
            visualMapRepository: visualMaps);

    private TranscriptArtifactWriter BuildArtifactWriter() =>
        new TranscriptArtifactWriter(artifactStore, fingerprintService, mediaAssetRepository);

    private TranscriptProjectState BuildRerunDiarizationState()
    {
        DateTimeOffset now = DateTimeOffset.UtcNow;
        var project = new TrackdubProject(projectId, "Test Project", now, now);
        var mediaAsset = new MediaAsset(
            mediaAssetId,
            projectId,
            "media/normalized_audio.wav",
            "normalized_audio.wav",
            "abc123",
            1024L,
            now,
            "wav",
            DurationSeconds: 30.0,
            HasAudio: true,
            HasVideo: false,
            now);
        var audioArtifact = new ProjectArtifact(
            Guid.NewGuid(),
            projectId,
            mediaAssetId,
            ArtifactKind.NormalizedAudio,
            "media/normalized_audio.wav",
            "hash-normalized_audio.wav",
            1024L,
            DurationSeconds: 30.0,
            SampleRate: 16000,
            ChannelCount: 1,
            now);
        artifactStore.Seed("media/normalized_audio.wav");
        mediaAssetRepository.SaveArtifactAsync(audioArtifact, TestContext.Current.CancellationToken).GetAwaiter().GetResult();

        TranscriptRevision revision = TranscriptRevision.Create(projectId, null, 1, now);
        Guid speakerId = Guid.NewGuid();
        TranscriptSegment segment = TranscriptSegment.Create(
            revision.Id,
            segmentIndex: 0,
            startSeconds: 0d,
            endSeconds: 12d,
            text: "Hello world",
            speakerId,
            detectedLanguage: "en");
        transcriptRepository.Seed(revision, [segment]);

        var openResult = new OpenProjectResult(
            project,
            mediaAsset,
            SourceReference: null,
            SourceMediaStatus.Available,
            SourceStatusMessage: null,
            Artifacts: [audioArtifact],
            TranscriptLanguage: "en");

        return new TranscriptProjectState(
            openResult,
            revision,
            [segment],
            Speakers: [new ProjectSpeaker(speakerId, projectId, "Speaker 1", now)],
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
            TtsTakes: [],
            TtsSegmentStates: [],
            VoiceAssignmentWarnings: []);
    }

    private TranscriptGenerationContext BuildContext(bool enableDiarization)
    {
        var project = new TrackdubProject(projectId, "Test Project", DateTimeOffset.UtcNow, DateTimeOffset.UtcNow);
        var mediaAsset = new MediaAsset(
            mediaAssetId,
            projectId,
            "media/source.mp4",
            "source.mp4",
            "abc123",
            1024L,
            DateTimeOffset.UtcNow,
            "mp4",
            DurationSeconds: 30.0,
            HasAudio: true,
            HasVideo: true,
            DateTimeOffset.UtcNow);

        var audioArtifact = new ProjectArtifact(
            Guid.NewGuid(),
            projectId,
            mediaAssetId,
            ArtifactKind.NormalizedAudio,
            "media/normalized_audio.wav",
            "sha256hash",
            1024L,
            DurationSeconds: 30.0,
            SampleRate: 16000,
            ChannelCount: 1,
            DateTimeOffset.UtcNow);

        // Seed the artifact path so artifactStore.GetPath returns a usable value
        artifactStore.Seed("media/normalized_audio.wav");

        TranscriptAudioRoutingPlan routingPlan = TranscriptAudioRoutingPlan.Raw(
            audioArtifact,
            SpeechAudioSourceKind.FullMix);

        var context = new TranscriptGenerationContext(
            project,
            mediaAsset,
            audioArtifact,
            routingPlan,
            enableDiarization,
            sourceLanguage: null);

        return context with { SpeechRegions = [new SpeechRegion(0, 0.0, 30.0)] };
    }

    [Fact]
    public void SpeakerAssignmentAndPersistenceStage_UsesDistinctStageName()
    {
        TranscriptArtifactWriter artifactWriter = BuildArtifactWriter();
        SpeakerAssignmentService speakerAssignmentService = BuildSpeakerAssignmentService();
        var stage = new SpeakerAssignmentAndPersistenceStage(
            speakerAssignmentService,
            transcriptRepository,
            artifactWriter,
            artifactStore,
            stageRunStore);

        Assert.Equal("speaker-assignment", stage.StageName);
    }

    [Fact]
    public void SpeakerAssignmentService_RequiresDiarizationStageHandler()
    {
        Assert.Throws<ArgumentNullException>(() =>
            new SpeakerAssignmentService(
                speakerRepository,
                transcriptRepository,
                new SegmentEditingService(transcriptRepository, ttsTakeRepository, BuildArtifactWriter()),
                artifactStore,
                stageRunStore,
                diarizationEngine,
                BuildReferenceClipService(),
                BuildArtifactWriter(),
                diarizationStageHandler: null!));
    }

    [Theory]
    [InlineData("renumbered", true, true)]
    [InlineData("drift", false, true)]
    [InlineData("split", false, true)]
    [InlineData("merge", false, false)]
    [InlineData("overlap", false, true)]
    [InlineData("intersection", false, false)]
    [InlineData("same-start", false, false)]
    [InlineData("unassigned", false, true)]
    [InlineData("foreign-media", false, false)]
    [InlineData("unknown", false, true)]
    [InlineData("changed-source", false, false)]
    [InlineData("prior-merge", false, false)]
    [InlineData("missing-artifact", false, false)]
    [InlineData("uncovered", true, true)]
    public async Task RerunDiarizationAsync_reuses_only_uncontested_speaker_timelines(
        string scenario, bool retainFirst, bool retainSecond)
    {
        TranscriptProjectState state = BuildRerunDiarizationState();
        Guid priorRun = Guid.NewGuid();
        ProjectSpeaker first = state.Speakers.Single().Rename("Michael");
        ProjectSpeaker second = ProjectSpeaker.Create(projectId, "Jo", DateTimeOffset.UtcNow);
        double end = scenario == "intersection" ? 5.1 : 5;
        SpeakerTurn[] previous =
        [
            SpeakerTurn.Create(projectId, first.Id, 0, end, stageRunId: priorRun),
            SpeakerTurn.Create(projectId, second.Id, scenario == "same-start" ? 0 : 5, 8, stageRunId: priorRun),
            SpeakerTurn.Create(projectId, first.Id, 8, 12, stageRunId: priorRun)
        ];
        await BuildArtifactWriter().WriteDiarizationArtifactAsync(new DiarizationArtifactWriteRequest
        {
            ProjectId = projectId,
            MediaAsset = state.ProjectState.MediaAsset!,
            Speakers = [first, second],
            Turns = previous,
            StageRunId = priorRun
        }, TestContext.Current.CancellationToken);
        ProjectArtifact evidence = Assert.Single(mediaAssetRepository.Artifacts, a => a.Kind == ArtifactKind.DiarizationResult);
        if (scenario == "foreign-media")
        {
            evidence = evidence with { MediaAssetId = Guid.NewGuid() };
        }
        if (scenario == "missing-artifact")
        {
            evidence = evidence with { RelativePath = "missing-diarization.json" };
        }
        if (scenario == "prior-merge")
        {
            previous = previous.Select(t => t with { SpeakerId = second.Id }).ToArray();
        }
        TranscriptSegment segment = state.TranscriptSegments.Single() with
        {
            StartSeconds = scenario == "uncovered" ? 13 : 0,
            EndSeconds = scenario == "uncovered" ? 14 : 5,
            SpeakerId = scenario == "unassigned" ? null : second.Id,
            SpeakerAssignmentOrigin = scenario == "unassigned"
                ? SpeakerAssignmentOrigin.Manual : SpeakerAssignmentOrigin.Automatic
        };
        state = state with
        {
            ProjectState = state.ProjectState with
            {
                Artifacts = [.. state.ProjectState.Artifacts, evidence],
                SourceStatus = scenario == "changed-source" ? SourceMediaStatus.Changed : SourceMediaStatus.Available
            },
            Speakers = [first, second],
            SpeakerTurns = previous,
            TranscriptSegments = [segment]
        };
        await transcriptRepository.SaveRevisionAsync(state.CurrentTranscriptRevision!, state.TranscriptSegments, TestContext.Current.CancellationToken);
        speakerRepository.Seed(state.Speakers, previous);
        string? key = scenario == "unknown" ? null : "spk_1";
        diarizationEngine.OverrideTurns =
        [
            new(key, 0, scenario == "drift" ? 4.9 : end, HasOverlap: scenario == "overlap"),
            new(scenario == "merge" ? key : "spk_0", 5, 8),
            new(scenario == "split" ? "spk_2" : key, 8, 12)
        ];

        await BuildSpeakerAssignmentService().RerunDiarizationAsync(
            state, new RerunDiarizationRequest(), TestContext.Current.CancellationToken);

        Assert.Equal(retainFirst, speakerRepository.Turns[0].SpeakerId == first.Id);
        Assert.Equal(retainSecond, speakerRepository.Turns[1].SpeakerId == second.Id);
        Assert.Equal(retainFirst, speakerRepository.Turns[2].SpeakerId == first.Id);
        Assert.All(speakerRepository.Turns, turn => Assert.NotEqual(priorRun, turn.StageRunId));
        Assert.Single(speakerRepository.Speakers, speaker => speaker.Id == first.Id);
        Assert.Single(speakerRepository.Speakers, speaker => speaker.Id == second.Id);
        var token = TestContext.Current.CancellationToken;
        var revision = await transcriptRepository.GetCurrentRevisionAsync(projectId, token);
        var updated = Assert.Single(await transcriptRepository.GetSegmentsAsync(revision!.Id, token));
        Assert.Equal(scenario is "unassigned" or "uncovered" ? segment.SpeakerId : speakerRepository.Turns[0].SpeakerId,
            updated.SpeakerId);
    }

    [Fact]
    public async Task Cached_diarization_resolves_merge_chains_without_mutating_the_original()
    {
        var source = ProjectSpeaker.Create(projectId, "Source", DateTimeOffset.UtcNow);
        var middle = ProjectSpeaker.Create(projectId, "Middle", DateTimeOffset.UtcNow);
        var survivor = ProjectSpeaker.Create(projectId, "Current", DateTimeOffset.UtcNow);
        speakerRepository.Seed([source, middle, survivor]);
        speakerRepository.SeedReferences(mergedSpeakerTargets: new Dictionary<Guid, Guid>
        {
            [source.Id] = middle.Id,
            [middle.Id] = survivor.Id
        });
        var turn = SpeakerTurn.Create(projectId, source.Id, 0, 1);
        var cached = new SpeakerAssignmentResult([source, middle], [turn], new Dictionary<int, Guid> { [0] = source.Id });
        var resolved = await BuildSpeakerAssignmentService().ResolveMergedSpeakersAsync(
            projectId, cached, TestContext.Current.CancellationToken);

        Assert.Equal(survivor, Assert.Single(resolved.Speakers));
        Assert.Equal(turn with { SpeakerId = survivor.Id }, Assert.Single(resolved.Turns));
        Assert.Equal(survivor.Id, resolved.SegmentSpeakerIdsByIndex[0]);
        Assert.Equal(source.Id, cached.SegmentSpeakerIdsByIndex[0]);
    }

    [Fact]
    public async Task Editor_keeps_original_expectation_when_another_writer_commits_after_preflight()
    {
        var state = BuildRerunDiarizationState();
        var segment = Assert.Single(state.TranscriptSegments);
        var newer = TranscriptRevision.Create(projectId, null, 2, DateTimeOffset.UtcNow);
        transcriptRepository.BeforeConditionalSave = () => transcriptRepository.Seed(newer, []);
        var editor = new SegmentEditingService(transcriptRepository, ttsTakeRepository, BuildArtifactWriter());
        await Assert.ThrowsAsync<InvalidOperationException>(() => editor.SaveEditsAsync(state,
            new SaveTranscriptEditsRequest(state.CurrentTranscriptRevision!.Id, [new EditedTranscriptSegment(segment.Id, "Edited")]),
            TestContext.Current.CancellationToken));
        Assert.Equal(newer, transcriptRepository.Revisions.Last());
        Assert.Equal(2, transcriptRepository.Revisions.Count);
    }

    [Fact]
    public async Task Stale_editor_cannot_restore_speaker_assignment_from_before_in_place_merge()
    {
        TranscriptProjectState state = BuildRerunDiarizationState();
        TranscriptSegment segment = Assert.Single(state.TranscriptSegments);
        Guid survivor = Guid.NewGuid();
        await transcriptRepository.ReassignSpeakerAsync(projectId, segment.SpeakerId!.Value, survivor, TestContext.Current.CancellationToken);
        var editor = new SegmentEditingService(transcriptRepository, ttsTakeRepository, BuildArtifactWriter());
        await Assert.ThrowsAsync<InvalidOperationException>(() => editor.SaveEditsAsync(state,
            new SaveTranscriptEditsRequest(state.CurrentTranscriptRevision!.Id, [new EditedTranscriptSegment(segment.Id, "Changed text")]),
            TestContext.Current.CancellationToken));
        Assert.Equal(survivor, Assert.Single(await transcriptRepository.GetSegmentsAsync(state.CurrentTranscriptRevision!.Id, TestContext.Current.CancellationToken)).SpeakerId);
        Assert.Single(transcriptRepository.Revisions);
    }

    [Fact]
    public async Task Stale_create_speaker_request_does_not_create_an_orphan()
    {
        TranscriptProjectState state = BuildRerunDiarizationState();
        speakerRepository.Seed(state.Speakers, []);
        transcriptRepository.Seed(TranscriptRevision.Create(projectId, null, 2, DateTimeOffset.UtcNow), []);
        await Assert.ThrowsAsync<InvalidOperationException>(() => BuildSpeakerAssignmentService().CreateSpeakerFromSegmentsAsync(state,
            new CreateSpeakerFromSegmentsRequest(state.CurrentTranscriptRevision!.Id, [Assert.Single(state.TranscriptSegments).Id]),
            TestContext.Current.CancellationToken));
        Assert.Single(speakerRepository.Speakers);
    }
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task RerunDiarizationAsync_aborts_before_replacing_turns_when_its_snapshot_is_stale(bool merge)
    {
        var state = BuildRerunDiarizationState();
        var speaker = state.Speakers.Single();
        var surviving = ProjectSpeaker.Create(projectId, "Other", DateTimeOffset.UtcNow);
        var old = SpeakerTurn.Create(projectId, speaker.Id, 0, 5);
        speakerRepository.Seed([speaker, surviving], [old]);
        if (merge)
        {
            speakerRepository.SeedReferences(mergedSpeakerTargets: new Dictionary<Guid, Guid> { [speaker.Id] = surviving.Id });
        }
        else
        {
            transcriptRepository.Seed(TranscriptRevision.Create(projectId, null, 2, DateTimeOffset.UtcNow), []);
        }

        await Assert.ThrowsAsync<InvalidOperationException>(() => BuildSpeakerAssignmentService()
            .RerunDiarizationAsync(state, new RerunDiarizationRequest(), TestContext.Current.CancellationToken));
        Assert.Equal(old, Assert.Single(speakerRepository.Turns));
        Assert.Equal(merge ? 1 : 2, transcriptRepository.Revisions.Count);
    }

    [Fact]
    public async Task Merge_requested_during_turn_replacement_waits_for_transcript_publication()
    {
        var state = BuildRerunDiarizationState();
        var service = BuildSpeakerAssignmentService();
        var token = TestContext.Current.CancellationToken;
        Task? merge = null;
        bool pendingAtReplacement = false;
        speakerRepository.BeforeReplace = () =>
        {
            merge = service.MergeSpeakersAsync(state, new MergeSpeakersRequest(
                state.Speakers.Single().Id, Guid.NewGuid()), token);
            pendingAtReplacement = !merge.IsCompleted;
        };

        await service.RerunDiarizationAsync(state, new RerunDiarizationRequest(), token);
        Assert.True(pendingAtReplacement);
        Assert.NotNull(merge);
        await merge.WaitAsync(token);
        Assert.Equal(2, transcriptRepository.Revisions.Count);
    }

    [Fact]
    public async Task Tts_voice_assignment_requested_during_turn_replacement_waits_and_is_rejected()
    {
        CancellationToken token = TestContext.Current.CancellationToken;
        TranscriptProjectState state = await BuildAutomaticPlaceholderStateAsync(token);
        TranslationRevision translationRevision = TranslationRevision.Create(
            projectId,
            stageRunId: null,
            state.CurrentTranscriptRevision!.Id,
            "es",
            revisionNumber: 1,
            DateTimeOffset.UtcNow,
            translationProvider: "fake",
            modelId: "fake-translation-model");
        state = state with
        {
            CurrentTranslationRevision = translationRevision,
            TranslatedSegments = [TranslatedSegment.Create(translationRevision.Id, 0, 0.0, 2.0, "Linea traducida.")],
            SelectedTranslationTargetLanguage = "es",
            SpeakerTurns = [],
            VoiceAssignments = []
        };
        SpeakerAssignmentService speakerAssignmentService = BuildSpeakerAssignmentService();
        var ttsEngine = new FakeTtsEngine { SampleRate = 1000, DurationSamples = 1000 };
        TtsOrchestrationService ttsService = BuildTtsOrchestrationService(ttsEngine);
        Guid speakerId = state.Speakers[0].Id;
        Task? write = null;
        bool pendingAtReplacement = false;
        speakerRepository.BeforeReplace = () =>
        {
            write = ttsService.GenerateTtsForAllSpeakersAsync(
                state,
                new GenerateTtsForAllSpeakersRequest(
                    VoiceIdsBySpeakerId: new Dictionary<Guid, string>
                    {
                        [speakerId] = "am_adam"
                    }),
                token);
            pendingAtReplacement = !write.IsCompleted;
        };

        await speakerAssignmentService.RerunDiarizationAsync(state, new RerunDiarizationRequest(), token);

        Assert.True(pendingAtReplacement);
        Assert.NotNull(write);
        InvalidOperationException exception = await Assert.ThrowsAsync<InvalidOperationException>(() => write);
        Assert.Equal("The speaker changed. Reload before saving.", exception.Message);
        Assert.Empty(voiceAssignmentRepository.All);
    }

    [Fact]
    public async Task RerunDiarizationAsync_writes_diarization_artifact_and_reassigns_speakers()
    {
        _ = BuildArtifactWriter();
        SpeakerAssignmentService speakerAssignmentService = BuildSpeakerAssignmentService();
        TranscriptProjectState state = BuildRerunDiarizationState();
        var request = new RerunDiarizationRequest();

        await speakerAssignmentService.RerunDiarizationAsync(state, request, TestContext.Current.CancellationToken);

        // Diarization artifacts are now written to run-scoped paths (atomic pointer swap via DB).
        ProjectArtifact diarizationArtifact = Assert.Single(
            mediaAssetRepository.Artifacts,
            artifact => artifact.Kind == ArtifactKind.DiarizationResult);
        Assert.StartsWith("pipeline/diarization-result-", diarizationArtifact.RelativePath, StringComparison.Ordinal);
        Assert.True(
            artifactStore.Blobs.ContainsKey(diarizationArtifact.RelativePath),
            $"Expected blob at '{diarizationArtifact.RelativePath}' but it was not written.");
        IReadOnlyList<TranscriptSegment> revisedSegments = await transcriptRepository.GetSegmentsAsync(
            state.CurrentTranscriptRevision!.Id,
            TestContext.Current.CancellationToken);
        Assert.All(revisedSegments, segment => Assert.NotEqual(Guid.Empty, segment.SpeakerId));
    }

    [Fact]
    public async Task RerunDiarizationAsync_replaces_the_default_speaker_in_sqlite_and_stays_stable_when_repeated()
    {
        CancellationToken token = TestContext.Current.CancellationToken;
        string root = Path.Join(Path.GetTempPath(), "trackdub-tests", Guid.NewGuid().ToString("N"));
        var database = new SqliteProjectDatabase(root);
        var now = DateTimeOffset.UtcNow;
        await new SqliteProjectRepository(database).InitializeAsync(new TrackdubProject(projectId, "Test Project", now, now), token);
        var sqliteSpeakers = new SqliteSpeakerRepository(database);
        ProjectSpeaker placeholder = await sqliteSpeakers.EnsureDefaultSpeakerAsync(projectId, token);
        TranscriptProjectState state = BuildRerunDiarizationState();
        TranscriptSegment segment = Assert.Single(state.TranscriptSegments) with
        {
            SpeakerId = placeholder.Id,
            SpeakerAssignmentOrigin = SpeakerAssignmentOrigin.Automatic,
        };
        await transcriptRepository.SaveRevisionAsync(state.CurrentTranscriptRevision!, [segment], token);
        state = state with { Speakers = [placeholder], TranscriptSegments = [segment] };
        SpeakerAssignmentService service = BuildSpeakerAssignmentService(
            sqliteSpeakers,
            new SqliteProjectStageRunStore(database),
            new NonOverlappingDiarizationEngine());

        for (int run = 0; run < 2; run++)
        {
            await service.RerunDiarizationAsync(state, new RerunDiarizationRequest(), token);

            IReadOnlyList<ProjectSpeaker> speakers = await sqliteSpeakers.ListSpeakersAsync(projectId, token);
            IReadOnlyList<SpeakerTurn> turns = await sqliteSpeakers.ListTurnsAsync(projectId, token);
            Assert.Equal(["Speaker 1", "Speaker 2"], speakers.Select(speaker => speaker.DisplayName).Order());
            Assert.All(speakers, speaker => Assert.Contains(turns, turn => turn.SpeakerId == speaker.Id));
            Assert.Equal(placeholder.Id, turns.MinBy(turn => turn.StartSeconds)!.SpeakerId);

            TranscriptRevision revision = (await transcriptRepository.GetCurrentRevisionAsync(projectId, token))!;
            state = state with
            {
                ProjectState = state.ProjectState with { Artifacts = [.. state.ProjectState.Artifacts, .. mediaAssetRepository.Artifacts] },
                CurrentTranscriptRevision = revision,
                TranscriptSegments = await transcriptRepository.GetSegmentsAsync(revision.Id, token),
                Speakers = speakers,
                SpeakerTurns = turns,
            };
        }
    }

    // The fake engine flags its second turn as overlapping. An identical replay still proves that voice. Moving its
    // boundary does not, and then only an untouched speaker may take it over.
    [Theory]
    [InlineData("untouched", false)]
    [InlineData("untouched", true)]
    [InlineData("renamed", false)]
    [InlineData("renamed", true)]
    [InlineData("voice-assigned", false)]
    [InlineData("voice-assigned", true)]
    [InlineData("voice-assigned-mid-run", false)]
    [InlineData("voice-assigned-mid-run", true)]
    [InlineData("face-confirmed", false)]
    [InlineData("face-confirmed", true)]
    [InlineData("consented", false)]
    [InlineData("consented", true)]
    [InlineData("manually-assigned", false)]
    [InlineData("manually-assigned", true)]
    public async Task RerunDiarizationAsync_does_not_accumulate_speakers_in_sqlite(string protection, bool boundaryMoves)
    {
        CancellationToken token = TestContext.Current.CancellationToken;
        string root = Path.Join(Path.GetTempPath(), "trackdub-tests", Guid.NewGuid().ToString("N"));
        var database = new SqliteProjectDatabase(root);
        var now = DateTimeOffset.UtcNow;
        await new SqliteProjectRepository(database).InitializeAsync(new TrackdubProject(projectId, "Test Project", now, now), token);
        var speakers = new SqliteSpeakerRepository(database);
        var transcripts = new SqliteTranscriptRepository(database);
        var voices = new SqliteVoiceAssignmentRepository(database);
        var consents = new SqliteSpeakerConsentService(database);
        TranscriptProjectState state = BuildRerunDiarizationState();
        ProjectSpeaker placeholder = await speakers.EnsureDefaultSpeakerAsync(projectId, token);
        TranscriptRevision initial = state.CurrentTranscriptRevision!;
        TranscriptSegment[] segments =
        [
            TranscriptSegment.Create(initial.Id, 0, 0, 5.8, "Hello", placeholder.Id, "en",
                speakerAssignmentOrigin: SpeakerAssignmentOrigin.Automatic),
            TranscriptSegment.Create(initial.Id, 1, 6, 11.8, "World", placeholder.Id, "en",
                speakerAssignmentOrigin: SpeakerAssignmentOrigin.Automatic)
        ];
        await transcripts.SaveRevisionAsync(initial, segments, token);
        state = state with { Speakers = [placeholder], TranscriptSegments = segments };
        var engine = new HookedDiarizationEngine(diarizationEngine)
        {
            LastExecutionSummary = new StageRuntimeExecutionSummary("cpu", "cpu", "model-a"),
        };
        var visualMaps = new StubVisualMapRepository();
        SpeakerAssignmentService service = BuildSpeakerAssignmentService(
            speakers, new SqliteProjectStageRunStore(database), engine,
            transcripts: transcripts, consents: consents, voices: voices, visualMaps: visualMaps);

        async Task<TranscriptProjectState> RerunAndReloadAsync(TranscriptProjectState current)
        {
            await service.RerunDiarizationAsync(current, new RerunDiarizationRequest(), token);
            TranscriptRevision revision = (await transcripts.GetCurrentRevisionAsync(projectId, token))!;
            return current with
            {
                ProjectState = current.ProjectState with { Artifacts = [.. mediaAssetRepository.Artifacts] },
                CurrentTranscriptRevision = revision,
                TranscriptSegments = await transcripts.GetSegmentsAsync(revision.Id, token),
                Speakers = await speakers.ListSpeakersAsync(projectId, token),
                SpeakerTurns = await speakers.ListTurnsAsync(projectId, token),
            };
        }

        state = await RerunAndReloadAsync(state);
        Guid[] detected = state.SpeakerTurns.Select(turn => turn.SpeakerId).ToArray();
        Guid overlapping = detected[1];
        switch (protection)
        {
            case "renamed":
                await speakers.RenameSpeakerAsync(projectId, overlapping, "Alice", token);
                break;
            case "voice-assigned":
                VoiceAssignment assignment = VoiceAssignment.Create(projectId, overlapping, "voice");
                await voices.SaveAsync(assignment, token);
                state = state with { VoiceAssignments = [assignment] };
                break;
            case "voice-assigned-mid-run":
                engine.DuringDiarization = () =>
                    voices.SaveAsync(VoiceAssignment.Create(projectId, overlapping, "voice"), token);
                break;
            case "face-confirmed":
                visualMaps.Current = new VisualMapRevision(Guid.NewGuid(), null, now, new VisualMap(
                    new VisualSourceKey(projectId, mediaAssetId, "abc123", 0, 1, 1000, 0, 1000, 16, 16, 0, 1, 1, "test"),
                    [], [],
                    [new SpeakerVisualBinding(overlapping, Guid.NewGuid(), new VisualInterval(0, 1), BindingStatus.Confirmed)],
                    []));
                break;
            case "consented":
                await consents.RecordConsentAsync(projectId, overlapping, false, null, token);
                break;
            case "manually-assigned":
                TranscriptRevision manual = TranscriptRevision.Create(projectId, null, state.CurrentTranscriptRevision!.RevisionNumber + 1, now);
                TranscriptSegment[] assigned = state.TranscriptSegments.Select(segment => TranscriptSegment.Create(
                    manual.Id, segment.SegmentIndex, segment.StartSeconds, segment.EndSeconds, segment.Text, segment.SpeakerId, "en",
                    speakerAssignmentOrigin: segment.SegmentIndex == 1 ? SpeakerAssignmentOrigin.Manual : SpeakerAssignmentOrigin.Automatic)).ToArray();
                await transcripts.SaveRevisionAsync(manual, assigned, token);
                state = state with { CurrentTranscriptRevision = manual, TranscriptSegments = assigned };
                break;
        }
        state = state with { Speakers = await speakers.ListSpeakersAsync(projectId, token) };
        string[] names = state.Speakers.Select(speaker => speaker.DisplayName).ToArray();
        if (boundaryMoves)
        {
            diarizationEngine.OverrideTurns =
            [
                new DiarizedSpeakerTurn("spk_0", 0.0, 5.8, Confidence: 0.9, HasOverlap: false),
                new DiarizedSpeakerTurn("spk_1", 6.0, 11.5, Confidence: 0.9, HasOverlap: true),
            ];
        }

        for (int run = 0; run < 3; run++)
        {
            state = await RerunAndReloadAsync(state);

            Guid[] silent = state.Speakers.Select(speaker => speaker.Id)
                .Except(state.SpeakerTurns.Select(turn => turn.SpeakerId)).ToArray();
            if (protection == "untouched" || !boundaryMoves)
            {
                Assert.Empty(silent);
                Assert.Equal(detected, state.SpeakerTurns.Select(turn => turn.SpeakerId));
                Assert.Equal(names, state.Speakers.Select(speaker => speaker.DisplayName));
            }
            else
            {
                // The protected identity is never handed to an unproven voice, and only one stand-in is added.
                Assert.Equal([overlapping], silent);
                Assert.Equal(3, state.Speakers.Count);
                Assert.Contains(state.Speakers, speaker => speaker.Id == overlapping);
            }
        }
    }

    // The pipeline and the standalone stage identify speakers through CreateDiarizationAsync, with no project state.
    [Theory]
    [InlineData("untouched", false)]
    [InlineData("untouched", true)]
    [InlineData("renamed", false)]
    [InlineData("renamed-overlapping", false)]
    [InlineData("consented-overlapping", false)]
    [InlineData("changed-audio", false)]
    [InlineData("consented-overlapping-same-model", false)]
    [InlineData("consented-overlapping-other-model", false)]
    public async Task CreateDiarizationAsync_does_not_accumulate_speakers_in_sqlite(string scenario, bool placeholderFirst)
    {
        CancellationToken token = TestContext.Current.CancellationToken;
        string root = Path.Join(Path.GetTempPath(), "trackdub-tests", Guid.NewGuid().ToString("N"));
        var database = new SqliteProjectDatabase(root);
        var now = DateTimeOffset.UtcNow;
        await new SqliteProjectRepository(database).InitializeAsync(new TrackdubProject(projectId, "Test Project", now, now), token);
        var speakers = new SqliteSpeakerRepository(database);
        var transcripts = new SqliteTranscriptRepository(database);
        if (placeholderFirst)
        {
            ProjectSpeaker placeholder = await speakers.EnsureDefaultSpeakerAsync(projectId, token);
            TranscriptRevision revision = TranscriptRevision.Create(projectId, null, 1, now);
            await transcripts.SaveRevisionAsync(revision,
                [TranscriptSegment.Create(revision.Id, 0, 0, 5.8, "Hello", placeholder.Id, "en",
                    speakerAssignmentOrigin: SpeakerAssignmentOrigin.Automatic)],
                token);
        }

        TranscriptProjectState state = BuildRerunDiarizationState();
        var consents = new SqliteSpeakerConsentService(database);
        var reportingEngine = new HookedDiarizationEngine(
            scenario is "renamed" or "changed-audio" ? new NonOverlappingDiarizationEngine() : diarizationEngine);
        if (scenario.EndsWith("-model", StringComparison.Ordinal))
        {
            reportingEngine.LastExecutionSummary = new StageRuntimeExecutionSummary("cpu", "cpu", "model-a");
        }

        SpeakerAssignmentService service = BuildSpeakerAssignmentService(
            speakers,
            new SqliteProjectStageRunStore(database),
            reportingEngine,
            transcripts: transcripts,
            consents: consents);

        async Task<DiarizationResult> IdentifyAsync(string audio = "audio.wav")
        {
            DiarizationResult result = (await service.CreateDiarizationAsync(projectId, mediaAssetId, audio, 30,
                [new SpeechRegion(0, 0, 12)], null, null, false, null, token))!;
            await BuildArtifactWriter().WriteDiarizationArtifactAsync(new DiarizationArtifactWriteRequest
            {
                ProjectId = projectId,
                MediaAsset = state.ProjectState.MediaAsset!,
                Speakers = result.Speakers,
                Turns = result.Turns,
                StageRunId = result.Turns[0].StageRunId!.Value,
                Audio = Assert.Single(state.ProjectState.Artifacts) with { Sha256 = $"hash-{audio}" }
            }, token);
            return result;
        }

        Guid[] detected = (await IdentifyAsync()).Turns.Select(turn => turn.SpeakerId).ToArray();
        if (scenario != "untouched")
        {
            await speakers.RenameSpeakerAsync(projectId, detected[1], "Alice", token);
        }

        if (scenario.EndsWith("-model", StringComparison.Ordinal))
        {
            await consents.RecordConsentAsync(projectId, detected[1], false, null, token);
            if (scenario == "consented-overlapping-other-model")
            {
                reportingEngine.LastExecutionSummary = new StageRuntimeExecutionSummary("cpu", "cpu", "model-b");
            }

            DiarizationResult replay = await IdentifyAsync();

            Assert.Equal(
                scenario == "consented-overlapping-same-model",
                replay.Turns.Any(turn => turn.SpeakerId == detected[1]));
            return;
        }

        // Identical boundaries do not prove the voice for these, so the identity stays put without turns.
        if (scenario is "consented-overlapping" or "changed-audio")
        {
            if (scenario == "consented-overlapping")
            {
                await consents.RecordConsentAsync(projectId, detected[1], false, null, token);
            }

            DiarizationResult unproven = await IdentifyAsync(scenario == "changed-audio" ? "other.wav" : "audio.wav");

            Assert.DoesNotContain(unproven.Turns, turn => turn.SpeakerId == detected[1]);
            Assert.Contains(await speakers.ListSpeakersAsync(projectId, token), speaker => speaker.Id == detected[1]);
            return;
        }

        for (int run = 0; run < 3; run++)
        {
            DiarizationResult result = await IdentifyAsync();

            var all = await speakers.ListSpeakersAsync(projectId, token);
            var turns = await speakers.ListTurnsAsync(projectId, token);
            Guid[] silent = all.Select(speaker => speaker.Id).Except(turns.Select(turn => turn.SpeakerId)).ToArray();
            Assert.Empty(silent);
            Assert.Equal(detected, turns.Select(turn => turn.SpeakerId));
            Assert.Equal(2, result.Speakers.Count);

            if (scenario != "untouched")
            {
                Assert.Equal("Alice", all.Single(speaker => speaker.Id == detected[1]).DisplayName);
            }
        }
    }

    // An unreadable map may hold a confirmed face link, so no speaker is reused; identification still succeeds.
    [Fact]
    public async Task CreateDiarizationAsync_does_not_reuse_speakers_when_the_visual_map_is_unreadable()
    {
        CancellationToken token = TestContext.Current.CancellationToken;
        ProjectSpeaker existing = await speakerRepository.EnsureDefaultSpeakerAsync(projectId, token);
        SpeakerAssignmentService service = BuildSpeakerAssignmentService(
            visualMaps: new StubVisualMapRepository { ReadFailure = new InvalidDataException("integrity check failed") });

        DiarizationResult? result = await service.CreateDiarizationAsync(projectId, mediaAssetId, "audio.wav", 30,
            [new SpeechRegion(0, 0, 12)], null, null, false, null, token);

        Assert.NotNull(result);
        Assert.DoesNotContain(result.Turns, turn => turn.SpeakerId == existing.Id);
    }

    [Fact]
    public async Task CreateDiarizationAsync_waits_for_the_commit_gate_before_reusing_speakers()
    {
        CancellationToken token = TestContext.Current.CancellationToken;
        var diarized = new TaskCompletionSource();
        var engine = new HookedDiarizationEngine(diarizationEngine)
        {
            DuringDiarization = () =>
            {
                diarized.SetResult();
                return Task.CompletedTask;
            }
        };
        Task<DiarizationResult?> identification;
        using (var writer = new TranscriptCommitGate(projectId))
        {
            await writer.EnterAsync(token);
            identification = BuildSpeakerAssignmentService(engine: engine).CreateDiarizationAsync(projectId, mediaAssetId, "audio.wav", 30,
                [new SpeechRegion(0, 0, 12)], null, null, false, null, token);

            await diarized.Task.WaitAsync(token);
            // Publication follows inference within milliseconds unless the gate holds it back.
            Assert.NotSame(identification, await Task.WhenAny(identification, Task.Delay(TimeSpan.FromSeconds(1), token)));
            Assert.Empty(speakerRepository.Turns);
        }

        Assert.NotNull(await identification);
        Assert.NotEmpty(speakerRepository.Turns);
    }

    [Theory]
    [InlineData("current")]
    [InlineData("not-recorded")]
    [InlineData("missing-file")]
    [InlineData("changed-file")]
    [InlineData("replaced-source")]
    public async Task RerunDiarizationAsync_reads_the_audio_of_the_last_identification_while_it_is_current(string scenario)
    {
        CancellationToken token = TestContext.Current.CancellationToken;
        string root = Path.Join(Path.GetTempPath(), "trackdub-tests", Guid.NewGuid().ToString("N"));
        var database = new SqliteProjectDatabase(root);
        DateTimeOffset now = DateTimeOffset.UtcNow;
        await new SqliteProjectRepository(database).InitializeAsync(new TrackdubProject(projectId, "Test Project", now, now), token);
        var speakers = new SqliteSpeakerRepository(database);
        var transcripts = new SqliteTranscriptRepository(database);
        TranscriptProjectState state = BuildRerunDiarizationState();
        ProjectArtifact normalized = Assert.Single(state.ProjectState.Artifacts);
        ProjectArtifact identified = new(
            Guid.NewGuid(), projectId, mediaAssetId, ArtifactKind.SpeechProcessedAudio, "audio/diarization.wav",
            "hash-diarization.wav", 1024L, 30.0, 16000, 1, now,
            Provenance: $"speech-processing:source={normalized.Id:D};stage=diarization");
        artifactStore.Seed(identified.RelativePath);
        await mediaAssetRepository.SaveArtifactAsync(identified, token);
        var engine = new PathDependentDiarizationEngine(diarizationEngine);
        var stageRuns = new SqliteProjectStageRunStore(database);
        SpeakerAssignmentService service = BuildSpeakerAssignmentService(speakers, stageRuns, engine, transcripts: transcripts);
        TranscriptGenerationContext context = BuildContext(enableDiarization: true) with
        {
            AudioRoutingPlan = TranscriptAudioRoutingPlan.Raw(identified, SpeechAudioSourceKind.FullMix),
        };
        context = await new SpeakerDiarizationStage(service, BuildArtifactWriter(), artifactStore, stageRuns)
            .ExecuteAsync(context, token);
        IReadOnlyList<SpeakerTurn> turns = context.DiarizationResult!.Turns;

        TranscriptRevision revision = state.CurrentTranscriptRevision!;
        TranscriptSegment[] segments = turns.Select((turn, index) => TranscriptSegment.Create(
            revision.Id, index, turn.StartSeconds, turn.EndSeconds, "Hello", turn.SpeakerId, "en",
            speakerAssignmentOrigin: SpeakerAssignmentOrigin.Automatic)).ToArray();
        await transcripts.SaveRevisionAsync(revision, segments, token);
        Guid renamed = turns[0].SpeakerId;
        await speakers.RenameSpeakerAsync(projectId, renamed, "Alice", token);

        var enhancementRun = StageRunRecord.Start(projectId, StageNames.SpeechEnhancement, now).Complete(now);
        ProjectArtifact enhanced = new(
            Guid.NewGuid(), projectId, mediaAssetId, ArtifactKind.SpeechEnhancedAudio, "audio/speech.wav",
            "hash-speech.wav", 1024L, 30.0, 16000, 1, now.AddMinutes(1), StageRunId: enhancementRun.Id);
        artifactStore.Seed(enhanced.RelativePath);
        await mediaAssetRepository.SaveArtifactAsync(enhanced, token);
        ProjectArtifact[] later = [];
        switch (scenario)
        {
            case "not-recorded":
                ProjectArtifact record = mediaAssetRepository.Artifacts.Single(a => a.Kind == ArtifactKind.DiarizationResult);
                await artifactStore.WriteJsonAsync(record.RelativePath, new { StageRunId = turns[0].StageRunId }, token);
                break;
            case "changed-file":
                fingerprintService.SetFingerprint(identified.RelativePath, new FileFingerprint("changed", 0, now));
                break;
            case "replaced-source":
                later = [normalized with { Id = Guid.NewGuid(), CreatedAtUtc = now.AddMinutes(2) }];
                break;
        }

        async Task<TranscriptProjectState> ReloadAsync()
        {
            TranscriptRevision current = (await transcripts.GetCurrentRevisionAsync(projectId, token))!;
            return state with
            {
                ProjectState = state.ProjectState with
                {
                    // "missing-file" points the recorded artifact at a path the store never received.
                    Artifacts =
                    [
                        .. mediaAssetRepository.Artifacts.Select(artifact =>
                            scenario == "missing-file" && artifact.Id == identified.Id
                                ? artifact with { RelativePath = "audio/gone.wav" }
                                : artifact),
                        .. later,
                    ],
                },
                CurrentTranscriptRevision = current,
                TranscriptSegments = await transcripts.GetSegmentsAsync(current.Id, token),
                Speakers = await speakers.ListSpeakersAsync(projectId, token),
                SpeakerTurns = await speakers.ListTurnsAsync(projectId, token),
                StageRuns = [enhancementRun],
            };
        }

        engine.Paths.Clear();
        await service.RerunDiarizationAsync(await ReloadAsync(), new RerunDiarizationRequest(), token);
        await service.RerunDiarizationAsync(await ReloadAsync(), new RerunDiarizationRequest(), token);

        string expected = scenario == "current" ? identified.RelativePath : enhanced.RelativePath;
        Assert.Equal([expected, expected], engine.Paths);
        if (scenario == "current")
        {
            Assert.Contains(await speakers.ListTurnsAsync(projectId, token), turn => turn.SpeakerId == renamed);
            Assert.Equal(2, (await speakers.ListSpeakersAsync(projectId, token)).Count);
        }
    }

    // Identification can hand a speaker ID to another voice while older segments still name it.
    [Theory]
    [InlineData(SpeakerAssignmentOrigin.Automatic, true, 12d)]
    [InlineData(SpeakerAssignmentOrigin.Automatic, false, 12d)]
    [InlineData(SpeakerAssignmentOrigin.Manual, true, 0d)]
    public async Task ExtractReferenceClipAsync_skips_automatic_segments_outside_the_speaker_turns(
        SpeakerAssignmentOrigin origin, bool hasMatchingSegment, double expectedStart)
    {
        TranscriptProjectState state = BuildRerunDiarizationState();
        Guid speakerId = Assert.Single(state.Speakers).Id;
        Guid revisionId = state.CurrentTranscriptRevision!.Id;
        List<TranscriptSegment> segments =
        [
            TranscriptSegment.Create(revisionId, 0, 0, 8, "Old voice", speakerId, "en", speakerAssignmentOrigin: origin),
        ];
        if (hasMatchingSegment)
        {
            segments.Add(TranscriptSegment.Create(revisionId, 1, 12, 14, "New voice", speakerId, "en",
                speakerAssignmentOrigin: SpeakerAssignmentOrigin.Automatic));
        }

        state = state with
        {
            TranscriptSegments = segments,
            SpeakerTurns = [SpeakerTurn.Create(projectId, speakerId, 12, 20)],
        };
        var extractor = new FakeAudioClipExtractor();
        var service = new SpeakerReferenceClipService(
            artifactStore,
            extractor,
            fingerprintService,
            mediaAssetRepository,
            voiceAssignmentRepository,
            ttsTakeRepository,
            referenceClipAnalyzer,
            referenceClipTrimmer);

        await service.ExtractReferenceClipAsync(state, new ExtractReferenceClipRequest(speakerId), TestContext.Current.CancellationToken);

        Assert.Equal(expectedStart, extractor.LastStartSeconds);
    }

    private sealed class PathDependentDiarizationEngine(ISpeakerDiarizationEngine inner) : ISpeakerDiarizationEngine
    {
        public List<string> Paths { get; } = [];

        public async Task<IReadOnlyList<DiarizedSpeakerTurn>> DiarizeAsync(
            string normalizedAudioPath,
            double durationSeconds,
            IReadOnlyList<SpeechRegion> speechRegions,
            CancellationToken cancellationToken)
        {
            Paths.Add(normalizedAudioPath);
            IReadOnlyList<DiarizedSpeakerTurn> turns =
                await inner.DiarizeAsync(normalizedAudioPath, durationSeconds, speechRegions, cancellationToken);
            return normalizedAudioPath.EndsWith("speech.wav", StringComparison.Ordinal)
                ? [.. turns.Select(turn => turn with { EndSeconds = turn.EndSeconds - 0.3, HasOverlap = true })]
                : turns;
        }
    }

    private sealed class HookedDiarizationEngine(ISpeakerDiarizationEngine inner)
        : ISpeakerDiarizationEngine, IStageRuntimeExecutionReporter
    {
        public StageRuntimeExecutionSummary? LastExecutionSummary { get; set; }

        public Func<Task>? DuringDiarization { get; set; }

        public async Task<IReadOnlyList<DiarizedSpeakerTurn>> DiarizeAsync(
            string normalizedAudioPath,
            double durationSeconds,
            IReadOnlyList<SpeechRegion> speechRegions,
            CancellationToken cancellationToken)
        {
            if (DuringDiarization is { } hook)
            {
                DuringDiarization = null;
                await hook();
            }

            return await inner.DiarizeAsync(normalizedAudioPath, durationSeconds, speechRegions, cancellationToken);
        }
    }

    private sealed class StubVisualMapRepository : IVisualMapRepository
    {
        public VisualMapRevision? Current { get; set; }

        public Exception? ReadFailure { get; set; }

        public Task<Guid?> GetCurrentIdAsync(Guid projectId, Guid assetId, CancellationToken cancellationToken) =>
            Task.FromResult(Current?.Id);

        public Task<VisualMapRevision?> ReadAsync(Guid projectId, Guid assetId, Guid? revisionId, CancellationToken cancellationToken) =>
            ReadFailure is null ? Task.FromResult(Current) : Task.FromException<VisualMapRevision?>(ReadFailure);

        public Task<VisualMapRevision> PublishAsync(VisualMap map, Guid? expectedParent, CancellationToken cancellationToken) =>
            throw new NotSupportedException();
    }

    private TtsOrchestrationService BuildTtsOrchestrationService(FakeTtsEngine ttsEngine)
    {
        var voiceCatalog = new FakeVoiceCatalog();
        var durationAnalysisService = new DurationAnalysisService();
        var startTtsStageHandler = new StartTtsStageHandler(
            ttsEngine,
            voiceCatalog,
            artifactStore,
            fingerprintService,
            mediaAssetRepository,
            ttsTakeRepository,
            stageRunStore,
            durationAnalysisService,
            commitBoundary: TestAtomicCommitBoundary.Create(null, ttsTakeRepository, artifactStore, mediaAssetRepository),
            speakerRepository: speakerRepository);
        return new TtsOrchestrationService(
            startTtsStageHandler,
            voiceAssignmentRepository,
            ttsTakeRepository,
            ttsEngine,
            voiceCatalog,
            artifactStore,
            fingerprintService,
            mediaAssetRepository,
            referenceClipTrimmer,
            durationAnalysisService,
            speakerRepository: speakerRepository);
    }

    private sealed class NonOverlappingDiarizationEngine : ISpeakerDiarizationEngine
    {
        public Task<IReadOnlyList<DiarizedSpeakerTurn>> DiarizeAsync(
            string normalizedAudioPath,
            double durationSeconds,
            IReadOnlyList<SpeechRegion> speechRegions,
            CancellationToken cancellationToken) =>
            Task.FromResult<IReadOnlyList<DiarizedSpeakerTurn>>(
            [
                new DiarizedSpeakerTurn("spk_0", 0.0, 5.8, Confidence: 0.9, HasOverlap: false),
                new DiarizedSpeakerTurn("spk_1", 6.0, 11.8, Confidence: 0.9, HasOverlap: false),
            ]);
    }

    private async Task<TranscriptProjectState> BuildAutomaticPlaceholderStateAsync(CancellationToken cancellationToken)
    {
        TranscriptProjectState state = BuildRerunDiarizationState();
        TranscriptSegment segment = Assert.Single(state.TranscriptSegments) with
        {
            SpeakerAssignmentOrigin = SpeakerAssignmentOrigin.Automatic,
        };
        state = state with { TranscriptSegments = [segment] };
        await transcriptRepository.SaveRevisionAsync(
            state.CurrentTranscriptRevision!,
            state.TranscriptSegments,
            cancellationToken);
        speakerRepository.Seed(state.Speakers, []);
        return state;
    }

    [Fact]
    public async Task RerunDiarizationAsync_does_not_reuse_placeholder_when_voice_assignment_was_saved_after_snapshot()
    {
        CancellationToken token = TestContext.Current.CancellationToken;
        TranscriptProjectState state = await BuildAutomaticPlaceholderStateAsync(token);
        ProjectSpeaker placeholder = Assert.Single(state.Speakers);
        var engine = new VoiceAssigningDiarizationEngine(voiceAssignmentRepository, projectId, placeholder.Id);

        await BuildSpeakerAssignmentService(engine: engine).RerunDiarizationAsync(state, new RerunDiarizationRequest(), token);

        Assert.DoesNotContain(speakerRepository.Turns, turn => turn.SpeakerId == placeholder.Id);
        Assert.Equal(3, speakerRepository.Speakers.Count(speaker => speaker.ProjectId == projectId));
    }

    [Fact]
    public async Task RerunDiarizationAsync_does_not_reuse_placeholder_with_voice_clone_consent()
    {
        CancellationToken token = TestContext.Current.CancellationToken;
        TranscriptProjectState state = await BuildAutomaticPlaceholderStateAsync(token);
        ProjectSpeaker placeholder = Assert.Single(state.Speakers);
        speakerConsentService.GrantConsent(projectId, placeholder.Id);

        await BuildSpeakerAssignmentService().RerunDiarizationAsync(state, new RerunDiarizationRequest(), token);

        Assert.DoesNotContain(speakerRepository.Turns, turn => turn.SpeakerId == placeholder.Id);
        Assert.Equal(3, speakerRepository.Speakers.Count(speaker => speaker.ProjectId == projectId));
    }

    [Theory]
    [InlineData(BindingStatus.Confirmed, false)]
    [InlineData(BindingStatus.Rejected, false)]
    [InlineData(BindingStatus.Stale, false)]
    [InlineData(BindingStatus.Proposed, false)]
    public async Task RerunDiarizationAsync_does_not_reuse_placeholder_that_has_a_visual_binding(
        BindingStatus status,
        bool expectedReuse)
    {
        CancellationToken token = TestContext.Current.CancellationToken;
        TranscriptProjectState state = await BuildAutomaticPlaceholderStateAsync(token);
        ProjectSpeaker placeholder = Assert.Single(state.Speakers);
        var visualMaps = new StubVisualMapRepository { Current = CreateVisualMapRevision(placeholder.Id, status) };

        await BuildSpeakerAssignmentService(visualMaps: visualMaps)
            .RerunDiarizationAsync(state, new RerunDiarizationRequest(), token);

        SpeakerTurn firstTurn = speakerRepository.Turns.MinBy(turn => turn.StartSeconds)!;
        Assert.Equal(expectedReuse, firstTurn.SpeakerId == placeholder.Id);
        Assert.Equal(expectedReuse ? 2 : 3, speakerRepository.Speakers.Count(speaker => speaker.ProjectId == projectId));
    }

    private sealed class VoiceAssigningDiarizationEngine(
        FakeVoiceAssignmentRepository voiceAssignments,
        Guid projectId,
        Guid speakerId) : ISpeakerDiarizationEngine
    {
        public async Task<IReadOnlyList<DiarizedSpeakerTurn>> DiarizeAsync(
            string normalizedAudioPath,
            double durationSeconds,
            IReadOnlyList<SpeechRegion> speechRegions,
            CancellationToken cancellationToken)
        {
            await voiceAssignments.SaveAsync(
                VoiceAssignment.Create(projectId, speakerId, "test-voice-model", "test-voice"),
                cancellationToken);
            return
            [
                new DiarizedSpeakerTurn("spk_0", 0.0, 5.8, Confidence: 0.9, HasOverlap: false),
                new DiarizedSpeakerTurn("spk_1", 6.0, 11.8, Confidence: 0.9, HasOverlap: false),
            ];
        }
    }

    private VisualMapRevision CreateVisualMapRevision(Guid speakerId, BindingStatus status)
    {
        var source = new VisualSourceKey(
            projectId,
            mediaAssetId,
            new string('a', 64),
            0,
            1,
            90000,
            0,
            900000,
            1920,
            1080,
            0,
            1,
            1,
            "test-visual-source");
        var shot = new VisualShot(Guid.NewGuid(), new VisualInterval(0, 100));
        var track = new VisualTrack(
            Guid.NewGuid(),
            shot.Id,
            "face",
            "test",
            [new VisualObservation(10, 0.5, 0.5, 0.25, 0.25, 0.99)]);
        var binding = new SpeakerVisualBinding(speakerId, track.Id, shot.Range, status);
        var map = new VisualMap(source, [shot], [track], [binding], []);
        return new VisualMapRevision(Guid.NewGuid(), null, DateTimeOffset.UtcNow, map);
    }

    [Theory]
    [InlineData(SpeakerAssignmentOrigin.Unknown, true)]
    [InlineData(SpeakerAssignmentOrigin.Manual, true)]
    [InlineData(SpeakerAssignmentOrigin.Automatic, false)]
    public async Task RerunDiarizationAsync_preserves_protected_assignments(
        SpeakerAssignmentOrigin origin,
        bool expectedPreserved)
    {
        TranscriptProjectState state = BuildRerunDiarizationState();
        TranscriptSegment segment = Assert.Single(state.TranscriptSegments) with
        {
            SpeakerAssignmentOrigin = origin,
        };
        // A speaker the user named is never recycled for another voice, so reassignment is observable by id.
        ProjectSpeaker speaker = state.Speakers.Single();
        state = state with
        {
            Speakers = [origin == SpeakerAssignmentOrigin.Automatic ? speaker.Rename("Alice") : speaker],
            TranscriptSegments = [segment],
        };
        await transcriptRepository.SaveRevisionAsync(state.CurrentTranscriptRevision!, state.TranscriptSegments, TestContext.Current.CancellationToken);
        speakerRepository.Seed(state.Speakers,
        [
            SpeakerTurn.Create(projectId, segment.SpeakerId!.Value, 0, 12)
        ]);

        state = state with { SpeakerTurns = speakerRepository.Turns.ToArray() };

        await BuildSpeakerAssignmentService().RerunDiarizationAsync(
            state, new RerunDiarizationRequest(), TestContext.Current.CancellationToken);

        TranscriptRevision revision = (await transcriptRepository.GetCurrentRevisionAsync(
            projectId, TestContext.Current.CancellationToken))!;
        TranscriptSegment revised = Assert.Single(await transcriptRepository.GetSegmentsAsync(
            revision.Id, TestContext.Current.CancellationToken));
        Assert.Equal(expectedPreserved, revised.SpeakerId == segment.SpeakerId);
        Assert.Equal(origin, revised.SpeakerAssignmentOrigin);
        Assert.Contains(speakerRepository.Speakers, speaker => speaker.Id == segment.SpeakerId);
    }

    [Fact]
    public async Task Split_and_merge_keep_manual_speaker_origin()
    {
        TranscriptProjectState state = BuildRerunDiarizationState();
        TranscriptSegment segment = Assert.Single(state.TranscriptSegments) with
        {
            SpeakerAssignmentOrigin = SpeakerAssignmentOrigin.Manual,
        };
        state = state with { TranscriptSegments = [segment] };
        await transcriptRepository.SaveRevisionAsync(state.CurrentTranscriptRevision!, state.TranscriptSegments, TestContext.Current.CancellationToken);
        var editor = new SegmentEditingService(transcriptRepository, ttsTakeRepository, BuildArtifactWriter());
        await editor.SplitSegmentAsync(state,
            new SplitTranscriptSegmentRequest(state.CurrentTranscriptRevision!.Id, segment.Id, 6),
            TestContext.Current.CancellationToken);

        TranscriptRevision splitRevision = (await transcriptRepository.GetCurrentRevisionAsync(
            projectId, TestContext.Current.CancellationToken))!;
        IReadOnlyList<TranscriptSegment> split = await transcriptRepository.GetSegmentsAsync(
            splitRevision.Id, TestContext.Current.CancellationToken);
        Assert.Equal(2, split.Count);
        Assert.All(split, item => Assert.Equal(SpeakerAssignmentOrigin.Manual, item.SpeakerAssignmentOrigin));

        state = state with { CurrentTranscriptRevision = splitRevision, TranscriptSegments = split };
        await editor.MergeSegmentRunAsync(state,
            new MergeTranscriptSegmentRunRequest(splitRevision.Id, split.Select(item => item.Id).ToArray()),
            TestContext.Current.CancellationToken);
        TranscriptRevision mergedRevision = (await transcriptRepository.GetCurrentRevisionAsync(
            projectId, TestContext.Current.CancellationToken))!;
        TranscriptSegment merged = Assert.Single(await transcriptRepository.GetSegmentsAsync(
            mergedRevision.Id, TestContext.Current.CancellationToken));
        Assert.Equal(SpeakerAssignmentOrigin.Manual, merged.SpeakerAssignmentOrigin);
        Assert.Equal(segment.SpeakerId, merged.SpeakerId);
    }

    [Fact]
    public async Task RerunDiarizationAsync_preserves_a_manual_unassignment()
    {
        TranscriptProjectState state = BuildRerunDiarizationState();
        TranscriptSegment segment = Assert.Single(state.TranscriptSegments) with
        {
            SpeakerId = null,
            SpeakerAssignmentOrigin = SpeakerAssignmentOrigin.Manual,
        };
        state = state with { TranscriptSegments = [segment] };
        await transcriptRepository.SaveRevisionAsync(state.CurrentTranscriptRevision!, state.TranscriptSegments, TestContext.Current.CancellationToken);

        await BuildSpeakerAssignmentService().RerunDiarizationAsync(
            state, new RerunDiarizationRequest(), TestContext.Current.CancellationToken);

        TranscriptRevision revision = (await transcriptRepository.GetCurrentRevisionAsync(
            projectId, TestContext.Current.CancellationToken))!;
        TranscriptSegment revised = Assert.Single(await transcriptRepository.GetSegmentsAsync(
            revision.Id, TestContext.Current.CancellationToken));
        Assert.Null(revised.SpeakerId);
        Assert.Equal(SpeakerAssignmentOrigin.Manual, revised.SpeakerAssignmentOrigin);
    }

    [Fact]
    public async Task SaveEditsAsync_records_a_manual_unassignment_for_an_already_unassigned_segment()
    {
        TranscriptProjectState state = BuildRerunDiarizationState();
        TranscriptSegment segment = Assert.Single(state.TranscriptSegments) with
        {
            SpeakerId = null,
            SpeakerAssignmentOrigin = SpeakerAssignmentOrigin.Automatic,
        };
        state = state with { TranscriptSegments = [segment] };
        await transcriptRepository.SaveRevisionAsync(state.CurrentTranscriptRevision!, state.TranscriptSegments, TestContext.Current.CancellationToken);

        var editor = new SegmentEditingService(transcriptRepository, ttsTakeRepository, BuildArtifactWriter());
        await editor.SaveEditsAsync(
            state,
            new SaveTranscriptEditsRequest(
                state.CurrentTranscriptRevision!.Id,
                [new EditedTranscriptSegment(segment.Id, segment.Text, SpeakerId: null)]),
            TestContext.Current.CancellationToken);

        TranscriptRevision revision = (await transcriptRepository.GetCurrentRevisionAsync(
            projectId, TestContext.Current.CancellationToken))!;
        TranscriptSegment revised = Assert.Single(await transcriptRepository.GetSegmentsAsync(
            revision.Id, TestContext.Current.CancellationToken));
        Assert.Null(revised.SpeakerId);
        Assert.Equal(SpeakerAssignmentOrigin.Manual, revised.SpeakerAssignmentOrigin);
    }

    [Fact]
    public async Task ExecuteAsync_WritesDiarizationArtifact_WhenDiarizationIsEnabled()
    {
        TranscriptArtifactWriter artifactWriter = BuildArtifactWriter();
        SpeakerAssignmentService speakerAssignmentService = BuildSpeakerAssignmentService();
        var stage = new SpeakerDiarizationStage(speakerAssignmentService, artifactWriter, artifactStore, stageRunStore);

        TranscriptGenerationContext context = BuildContext(enableDiarization: true);
        await stage.ExecuteAsync(context, TestContext.Current.CancellationToken);

        // Diarization writes use run-scoped paths so a partial write never overlaps a prior
        // run's stable file. Validate the relative path shape and that the file is present.
        ProjectArtifact artifact = Assert.Single(
            mediaAssetRepository.Artifacts,
            a => a.Kind == ArtifactKind.DiarizationResult);
        Assert.StartsWith("pipeline/diarization-result-", artifact.RelativePath, StringComparison.Ordinal);
        Assert.True(
            artifactStore.Blobs.ContainsKey(artifact.RelativePath),
            $"Expected blob at '{artifact.RelativePath}' but it was not written.");
        Assert.Equal(projectId, artifact.ProjectId);
        Assert.Equal(mediaAssetId, artifact.MediaAssetId);
        Assert.Equal("generated-diarization", artifact.Provenance);
    }

    [Fact]
    public async Task ExecuteAsync_DoesNotWriteDiarizationArtifact_WhenDiarizationIsDisabled()
    {
        TranscriptArtifactWriter artifactWriter = BuildArtifactWriter();
        SpeakerAssignmentService speakerAssignmentService = BuildSpeakerAssignmentService();
        var stage = new SpeakerDiarizationStage(speakerAssignmentService, artifactWriter, artifactStore, stageRunStore);

        TranscriptGenerationContext context = BuildContext(enableDiarization: false);
        await stage.ExecuteAsync(context, TestContext.Current.CancellationToken);

        // No diarization artifact should be written
        Assert.DoesNotContain(
            artifactStore.Blobs.Keys,
            key => key.Contains("diarization", StringComparison.OrdinalIgnoreCase));

        Assert.DoesNotContain(
            mediaAssetRepository.Artifacts,
            a => a.Kind == ArtifactKind.DiarizationResult);
    }

    [Fact]
    public async Task ExecuteAsync_SetsDiarizationResult_WhenDiarizationIsEnabled()
    {
        TranscriptArtifactWriter artifactWriter = BuildArtifactWriter();
        SpeakerAssignmentService speakerAssignmentService = BuildSpeakerAssignmentService();
        var stage = new SpeakerDiarizationStage(speakerAssignmentService, artifactWriter, artifactStore, stageRunStore);

        TranscriptGenerationContext context = BuildContext(enableDiarization: true);
        context = await stage.ExecuteAsync(context, TestContext.Current.CancellationToken);

        Assert.NotNull(context.DiarizationResult);
        Assert.NotEmpty(context.DiarizationResult.Speakers);
        Assert.NotEmpty(context.DiarizationResult.Turns);
    }

    [Fact]
    public async Task ExecuteAsync_LeavesDiarizationResultNull_WhenDiarizationIsDisabled()
    {
        TranscriptArtifactWriter artifactWriter = BuildArtifactWriter();
        SpeakerAssignmentService speakerAssignmentService = BuildSpeakerAssignmentService();
        var stage = new SpeakerDiarizationStage(speakerAssignmentService, artifactWriter, artifactStore, stageRunStore);

        TranscriptGenerationContext context = BuildContext(enableDiarization: false);
        context = await stage.ExecuteAsync(context, TestContext.Current.CancellationToken);

        Assert.Null(context.DiarizationResult);
    }

    [Fact]
    public async Task ExecuteAsync_WhenVadHasNoRegions_SkipsDiarizationAndBuildsAnEmptyPlan()
    {
        TranscriptArtifactWriter artifactWriter = BuildArtifactWriter();
        SpeakerAssignmentService speakerAssignmentService = BuildSpeakerAssignmentService();
        var stage = new SpeakerDiarizationStage(speakerAssignmentService, artifactWriter, artifactStore, stageRunStore);

        TranscriptGenerationContext result = await stage.ExecuteAsync(
            BuildContext(enableDiarization: true) with { SpeechRegions = [] },
            TestContext.Current.CancellationToken);

        Assert.Null(result.DiarizationResult);
        Assert.NotNull(result.RegionPlan);
        Assert.Empty(result.RegionPlan.Regions);
        StageRunRecord stageRun = Assert.Single(stageRunStore.All);
        Assert.Equal(StageNames.Diarization, stageRun.StageName);
        Assert.Equal(StageRunStatus.Skipped, stageRun.Status);
        Assert.Equal(StageSkipReasonCodes.NoSpeechRegions, stageRun.FailureReason);
        Assert.DoesNotContain(mediaAssetRepository.Artifacts, artifact => artifact.Kind == ArtifactKind.DiarizationResult);
    }

    [Fact]
    public async Task ExecuteAsync_WhenDiarizationDisabled_DoesNotCreateStageRun()
    {
        TranscriptArtifactWriter artifactWriter = BuildArtifactWriter();
        SpeakerAssignmentService speakerAssignmentService = BuildSpeakerAssignmentService();
        var stage = new SpeakerDiarizationStage(speakerAssignmentService, artifactWriter, artifactStore, stageRunStore);

        await stage.ExecuteAsync(BuildContext(enableDiarization: false), TestContext.Current.CancellationToken);

        Assert.Empty(stageRunStore.All);
    }

    [Fact]
    public async Task ExecuteAsync_WhenDiarizationEnabled_CompletesDiarizationStageRun()
    {
        TranscriptArtifactWriter artifactWriter = BuildArtifactWriter();
        SpeakerAssignmentService speakerAssignmentService = BuildSpeakerAssignmentService();
        var stage = new SpeakerDiarizationStage(speakerAssignmentService, artifactWriter, artifactStore, stageRunStore);

        await stage.ExecuteAsync(BuildContext(enableDiarization: true), TestContext.Current.CancellationToken);

        StageRunRecord stageRun = Assert.Single(stageRunStore.All);
        Assert.Equal(StageNames.Diarization, stageRun.StageName);
        Assert.Equal(StageRunStatus.Completed, stageRun.Status);
    }

    [Fact]
    public async Task ExecuteAsync_WhenDiarizationEnabled_AttachesStageRunIdToTurns()
    {
        TranscriptArtifactWriter artifactWriter = BuildArtifactWriter();
        SpeakerAssignmentService speakerAssignmentService = BuildSpeakerAssignmentService();
        var stage = new SpeakerDiarizationStage(speakerAssignmentService, artifactWriter, artifactStore, stageRunStore);

        TranscriptGenerationContext context = await stage.ExecuteAsync(
            BuildContext(enableDiarization: true),
            TestContext.Current.CancellationToken);

        StageRunRecord stageRun = Assert.Single(stageRunStore.All);
        Assert.NotNull(context.DiarizationResult);
        Assert.All(context.DiarizationResult.Turns, turn => Assert.Equal(stageRun.Id, turn.StageRunId));
    }

    [Fact]
    public async Task ExecuteAsync_WhenEngineFails_RecordsFailedDiarizationStageRun()
    {
        diarizationEngine.ThrowOnDiarize = true;
        TranscriptArtifactWriter artifactWriter = BuildArtifactWriter();
        SpeakerAssignmentService speakerAssignmentService = BuildSpeakerAssignmentService();
        var stage = new SpeakerDiarizationStage(speakerAssignmentService, artifactWriter, artifactStore, stageRunStore);

        TranscriptGenerationContext context = await stage.ExecuteAsync(
            BuildContext(enableDiarization: true),
            TestContext.Current.CancellationToken);

        Assert.Null(context.DiarizationResult);
        StageRunRecord stageRun = Assert.Single(stageRunStore.All);
        Assert.Equal(StageNames.Diarization, stageRun.StageName);
        Assert.Equal(StageRunStatus.Failed, stageRun.Status);
    }

    [Fact]
    public async Task ExecuteAsync_WhenCanceled_RecordsCanceledDiarizationStageRun()
    {
        using var cancellation = new CancellationTokenSource();
        diarizationEngine.ExceptionToThrow = new OperationCanceledException(cancellation.Token);
        TranscriptArtifactWriter artifactWriter = BuildArtifactWriter();
        SpeakerAssignmentService speakerAssignmentService = BuildSpeakerAssignmentService();
        var stage = new SpeakerDiarizationStage(speakerAssignmentService, artifactWriter, artifactStore, stageRunStore);

        await Assert.ThrowsAsync<OperationCanceledException>(() =>
            stage.ExecuteAsync(BuildContext(enableDiarization: true), cancellation.Token));

        StageRunRecord stageRun = Assert.Single(stageRunStore.All);
        Assert.Equal(StageNames.Diarization, stageRun.StageName);
        Assert.Equal(StageRunStatus.Canceled, stageRun.Status);
    }

    [Fact]
    public async Task ExecuteAsync_WhenEngineReturnsNoTurns_CompletesStageRunWithoutDiarizationArtifact()
    {
        diarizationEngine.OverrideTurns = [];
        TranscriptArtifactWriter artifactWriter = BuildArtifactWriter();
        SpeakerAssignmentService speakerAssignmentService = BuildSpeakerAssignmentService();
        var stage = new SpeakerDiarizationStage(speakerAssignmentService, artifactWriter, artifactStore, stageRunStore);

        TranscriptGenerationContext context = await stage.ExecuteAsync(
            BuildContext(enableDiarization: true),
            TestContext.Current.CancellationToken);

        Assert.Null(context.DiarizationResult);
        StageRunRecord stageRun = Assert.Single(stageRunStore.All);
        Assert.Equal(StageRunStatus.Completed, stageRun.Status);
        Assert.DoesNotContain(
            mediaAssetRepository.Artifacts,
            artifact => artifact.Kind == ArtifactKind.DiarizationResult);
    }

    private sealed class FakeAudioClipExtractor : IAudioClipExtractor
    {
        public double? LastStartSeconds { get; private set; }

        public Task<AudioClipExtractionResult> ExtractAsync(
            string sourceWavePath,
            double startSeconds,
            double endSeconds,
            string destinationPath,
            CancellationToken cancellationToken)
        {
            LastStartSeconds = startSeconds;
            return Task.FromResult(new AudioClipExtractionResult(destinationPath, 0.0, 16000, 1));
        }

        public Task<AudioClipExtractionResult> ExtractAsync(
            string sourceWavePath,
            IReadOnlyList<AudioClipRange> ranges,
            string destinationPath,
            CancellationToken cancellationToken) =>
            Task.FromResult(new AudioClipExtractionResult(destinationPath, 0.0, 16000, 1));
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
