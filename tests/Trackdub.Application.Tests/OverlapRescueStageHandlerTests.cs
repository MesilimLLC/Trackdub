using Trackdub.Application.Transcripts;
using Trackdub.Contracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Domain.Artifacts;
using Trackdub.Domain.Media;
using Trackdub.Domain.Speakers;
using Trackdub.Domain.StageRuns;
using Trackdub.TestDoubles;

namespace Trackdub.Application.Tests;

public sealed class OverlapRescueStageHandlerTests
{
    [Fact]
    public async Task HandleAsync_WithNoOverlapRegions_SkipsStageRun()
    {
        string directory = CreateTempDirectory();
        try
        {
            var artifactStore = new FakeArtifactStore(directory);
            (MediaAsset mediaAsset, ProjectArtifact sourceArtifact) = SeedSource(artifactStore, directory);
            var engine = new FakeOverlapRescueEngine();
            var handler = CreateHandler(engine, artifactStore, new FakeMediaAssetRepository(), new FakeProjectStageRunStore());

            OverlapRescueStageResult result = await handler.HandleAsync(
                new OverlapRescueStageRequest(
                    mediaAsset.ProjectId,
                    mediaAsset,
                    sourceArtifact,
                    Regions: [],
                    ExistingArtifacts: []),
                progress: null,
                TestContext.Current.CancellationToken);

            Assert.Equal(StageRunStatus.Skipped, result.StageRun.Status);
            Assert.Empty(result.Regions);
            Assert.Equal(0, engine.CallCount);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task HandleAsync_WithOverlapRegions_CommitsSourceCandidateArtifacts()
    {
        string directory = CreateTempDirectory();
        try
        {
            var artifactStore = new FakeArtifactStore(directory);
            (MediaAsset mediaAsset, ProjectArtifact sourceArtifact) = SeedSource(artifactStore, directory);
            var mediaRepository = new FakeMediaAssetRepository();
            var stageRunStore = new FakeProjectStageRunStore();
            var engine = new FakeOverlapRescueEngine();
            var handler = CreateHandler(engine, artifactStore, mediaRepository, stageRunStore);
            var regions = new List<OverlapRegion>
            {
                new(1.0d, 3.0d)
            };

            OverlapRescueStageResult result = await handler.HandleAsync(
                new OverlapRescueStageRequest(
                    mediaAsset.ProjectId,
                    mediaAsset,
                    sourceArtifact,
                    regions,
                    ExistingArtifacts: []),
                progress: null,
                TestContext.Current.CancellationToken);

            Assert.Equal(StageRunStatus.Completed, result.StageRun.Status);
            Assert.Single(result.Regions);
            Assert.Equal(1, engine.CallCount);
            Guid stageRunId = result.StageRun.Id;
            Assert.Equal(
                ProjectArtifactPaths.GetOverlapSourceCandidateRelativePath(stageRunId, 0, 0),
                result.Regions[0].SourceCandidate0.RelativePath);
            Assert.Equal(
                ProjectArtifactPaths.GetOverlapSourceCandidateRelativePath(stageRunId, 0, 1),
                result.Regions[0].SourceCandidate1.RelativePath);
            Assert.True(artifactStore.Exists(result.Regions[0].SourceCandidate0.RelativePath));
            Assert.True(artifactStore.Exists(result.Regions[0].SourceCandidate1.RelativePath));
            Assert.Contains("source_candidate=0", result.Regions[0].SourceCandidate0.Provenance, StringComparison.Ordinal);
            Assert.Contains("overlap_detection=diarization", result.Regions[0].SourceCandidate0.Provenance, StringComparison.Ordinal);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Theory]
    [InlineData(null, StageNames.OverlapRescue)]
    [InlineData("pinned/model", StageNames.OverlapRescueReview)]
    public async Task HandleAsync_RecordsExplicitReviewsApartFromTheProjectStage(string? requiredModelId, string expectedStage)
    {
        string directory = CreateTempDirectory();
        try
        {
            var artifactStore = new FakeArtifactStore(directory);
            (MediaAsset mediaAsset, ProjectArtifact sourceArtifact) = SeedSource(artifactStore, directory);
            var stageRunStore = new FakeProjectStageRunStore();
            var handler = CreateHandler(new FakeOverlapRescueEngine(), artifactStore, new FakeMediaAssetRepository(), stageRunStore);

            OverlapRescueStageResult result = await handler.HandleAsync(
                new OverlapRescueStageRequest(mediaAsset.ProjectId, mediaAsset, sourceArtifact,
                    Regions: [], ExistingArtifacts: [], RequiredModelId: requiredModelId),
                progress: null,
                TestContext.Current.CancellationToken);

            Assert.Equal(expectedStage, result.StageRun.StageName);
            Assert.Equal(expectedStage, Assert.Single(stageRunStore.All).StageName);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task HandleAsync_WhenEngineFails_MarksStageRunFailed()
    {
        string directory = CreateTempDirectory();
        try
        {
            var artifactStore = new FakeArtifactStore(directory);
            (MediaAsset mediaAsset, ProjectArtifact sourceArtifact) = SeedSource(artifactStore, directory);
            var stageRunStore = new FakeProjectStageRunStore();
            var engine = new FakeOverlapRescueEngine { ThrowOnRescue = true };
            var handler = CreateHandler(engine, artifactStore, new FakeMediaAssetRepository(), stageRunStore);

            await Assert.ThrowsAsync<InvalidOperationException>(() => handler.HandleAsync(
                new OverlapRescueStageRequest(
                    mediaAsset.ProjectId,
                    mediaAsset,
                    sourceArtifact,
                    [new OverlapRegion(0.5d, 2.0d)],
                    ExistingArtifacts: []),
                progress: null,
                TestContext.Current.CancellationToken));

            StageRunRecord? failedRun = stageRunStore.All
                .SingleOrDefault(run => run.StageName == StageNames.OverlapRescue);
            Assert.NotNull(failedRun);
            Assert.Equal(StageRunStatus.Failed, failedRun.Status);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task HandleAsync_WithPermutationWarning_MarksStagePartiallyComplete()
    {
        string directory = CreateTempDirectory();
        try
        {
            var artifactStore = new FakeArtifactStore(directory);
            (MediaAsset mediaAsset, ProjectArtifact sourceArtifact) = SeedSource(artifactStore, directory);
            var engine = new FakeOverlapRescueEngine { PermutationWarning = true };
            var handler = CreateHandler(
                engine,
                artifactStore,
                new FakeMediaAssetRepository(),
                new FakeProjectStageRunStore());

            OverlapRescueStageResult result = await handler.HandleAsync(
                new OverlapRescueStageRequest(
                    mediaAsset.ProjectId,
                    mediaAsset,
                    sourceArtifact,
                    [new OverlapRegion(4.0d, 8.0d)],
                    ExistingArtifacts: []),
                progress: null,
                TestContext.Current.CancellationToken);

            Assert.Equal(StageRunStatus.PartiallyCompleted, result.StageRun.Status);
            Assert.True(result.Regions[0].PermutationWarning);
            Assert.Contains("permutation_warning=true", result.Regions[0].SourceCandidate0.Provenance, StringComparison.Ordinal);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public void OverlapRegionDetector_MergesAdjacentOverlapTurns()
    {
        var detector = new OverlapRegionDetector();
        SpeakerTurn[] turns =
        [
            SpeakerTurn.Create(Guid.NewGuid(), Guid.NewGuid(), 1.0d, 2.0d, hasOverlap: true),
            SpeakerTurn.Create(Guid.NewGuid(), Guid.NewGuid(), 2.2d, 3.0d, hasOverlap: true)
        ];

        IReadOnlyList<OverlapRegion> regions = detector.DetectFromSpeakerTurns(turns, mediaDurationSeconds: 10d);

        Assert.Single(regions);
        Assert.True(regions[0].StartSeconds < 1.0d);
        Assert.True(regions[0].EndSeconds > 3.0d);
    }

    [Fact]
    public async Task HandleAsync_WithThreeBlindCandidates_PublishesAllThree()
    {
        string directory = CreateTempDirectory();
        try
        {
            var artifactStore = new FakeArtifactStore(directory);
            (MediaAsset mediaAsset, ProjectArtifact sourceArtifact) = SeedSource(artifactStore, directory);
            var engine = new FakeOverlapRescueEngine
            {
                CandidateOutcomes =
                [
                    new(0, OverlapRescueCandidateStatus.Completed),
                    new(1, OverlapRescueCandidateStatus.Completed),
                    new(2, OverlapRescueCandidateStatus.Completed)
                ]
            };
            var handler = CreateHandler(engine, artifactStore, new FakeMediaAssetRepository(), new FakeProjectStageRunStore());
            OverlapRescueStageResult result = await handler.HandleAsync(
                new OverlapRescueStageRequest(mediaAsset.ProjectId, mediaAsset, sourceArtifact,
                    [new OverlapRegion(1d, 3d) { RequestedSourceCount = 3 }], []),
                progress: null, TestContext.Current.CancellationToken);

            Assert.Equal(StageRunStatus.Completed, result.StageRun.Status);
            Assert.Equal(3, Assert.Single(result.Regions).Candidates.Count);
            Assert.Equal(4, result.Artifacts.Count);
            Assert.All(result.Regions[0].Candidates, candidate => Assert.NotNull(candidate.Artifact));
            Assert.Null(result.Regions[0].Candidates[2].TargetSpeakerId);
            Assert.Equal(3, engine.LastRequest!.GetSources().Count);
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task HandleAsync_WithMissingVisualTrack_PreservesTargetIdentityAndPartialCoverage()
    {
        string directory = CreateTempDirectory();
        try
        {
            var artifactStore = new FakeArtifactStore(directory);
            (MediaAsset mediaAsset, ProjectArtifact sourceArtifact) = SeedSource(artifactStore, directory);
            Guid[] speakerIds = [Guid.NewGuid(), Guid.NewGuid(), Guid.NewGuid(), Guid.NewGuid()];
            Guid[] visualIds = [Guid.NewGuid(), Guid.NewGuid(), Guid.NewGuid(), Guid.NewGuid()];
            var engine = new FakeOverlapRescueEngine
            {
                CandidateOutcomes =
                [
                    new(0, OverlapRescueCandidateStatus.Skipped, "Offscreen"),
                    new(1, OverlapRescueCandidateStatus.Completed),
                    new(2, OverlapRescueCandidateStatus.Skipped, "Ambiguous mouth track"),
                    new(3, OverlapRescueCandidateStatus.Completed)
                ]
            };
            var handler = CreateHandler(engine, artifactStore, new FakeMediaAssetRepository(), new FakeProjectStageRunStore());
            OverlapRegion region = new(1d, 3d)
            {
                RequestedSourceCount = 4,
                Targets = speakerIds.Select((id, index) => new OverlapRescueTarget(id, VisualTrackId: visualIds[index])
                {
                    EnrollmentAudioSha256 = new string((char)('a' + index), 64)
                }).ToArray()
            };
            OverlapRescueStageResult result = await handler.HandleAsync(
                new OverlapRescueStageRequest(mediaAsset.ProjectId, mediaAsset, sourceArtifact, [region], []),
                progress: null, TestContext.Current.CancellationToken);

            Assert.Equal(StageRunStatus.PartiallyCompleted, result.StageRun.Status);
            OverlapRescueRegionResult resolved = Assert.Single(result.Regions);
            Assert.Equal(4, resolved.Candidates.Count);
            Assert.Equal(3, result.Artifacts.Count);
            Assert.Null(resolved.Candidates[0].Artifact);
            Assert.Equal("Offscreen", resolved.Candidates[0].SkipReason);
            Assert.Equal(speakerIds[3], resolved.Candidates[3].TargetSpeakerId);
            Assert.Equal(visualIds[3], resolved.Candidates[3].TargetVisualTrackId);
            Assert.Equal(new string('d', 64), resolved.Candidates[3].EnrollmentAudioSha256);
            Assert.Contains($"target_speaker_id={speakerIds[3]:D}", resolved.Candidates[3].Artifact!.Provenance, StringComparison.Ordinal);
            Assert.False(artifactStore.Exists(ProjectArtifactPaths.GetOverlapSourceCandidateRelativePath(result.StageRun.Id, 0, 0)));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public async Task HandleAsync_WhenMultiSourceAdapterOmitsOutcomes_FailsWithoutPublishingCandidates()
    {
        string directory = CreateTempDirectory();
        try
        {
            var artifactStore = new FakeArtifactStore(directory);
            (MediaAsset mediaAsset, ProjectArtifact sourceArtifact) = SeedSource(artifactStore, directory);
            var runs = new FakeProjectStageRunStore();
            var handler = CreateHandler(new FakeOverlapRescueEngine(), artifactStore, new FakeMediaAssetRepository(), runs);
            await Assert.ThrowsAsync<InvalidOperationException>(() => handler.HandleAsync(
                new OverlapRescueStageRequest(mediaAsset.ProjectId, mediaAsset, sourceArtifact,
                    [new OverlapRegion(1d, 3d) { RequestedSourceCount = 3 }], []),
                progress: null, TestContext.Current.CancellationToken));
            StageRunRecord run = Assert.Single(runs.All);
            Assert.Equal(StageRunStatus.Failed, run.Status);
            Assert.False(artifactStore.Exists(ProjectArtifactPaths.GetOverlapSourceCandidateRelativePath(run.Id, 0, 0)));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    [Fact]
    public void SingleCandidateRequiresExplicitTargetAndNoSecondOutput()
    {
        var target = new OverlapRescueTarget(Guid.NewGuid());
        var request = new OverlapRescueRequest("input.wav", "a.wav", string.Empty, 0, 4)
        {
            Sources = [new(0, "a.wav", target)]
        };
        Assert.Equal(target, Assert.Single(request.GetSources()).Target);
        Assert.Throws<ArgumentException>(() => (request with { Sources = [new(0, "a.wav")] }).GetSources());
        Assert.Throws<ArgumentException>(() => (request with { SourceCandidate1OutputPath = "dummy.wav" }).GetSources());
        ArgumentException error = Assert.Throws<ArgumentException>(() => (request with { Sources = null }).GetSources());
        Assert.Contains("explicit Sources list", error.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task SingleTargetStageHasOneOutcomeAndNoDummyArtifact(bool completed)
    {
        string directory = CreateTempDirectory();
        try
        {
            var artifactStore = new FakeArtifactStore(directory);
            (MediaAsset mediaAsset, ProjectArtifact sourceArtifact) = SeedSource(artifactStore, directory);
            var target = new OverlapRescueTarget(Guid.NewGuid());
            var engine = new FakeOverlapRescueEngine
            {
                CandidateOutcomes = [completed ? new(0, OverlapRescueCandidateStatus.Completed) : new(0, OverlapRescueCandidateStatus.Skipped, "Offscreen")]
            };
            var handler = CreateHandler(engine, artifactStore, new FakeMediaAssetRepository(), new FakeProjectStageRunStore());
            var region = new OverlapRegion(1d, 3d) { RequestedSourceCount = 1, Targets = [target] };
            OverlapRescueStageResult result = await handler.HandleAsync(
                new OverlapRescueStageRequest(mediaAsset.ProjectId, mediaAsset, sourceArtifact, [region], []),
                progress: null, TestContext.Current.CancellationToken);
            var candidate = Assert.Single(Assert.Single(result.Regions).Candidates);
            Assert.Equal(target.SpeakerId, candidate.TargetSpeakerId);
            Assert.Equal(completed, candidate.Artifact is not null);
            Assert.Equal(completed ? StageRunStatus.Completed : StageRunStatus.Skipped, result.StageRun.Status);
            Assert.Equal(completed ? 2 : 1, result.Artifacts.Count);
            Assert.Empty(engine.LastRequest!.SourceCandidate1OutputPath);
            Assert.Single(engine.LastRequest.GetSources());
            Assert.False(artifactStore.Exists(ProjectArtifactPaths.GetOverlapSourceCandidateRelativePath(result.StageRun.Id, 0, 1)));
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }
    [Fact]
    public void ContractRejectsDuplicateOutputPathsAndTargetIdentity()
    {
        var request = new OverlapRescueRequest("input.wav", "a.wav", "b.wav", 0, 4)
        {
            Sources = [new(0, "a.wav"), new(1, "b.wav"), new(2, "a.wav")]
        };
        Assert.Throws<ArgumentException>(() => request.GetSources());
        var identity = new OverlapRescueTarget(Guid.NewGuid());
        request = request with { Sources = [new(0, "a.wav", identity), new(1, "b.wav", identity)] };
        Assert.Throws<ArgumentException>(() => request.GetSources());
    }

    [Fact]
    public async Task HandleAsync_WhenAllTargetsSkipped_RecordsReasonsAndSkipsStage()
    {
        string directory = CreateTempDirectory();
        try
        {
            var artifactStore = new FakeArtifactStore(directory);
            (MediaAsset mediaAsset, ProjectArtifact sourceArtifact) = SeedSource(artifactStore, directory);
            var engine = new FakeOverlapRescueEngine
            {
                CandidateOutcomes =
                [
                    new(0, OverlapRescueCandidateStatus.Skipped, "Offscreen"),
                    new(1, OverlapRescueCandidateStatus.Skipped, "Ambiguous")
                ]
            };
            var handler = CreateHandler(engine, artifactStore, new FakeMediaAssetRepository(), new FakeProjectStageRunStore());
            OverlapRescueStageResult result = await handler.HandleAsync(
                new OverlapRescueStageRequest(mediaAsset.ProjectId, mediaAsset, sourceArtifact,
                    [new OverlapRegion(1d, 3d)
                    {
                        Targets = [new(Guid.NewGuid()), new(Guid.NewGuid())]
                    }], []),
                progress: null, TestContext.Current.CancellationToken);

            Assert.Equal(StageRunStatus.Skipped, result.StageRun.Status);
            Assert.Equal(ArtifactKind.OverlapRescueMetadata, Assert.Single(result.Artifacts).Kind);
            Assert.All(Assert.Single(result.Regions).Candidates, candidate =>
            {
                Assert.Null(candidate.Artifact);
                Assert.NotNull(candidate.SkipReason);
            });
        }
        finally
        {
            Directory.Delete(directory, recursive: true);
        }
    }

    private static OverlapRescueStageHandler CreateHandler(
        IOverlapRescueEngine engine,
        FakeArtifactStore artifactStore,
        FakeMediaAssetRepository mediaRepository,
        FakeProjectStageRunStore stageRunStore) =>
        new(
            engine,
            new RecordingAudioClipExtractor(),
            artifactStore,
            new FakeFileFingerprintService(),
            mediaRepository,
            stageRunStore);

    private static (MediaAsset MediaAsset, ProjectArtifact SourceArtifact) SeedSource(
        FakeArtifactStore artifactStore,
        string directory)
    {
        Guid projectId = Guid.NewGuid();
        Guid mediaAssetId = Guid.NewGuid();
        string sourceRelativePath = ProjectArtifactPaths.NormalizedAudioRelativePath;
        string sourcePath = Path.Join(directory, "source.wav");
        File.WriteAllBytes(sourcePath, FakeWavHelper.MinimalPcm16(durationSeconds: 1d, sampleRate: 16000, channelCount: 1));
        artifactStore.SeedPath(sourceRelativePath, sourcePath, File.ReadAllBytes(sourcePath));

        var mediaAsset = new MediaAsset(
            mediaAssetId,
            projectId,
            sourcePath,
            "source.wav",
            "source-hash",
            new FileInfo(sourcePath).Length,
            DateTimeOffset.UtcNow,
            "wav",
            10d,
            HasAudio: true,
            HasVideo: false,
            DateTimeOffset.UtcNow);
        var artifact = new ProjectArtifact(
            Guid.NewGuid(),
            projectId,
            mediaAssetId,
            ArtifactKind.NormalizedAudio,
            sourceRelativePath,
            "source-hash",
            new FileInfo(sourcePath).Length,
            10d,
            16000,
            1,
            DateTimeOffset.UtcNow);
        return (mediaAsset, artifact);
    }

    private static string CreateTempDirectory()
    {
        string path = Path.Join(Path.GetTempPath(), $"overlap-rescue-tests-{Guid.NewGuid():N}");
        Directory.CreateDirectory(path);
        return path;
    }

    private sealed class RecordingAudioClipExtractor : IAudioClipExtractor
    {
        public Task<AudioClipExtractionResult> ExtractAsync(
            string sourceWavePath,
            double startSeconds,
            double endSeconds,
            string destinationPath,
            CancellationToken cancellationToken)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(destinationPath)!);
            if (File.Exists(sourceWavePath))
            {
                File.Copy(sourceWavePath, destinationPath, overwrite: true);
            }
            else
            {
                File.WriteAllBytes(destinationPath, FakeWavHelper.MinimalPcm16());
            }

            return Task.FromResult(new AudioClipExtractionResult(
                destinationPath,
                Math.Max(0d, endSeconds - startSeconds),
                16000,
                1));
        }

        public Task<AudioClipExtractionResult> ExtractAsync(
            string sourceWavePath,
            IReadOnlyList<AudioClipRange> ranges,
            string destinationPath,
            CancellationToken cancellationToken) =>
            throw new NotSupportedException();
    }
}
