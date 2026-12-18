using Trackdub.Application.Transcripts;
using Trackdub.Contracts;
using Trackdub.Contracts.Transcripts;
using Trackdub.Domain;
using Trackdub.Domain.Transcript;
using Trackdub.TestDoubles;

namespace Trackdub.Application.Tests;

public sealed class CorrectionDatasetExportServiceTests
{
    private sealed class Fixture
    {
        public required Guid ProjectId { get; init; }
        public required FakeTranscriptRepository Transcripts { get; init; }
        public required FakeSegmentReviewRepository Reviews { get; init; }
        public required FakeProjectStageRunStore StageRuns { get; init; }
        public required FakeDatasetExportGate Gate { get; init; }
        public required SegmentReviewRecord Review { get; init; }
    }

    private static async Task<Fixture> SeedAsync()
    {
        var transcripts = new FakeTranscriptRepository();
        var reviews = new FakeSegmentReviewRepository();
        var stageRuns = new FakeProjectStageRunStore();
        var gate = new FakeDatasetExportGate();

        Guid projectId = Guid.NewGuid();
        DateTimeOffset now = DateTimeOffset.UtcNow;
        StageRunRecord stageRun = StageRunRecord.Start(projectId, "asr", now)
            .WithRuntimeInfo("auto", "cpu", modelId: "model-x", benchmarkEvidenceId: "bench-1")
            .Complete(now.AddSeconds(1));
        await stageRuns.CreateAsync(stageRun, TestContext.Current.CancellationToken);

        var revision = TranscriptRevision.Create(projectId, stageRun.Id, revisionNumber: 1, now.AddSeconds(2));
        var segment = TranscriptSegment.Create(revision.Id, 0, 0.0, 1.5, "Hello", detectedLanguage: "en");
        transcripts.Seed(revision, [segment]);

        var review = SegmentReviewRecord.Create(
            projectId,
            revision.Id,
            segment.Id,
            SegmentReviewDecision.Edited,
            originalText: "Hello",
            editedText: "Hello world",
            speakerId: null,
            stageRunId: stageRun.Id);
        await reviews.UpsertAsync(review, TestContext.Current.CancellationToken);

        return new Fixture
        {
            ProjectId = projectId,
            Transcripts = transcripts,
            Reviews = reviews,
            StageRuns = stageRuns,
            Gate = gate,
            Review = review
        };
    }

    [Fact]
    public async Task BuildCorrectionPairsAsync_joins_machine_output_and_provenance()
    {
        Fixture fixture = await SeedAsync();
        var service = new CorrectionDatasetExportService(fixture.Reviews, fixture.Transcripts, fixture.StageRuns, fixture.Gate);

        IReadOnlyList<CorrectionPair> pairs = await service.BuildCorrectionPairsAsync(fixture.ProjectId, TestContext.Current.CancellationToken);

        CorrectionPair pair = Assert.Single(pairs);
        Assert.Equal(fixture.ProjectId, pair.ProjectId);
        Assert.Equal(fixture.Review.SourceRevisionId, pair.SourceRevisionId);
        Assert.Equal(fixture.Review.SegmentId, pair.SegmentId);
        Assert.Equal("Hello", pair.MachineOutput);
        Assert.Equal("Hello world", pair.HumanEdit);
        Assert.Equal(SegmentReviewDecision.Edited, pair.Decision);
        Assert.Equal("model-x", pair.ModelId);
        Assert.Equal("cpu", pair.SelectedProvider);
        Assert.Equal("bench-1", pair.BenchmarkEvidenceId);
    }

    [Fact]
    public async Task ExportAsync_blocked_when_gate_blocks()
    {
        Fixture fixture = await SeedAsync();
        fixture.Gate.Allow = false;
        fixture.Gate.BlockReason = "Consent required.";
        var service = new CorrectionDatasetExportService(fixture.Reviews, fixture.Transcripts, fixture.StageRuns, fixture.Gate);
        string outputPath = Path.Join(Path.GetTempPath(), $"corrections-{Guid.NewGuid():N}.jsonl");

        InvalidOperationException error = await Assert.ThrowsAsync<InvalidOperationException>(() =>
            service.ExportAsync(fixture.ProjectId, outputPath, ["machine_output", "human_edit"], TestContext.Current.CancellationToken));

        Assert.Contains("Consent required.", error.Message);
        Assert.False(File.Exists(outputPath));
        Assert.Equal(fixture.ProjectId, fixture.Gate.LastContext?.ProjectId);
        Assert.Equal(1, fixture.Gate.LastContext?.RecordCount);
    }

    [Fact]
    public async Task ExportAsync_blocked_when_gate_is_null()
    {
        Fixture fixture = await SeedAsync();
        var service = new CorrectionDatasetExportService(fixture.Reviews, fixture.Transcripts, fixture.StageRuns);
        string outputPath = Path.Join(Path.GetTempPath(), $"corrections-{Guid.NewGuid():N}.jsonl");

        InvalidOperationException error = await Assert.ThrowsAsync<InvalidOperationException>(() =>
            service.ExportAsync(fixture.ProjectId, outputPath, [], TestContext.Current.CancellationToken));

        Assert.Contains("No dataset export policy is configured.", error.Message);
        Assert.False(File.Exists(outputPath));
    }

    [Fact]
    public async Task ExportAsync_writes_jsonl_when_allowed()
    {
        Fixture fixture = await SeedAsync();
        var service = new CorrectionDatasetExportService(fixture.Reviews, fixture.Transcripts, fixture.StageRuns, fixture.Gate);
        string outputPath = Path.Join(Path.GetTempPath(), $"corrections-{Guid.NewGuid():N}.jsonl");

        try
        {
            DatasetExportResult result = await service.ExportAsync(
                fixture.ProjectId, outputPath, ["machine_output", "human_edit", "model_id"], TestContext.Current.CancellationToken);

            Assert.Equal(outputPath, result.OutputPath);
            Assert.Equal(1, result.RecordCount);
            string[] lines = await File.ReadAllLinesAsync(outputPath, TestContext.Current.CancellationToken);
            string line = Assert.Single(lines);
            Assert.Contains("Hello", line);
            Assert.Contains("Hello world", line);
            Assert.Contains("model-x", line);
            Assert.Contains("bench-1", line);
        }
        finally
        {
            if (File.Exists(outputPath))
            {
                File.Delete(outputPath);
            }
        }
    }
}
