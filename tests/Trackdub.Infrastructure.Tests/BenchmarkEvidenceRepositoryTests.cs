using Trackdub.Contracts.Benchmarking;
using Trackdub.Contracts.Persistence;
using Trackdub.Domain;
using Trackdub.Domain.Projects;
using Trackdub.Infrastructure.Logging;
using Trackdub.Infrastructure.Persistence.Repositories;
using Trackdub.Infrastructure.Persistence.Sqlite;

namespace Trackdub.Infrastructure.Tests;

public sealed class BenchmarkEvidenceRepositoryTests
{
    [Fact]
    public async Task Controlled_report_round_trips_without_private_path_and_is_not_pruned()
    {
        string root = NewRoot();
        try
        {
            var repository = new BenchmarkEvidenceRepository(new SqliteUserBenchmarkDatabase(root));
            Guid benchmarkId = Guid.NewGuid();
            await repository.SaveAsync(new BenchmarkEvidenceReport
            {
                RunId = benchmarkId,
                Kind = BenchmarkEvidenceKind.Benchmark,
                Scenario = "asr",
                RunMode = "fresh-process",
                Status = BenchmarkEvidenceStatus.Completed,
                CompletedAtUtc = DateTimeOffset.UtcNow.AddDays(-100),
                FixtureSha256 = new string('a', 64),
                RequestedModel = "onnx-community/whisper-tiny",
                Reason = @"Read D:\private\source.wav",
                TimingsMilliseconds = new Dictionary<string, double?> { ["stage"] = 42.5 }
            });
            await repository.SaveAsync(Observation(Guid.NewGuid(), DateTimeOffset.UtcNow));

            BenchmarkEvidenceReport loaded = Assert.IsType<BenchmarkEvidenceReport>(
                await repository.GetAsync(benchmarkId));
            Assert.Equal(42.5, loaded.TimingsMilliseconds["stage"]);
            Assert.Equal("onnx-community/whisper-tiny", loaded.RequestedModel);
            Assert.DoesNotContain(@"D:\private", loaded.Reason);
            Assert.Single(await repository.ListRecentAsync(BenchmarkEvidenceKind.Benchmark, 10));
        }
        finally { Directory.Delete(root, recursive: true); }
    }

    [Fact]
    public async Task Old_observations_are_pruned_but_explicit_reports_remain()
    {
        string root = NewRoot();
        try
        {
            var repository = new BenchmarkEvidenceRepository(new SqliteUserBenchmarkDatabase(root));
            Guid oldId = Guid.NewGuid();
            await repository.SaveAsync(Observation(oldId, DateTimeOffset.UtcNow.AddDays(-91)));
            await repository.SaveAsync(Observation(Guid.NewGuid(), DateTimeOffset.UtcNow));
            Assert.Null(await repository.GetAsync(oldId));
            Assert.Single(await repository.ListRecentAsync(BenchmarkEvidenceKind.Observation, 10));
        }
        finally { Directory.Delete(root, recursive: true); }
    }

    [Fact]
    public async Task Terminal_stage_write_survives_evidence_failure()
    {
        string root = NewRoot();
        try
        {
            var database = new SqliteProjectDatabase(Path.Join(root, "project.trackdub"));
            var projectStore = new SqliteProjectRepository(database);
            DateTimeOffset now = DateTimeOffset.UtcNow;
            var project = new TrackdubProject(Guid.NewGuid(), "Evidence failure", now, now);
            await projectStore.InitializeAsync(project, TestContext.Current.CancellationToken);
            var store = new ObservedProjectStageRunStore(
                new SqliteProjectStageRunStore(database), new ThrowingEvidenceRepository(), new DebugApplicationLogger());
            StageRunRecord started = StageRunRecord.Start(project.Id, "asr", now);
            await store.CreateAsync(started, TestContext.Current.CancellationToken);
            await store.UpdateAsync(started.Complete(DateTimeOffset.UtcNow), TestContext.Current.CancellationToken);
            StageRunRecord saved = Assert.Single(await store.ListByProjectAsync(project.Id, TestContext.Current.CancellationToken));
            Assert.Equal(StageRunStatus.Completed, saved.Status);
        }
        finally { Directory.Delete(root, recursive: true); }
    }

    [Fact]
    public async Task Terminal_stage_creates_local_observation_with_measured_duration()
    {
        string root = NewRoot();
        try
        {
            var database = new SqliteProjectDatabase(Path.Join(root, "project.trackdub"));
            var projectStore = new SqliteProjectRepository(database);
            DateTimeOffset now = DateTimeOffset.UtcNow;
            var project = new TrackdubProject(Guid.NewGuid(), "Observation", now, now);
            await projectStore.InitializeAsync(project, TestContext.Current.CancellationToken);
            var evidence = new BenchmarkEvidenceRepository(new SqliteUserBenchmarkDatabase(Path.Join(root, "user")));
            var store = new ObservedProjectStageRunStore(
                new SqliteProjectStageRunStore(database), evidence, new DebugApplicationLogger());
            StageRunRecord started = StageRunRecord.Start(project.Id, "tts", now);
            await store.CreateAsync(started, TestContext.Current.CancellationToken);
            await store.UpdateAsync(started.Complete(DateTimeOffset.UtcNow).WithRuntimeInfo("auto", "cpu", "kokoro"),
                TestContext.Current.CancellationToken);

            BenchmarkEvidenceReport report = Assert.IsType<BenchmarkEvidenceReport>(await evidence.GetAsync(started.Id));
            Assert.Equal(BenchmarkEvidenceKind.Observation, report.Kind);
            Assert.Equal("cpu", report.ActualProvider);
            Assert.True(report.TimingsMilliseconds["stage"] >= 0);
            Assert.Equal(BenchmarkEvidenceStatus.Completed, Assert.Single(report.Stages).Status);
        }
        finally { Directory.Delete(root, recursive: true); }
    }

    [Fact]
    public async Task Schema_v1_report_reads_from_disk_and_saves_back()
    {
        string root = NewRoot();
        try
        {
            var repository = new BenchmarkEvidenceRepository(new SqliteUserBenchmarkDatabase(root));
            var runId = Guid.Parse("3f1c9b2e-7a4d-4c6f-9b0e-2d5a8c1f4e70");
            string reportsDirectory = Path.Join(Path.GetFullPath(root), "benchmark-reports");
            Directory.CreateDirectory(reportsDirectory);
            string fixture = Path.Join(AppContext.BaseDirectory, "Fixtures", "benchmark-evidence-schema-v1.json");
            File.Copy(fixture, Path.Join(reportsDirectory, $"{runId:N}.json"), overwrite: true);

            // Legacy measurements remain available through both the original map and typed fields.
            BenchmarkEvidenceReport loaded = Assert.IsType<BenchmarkEvidenceReport>(
                await repository.GetAsync(runId));
            Assert.Equal(1, loaded.SchemaVersion);
            Assert.Equal(167772160L, loaded.ProcessMemory!.PeakWorkingSetBytes);
            Assert.Equal(44040192L, loaded.ProcessMemory.ManagedAllocatedBytes);
            Assert.Equal(10485760L, loaded.LegacyMemoryBytes!["stage:Asr:allocatedBytes"]);
            Assert.Equal(3L, Assert.Single(loaded.StageGarbageCollection).Gen0Collections);
            Assert.Equal(240.5, loaded.TimingsMilliseconds["pipeline"]);
            Assert.Equal("Asr", Assert.Single(loaded.Stages).Name);

            // Saving a v1 report preserves its version and every legacy measurement.
            await repository.SaveAsync(loaded);
            BenchmarkEvidenceReport reloaded = Assert.IsType<BenchmarkEvidenceReport>(
                await repository.GetAsync(runId));
            Assert.Equal(1, reloaded.SchemaVersion);
            Assert.Equal(loaded.ProcessMemory, reloaded.ProcessMemory);
            Assert.Equal(loaded.LegacyMemoryBytes!.OrderBy(x => x.Key), reloaded.LegacyMemoryBytes!.OrderBy(x => x.Key));
            Assert.Equal(240.5, reloaded.TimingsMilliseconds["pipeline"]);

            // Versions outside the supported set are still refused.
            await Assert.ThrowsAsync<ArgumentException>(() => repository.SaveAsync(loaded with { SchemaVersion = 4 }));
        }
        finally { Directory.Delete(root, recursive: true); }
    }

    [Fact]
    public async Task Schema_v3_report_with_quality_round_trips()
    {
        string root = NewRoot();
        try
        {
            var repository = new BenchmarkEvidenceRepository(new SqliteUserBenchmarkDatabase(root));
            var runId = Guid.NewGuid();
            var report = new BenchmarkEvidenceReport
            {
                RunId = runId,
                Kind = BenchmarkEvidenceKind.Benchmark,
                Scenario = "quality-eval",
                RunMode = "controlled",
                Status = BenchmarkEvidenceStatus.Completed,
                CompletedAtUtc = DateTimeOffset.UtcNow,
                SchemaVersion = 3,
                FixtureSha256 = new string('a', 64),
                Quality = new BenchmarkQualityEvidence
                {
                    EvalSetId = "en-es-v1",
                    EvalSetSha256 = new string('b', 64),
                    WordErrorRate = 0.05d,
                    CharacterErrorRate = 0.08d,
                    ChrF = 0.92d,
                    Fixtures =
                    [
                        new BenchmarkQualityFixtureResult
                        {
                            FixtureId = "clip-1",
                            FixtureSha256 = new string('c', 64),
                            WordErrorRate = 0.05d,
                            ChrF = 0.92d
                        }
                    ]
                }
            };

            await repository.SaveAsync(report);
            BenchmarkEvidenceReport loaded = Assert.IsType<BenchmarkEvidenceReport>(await repository.GetAsync(runId));

            Assert.Equal(3, loaded.SchemaVersion);
            Assert.NotNull(loaded.Quality);
            BenchmarkQualityEvidence quality = loaded.Quality!;
            Assert.Equal("en-es-v1", quality.EvalSetId);
            Assert.Equal(0.05d, quality.WordErrorRate);
            Assert.Equal(0.08d, quality.CharacterErrorRate);
            Assert.Equal(0.92d, quality.ChrF);
            BenchmarkQualityFixtureResult fixture = Assert.Single(quality.Fixtures);
            Assert.Equal("clip-1", fixture.FixtureId);
            Assert.Equal(0.05d, fixture.WordErrorRate);
            Assert.Equal(0.92d, fixture.ChrF);
        }
        finally { Directory.Delete(root, recursive: true); }
    }

    [Fact]
    public async Task Sanitize_scrubs_quality_strings_before_persisting()
    {
        string root = NewRoot();
        try
        {
            var repository = new BenchmarkEvidenceRepository(new SqliteUserBenchmarkDatabase(root));
            var runId = Guid.NewGuid();
            var report = new BenchmarkEvidenceReport
            {
                RunId = runId,
                Kind = BenchmarkEvidenceKind.Benchmark,
                Scenario = "quality-eval",
                RunMode = "controlled",
                Status = BenchmarkEvidenceStatus.Completed,
                CompletedAtUtc = DateTimeOffset.UtcNow,
                SchemaVersion = 3,
                FixtureSha256 = new string('a', 64),
                Quality = new BenchmarkQualityEvidence
                {
                    EvalSetId = @"C:\Users\Alice Smith\My Documents\evals\en-es-v1",
                    EvalSetSha256 = new string('b', 64),
                    Fixtures =
                    [
                        new BenchmarkQualityFixtureResult
                        {
                            FixtureId = @"D:\Alice Smith\My Documents\evals\clip-1.mp4",
                            FixtureSha256 = new string('c', 64)
                        }
                    ]
                }
            };

            await repository.SaveAsync(report);

            string jsonPath = Path.Join(Path.GetFullPath(root), "benchmark-reports", $"{runId:N}.json");
            string json = await File.ReadAllTextAsync(jsonPath);
            Assert.DoesNotContain("Alice Smith", json);
            Assert.DoesNotContain("My Documents", json);
            Assert.DoesNotContain("clip-1.mp4", json);
            Assert.Contains("[path]", json);

            BenchmarkEvidenceReport? sanitized = await repository.GetAsync(runId);
            Assert.NotNull(sanitized?.Quality);
            Assert.Equal("[path]", sanitized.Quality!.EvalSetId);
            Assert.Equal(new string('b', 64), sanitized.Quality.EvalSetSha256);
            BenchmarkQualityFixtureResult fixture = Assert.Single(sanitized.Quality.Fixtures);
            Assert.Equal("[path]", fixture.FixtureId);
            Assert.Equal(new string('c', 64), fixture.FixtureSha256);
        }
        finally { Directory.Delete(root, recursive: true); }
    }

    [Fact]
    public async Task Schema_v3_fixture_reads_and_saves_back_with_quality_intact()
    {
        string root = NewRoot();
        try
        {
            var repository = new BenchmarkEvidenceRepository(new SqliteUserBenchmarkDatabase(root));
            var runId = Guid.Parse("7a2c9b2e-7a4d-4c6f-9b0e-2d5a8c1f4e71");
            string reportsDirectory = Path.Join(Path.GetFullPath(root), "benchmark-reports");
            Directory.CreateDirectory(reportsDirectory);
            string fixture = Path.Join(AppContext.BaseDirectory, "Fixtures", "benchmark-evidence-schema-v3.json");
            File.Copy(fixture, Path.Join(reportsDirectory, $"{runId:N}.json"), overwrite: true);

            BenchmarkEvidenceReport loaded = Assert.IsType<BenchmarkEvidenceReport>(
                await repository.GetAsync(runId));
            Assert.Equal(3, loaded.SchemaVersion);
            Assert.NotNull(loaded.Quality);
            Assert.Equal("en-es-v1", loaded.Quality!.EvalSetId);

            await repository.SaveAsync(loaded);
            BenchmarkEvidenceReport reloaded = Assert.IsType<BenchmarkEvidenceReport>(
                await repository.GetAsync(runId));
            Assert.Equal(3, reloaded.SchemaVersion);
            Assert.NotNull(reloaded.Quality);
            Assert.Equal(loaded.Quality!.EvalSetId, reloaded.Quality.EvalSetId);
            Assert.Equal(loaded.Quality.WordErrorRate, reloaded.Quality.WordErrorRate);
            BenchmarkQualityFixtureResult originalFixture = Assert.Single(loaded.Quality.Fixtures);
            BenchmarkQualityFixtureResult reloadedFixture = Assert.Single(reloaded.Quality.Fixtures);
            Assert.Equal(originalFixture, reloadedFixture);
        }
        finally { Directory.Delete(root, recursive: true); }
    }

    [Fact]
    public async Task Schema_v2_reports_remain_readable_after_default_flip()
    {
        string root = NewRoot();
        try
        {
            var repository = new BenchmarkEvidenceRepository(new SqliteUserBenchmarkDatabase(root));
            var runId = Guid.NewGuid();
            var report = new BenchmarkEvidenceReport
            {
                RunId = runId,
                Kind = BenchmarkEvidenceKind.Observation,
                Scenario = "asr",
                RunMode = "ordinary-stage",
                Status = BenchmarkEvidenceStatus.Completed,
                CompletedAtUtc = DateTimeOffset.UtcNow,
                SchemaVersion = 2
            };

            await repository.SaveAsync(report);
            BenchmarkEvidenceReport loaded = Assert.IsType<BenchmarkEvidenceReport>(await repository.GetAsync(runId));
            Assert.Equal(2, loaded.SchemaVersion);
            Assert.Null(loaded.Quality);
        }
        finally { Directory.Delete(root, recursive: true); }
    }

    private static string NewRoot() => Path.Join(Path.GetTempPath(), "Trackdub.Evidence.Tests", Guid.NewGuid().ToString("N"));

    private static BenchmarkEvidenceReport Observation(Guid id, DateTimeOffset completedAt) => new()
    {
        RunId = id,
        Kind = BenchmarkEvidenceKind.Observation,
        Scenario = "asr",
        RunMode = "ordinary-stage",
        Status = BenchmarkEvidenceStatus.Completed,
        CompletedAtUtc = completedAt
    };

    private sealed class ThrowingEvidenceRepository : IBenchmarkEvidenceRepository
    {
        public Task SaveAsync(BenchmarkEvidenceReport report, CancellationToken cancellationToken = default) =>
            throw new IOException("Storage unavailable");
        public Task<BenchmarkEvidenceReport?> GetAsync(Guid runId, CancellationToken cancellationToken = default) =>
            Task.FromResult<BenchmarkEvidenceReport?>(null);
        public Task<IReadOnlyList<BenchmarkEvidenceReport>> ListRecentAsync(
            BenchmarkEvidenceKind? kind, int limit, CancellationToken cancellationToken = default) =>
            Task.FromResult<IReadOnlyList<BenchmarkEvidenceReport>>([]);
    }
}
