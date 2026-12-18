using Trackdub.Domain.Projects;
using Trackdub.Domain.Transcript;
using Trackdub.Infrastructure.Persistence.Sqlite;
using Microsoft.Data.Sqlite;

namespace Trackdub.Infrastructure.Tests;

public sealed class SqliteSegmentReviewRepositoryTests
{
    private static async Task SeedRevisionAsync(
        SqliteProjectDatabase database,
        Guid projectId,
        Guid revisionId,
        CancellationToken cancellationToken = default)
    {
        await using SqliteConnection connection = await database.OpenConnectionAsync(cancellationToken);
        await using SqliteCommand command = connection.CreateCommand();
        command.CommandText =
            """
            INSERT INTO transcript_revisions (id, project_id, stage_run_id, revision_number, created_at_utc)
            VALUES ($id, $projectId, NULL, 1, $createdAtUtc);
            """;
        command.Parameters.AddWithValue("$id", revisionId.ToString());
        command.Parameters.AddWithValue("$projectId", projectId.ToString());
        command.Parameters.AddWithValue("$createdAtUtc", DateTimeOffset.UtcNow.ToString("O"));
        await command.ExecuteNonQueryAsync(cancellationToken);

        await using SqliteCommand segmentCommand = connection.CreateCommand();
        segmentCommand.CommandText =
            """
            INSERT INTO transcript_segments (
                id, transcript_revision_id, segment_index, start_seconds, end_seconds, text)
            VALUES ($id, $revisionId, 0, 0, 1, 'Test segment');
            """;
        segmentCommand.Parameters.AddWithValue("$id", revisionId.ToString());
        segmentCommand.Parameters.AddWithValue("$revisionId", revisionId.ToString());
        await segmentCommand.ExecuteNonQueryAsync(cancellationToken);
    }

    private static SegmentReviewRecord NewRecord(
        Guid projectId,
        Guid revisionId,
        SegmentReviewDecision decision = SegmentReviewDecision.Accepted) =>
        SegmentReviewRecord.Create(
            projectId,
            revisionId,
            revisionId,
            decision,
            originalText: "The train leaves at noon.",
            editedText: decision == SegmentReviewDecision.Edited ? "The train leaves at noon sharp." : null,
            speakerId: null,
            stageRunId: null);

    [Fact]
    public async Task UpsertAsync_persists_and_round_trips()
    {
        string projectRoot = Path.Join(Path.GetTempPath(), "Trackdub.Infrastructure.Tests", Guid.NewGuid().ToString("N"), "Reviews.trackdub");
        try
        {
            var database = new SqliteProjectDatabase(projectRoot);
            var projectRepository = new SqliteProjectRepository(database);
            var repository = new SqliteSegmentReviewRepository(database);
            DateTimeOffset now = DateTimeOffset.UtcNow;
            var project = new TrackdubProject(Guid.NewGuid(), "Reviews-RoundTrip", now, now);

            await projectRepository.InitializeAsync(project, TestContext.Current.CancellationToken);
            Guid revisionId = Guid.NewGuid();
            await SeedRevisionAsync(database, project.Id, revisionId);

            SegmentReviewRecord recorded = await repository.UpsertAsync(
                NewRecord(project.Id, revisionId, SegmentReviewDecision.Edited),
                TestContext.Current.CancellationToken);

            IReadOnlyList<SegmentReviewRecord> reloaded = await repository.ListByRevisionAsync(
                project.Id, revisionId, TestContext.Current.CancellationToken);

            SegmentReviewRecord reloadedRecord = Assert.Single(reloaded);
            Assert.Equal(recorded.Id, reloadedRecord.Id);
            Assert.Equal(project.Id, reloadedRecord.ProjectId);
            Assert.Equal(revisionId, reloadedRecord.SourceRevisionId);
            Assert.Equal(recorded.SegmentId, reloadedRecord.SegmentId);
            Assert.Equal(SegmentReviewDecision.Edited, reloadedRecord.Decision);
            Assert.Equal("The train leaves at noon.", reloadedRecord.OriginalText);
            Assert.Equal("The train leaves at noon sharp.", reloadedRecord.EditedText);
            Assert.Equal(SegmentReviewRecord.CurrentVersion, reloadedRecord.SchemaVersion);
        }
        finally
        {
            if (Directory.Exists(projectRoot))
            {
                Directory.Delete(projectRoot, recursive: true);
            }
        }
    }

    [Fact]
    public async Task UpsertAsync_same_key_updates_decision_and_preserves_identity()
    {
        string projectRoot = Path.Join(Path.GetTempPath(), "Trackdub.Infrastructure.Tests", Guid.NewGuid().ToString("N"), "Reviews-Upsert.trackdub");
        try
        {
            var database = new SqliteProjectDatabase(projectRoot);
            var projectRepository = new SqliteProjectRepository(database);
            var repository = new SqliteSegmentReviewRepository(database);
            DateTimeOffset now = DateTimeOffset.UtcNow;
            var project = new TrackdubProject(Guid.NewGuid(), "Reviews-Upsert", now, now);

            await projectRepository.InitializeAsync(project, TestContext.Current.CancellationToken);
            Guid revisionId = Guid.NewGuid();
            await SeedRevisionAsync(database, project.Id, revisionId);

            Guid segmentId = revisionId;
            SegmentReviewRecord first = SegmentReviewRecord.Create(
                project.Id, revisionId, segmentId, SegmentReviewDecision.Accepted,
                "The train leaves at noon.", null, null, null);
            SegmentReviewRecord inserted = await repository.UpsertAsync(first, TestContext.Current.CancellationToken);
            Assert.Equal(first.Id, inserted.Id);
            Assert.Equal(first.CreatedAtUtc, inserted.CreatedAtUtc);

            SegmentReviewRecord repeated = SegmentReviewRecord.Create(
                project.Id, revisionId, segmentId, SegmentReviewDecision.Rejected,
                "The train leaves at noon.", null, null, null);
            Assert.NotEqual(first.Id, repeated.Id);
            SegmentReviewRecord updated = await repository.UpsertAsync(repeated, TestContext.Current.CancellationToken);

            IReadOnlyList<SegmentReviewRecord> reloaded = await repository.ListByRevisionAsync(
                project.Id, revisionId, TestContext.Current.CancellationToken);

            SegmentReviewRecord reloadedRecord = Assert.Single(reloaded);
            Assert.Equal(first.Id, reloadedRecord.Id);
            Assert.Equal(first.CreatedAtUtc, reloadedRecord.CreatedAtUtc);
            Assert.Equal(SegmentReviewDecision.Rejected, reloadedRecord.Decision);
            Assert.True(reloadedRecord.UpdatedAtUtc >= first.UpdatedAtUtc);
            Assert.Equal(reloadedRecord.Id, updated.Id);
            Assert.Equal(reloadedRecord.CreatedAtUtc, updated.CreatedAtUtc);
        }
        finally
        {
            if (Directory.Exists(projectRoot))
            {
                Directory.Delete(projectRoot, recursive: true);
            }
        }
    }

    [Fact]
    public async Task ListByProjectAsync_filters_by_project()
    {
        string projectRoot = Path.Join(Path.GetTempPath(), "Trackdub.Infrastructure.Tests", Guid.NewGuid().ToString("N"), "Reviews-Project.trackdub");
        try
        {
            var database = new SqliteProjectDatabase(projectRoot);
            var projectRepository = new SqliteProjectRepository(database);
            var repository = new SqliteSegmentReviewRepository(database);
            DateTimeOffset now = DateTimeOffset.UtcNow;
            var projectA = new TrackdubProject(Guid.NewGuid(), "Reviews-A", now, now);
            var projectB = new TrackdubProject(Guid.NewGuid(), "Reviews-B", now, now);

            await projectRepository.InitializeAsync(projectA, TestContext.Current.CancellationToken);
            await projectRepository.InitializeAsync(projectB, TestContext.Current.CancellationToken);
            Guid revisionA = Guid.NewGuid();
            Guid revisionB = Guid.NewGuid();
            await SeedRevisionAsync(database, projectA.Id, revisionA);
            await SeedRevisionAsync(database, projectB.Id, revisionB);

            await repository.UpsertAsync(NewRecord(projectA.Id, revisionA), TestContext.Current.CancellationToken);
            await repository.UpsertAsync(NewRecord(projectB.Id, revisionB), TestContext.Current.CancellationToken);

            IReadOnlyList<SegmentReviewRecord> forA = await repository.ListByProjectAsync(projectA.Id, TestContext.Current.CancellationToken);
            IReadOnlyList<SegmentReviewRecord> forB = await repository.ListByProjectAsync(projectB.Id, TestContext.Current.CancellationToken);

            SegmentReviewRecord onlyA = Assert.Single(forA);
            SegmentReviewRecord onlyB = Assert.Single(forB);
            Assert.Equal(projectA.Id, onlyA.ProjectId);
            Assert.Equal(projectB.Id, onlyB.ProjectId);
        }
        finally
        {
            if (Directory.Exists(projectRoot))
            {
                Directory.Delete(projectRoot, recursive: true);
            }
        }
    }

    [Fact]
    public async Task ListByRevisionAsync_missing_database_returns_empty()
    {
        string projectRoot = Path.Join(Path.GetTempPath(), "Trackdub.Infrastructure.Tests", Guid.NewGuid().ToString("N"), "Reviews-Missing.trackdub");
        try
        {
            var repository = new SqliteSegmentReviewRepository(new SqliteProjectDatabase(projectRoot));

            IReadOnlyList<SegmentReviewRecord> records = await repository.ListByRevisionAsync(
                Guid.NewGuid(), Guid.NewGuid(), TestContext.Current.CancellationToken);

            Assert.Empty(records);
        }
        finally
        {
            if (Directory.Exists(projectRoot))
            {
                Directory.Delete(projectRoot, recursive: true);
            }
        }
    }

    [Fact]
    public async Task UpsertAsync_missing_source_revision_throws()
    {
        string projectRoot = Path.Join(Path.GetTempPath(), "Trackdub.Infrastructure.Tests", Guid.NewGuid().ToString("N"), "Reviews-MissingRevision.trackdub");
        try
        {
            var database = new SqliteProjectDatabase(projectRoot);
            var projectRepository = new SqliteProjectRepository(database);
            var repository = new SqliteSegmentReviewRepository(database);
            DateTimeOffset now = DateTimeOffset.UtcNow;
            var project = new TrackdubProject(Guid.NewGuid(), "Reviews-MissingRevision", now, now);

            await projectRepository.InitializeAsync(project, TestContext.Current.CancellationToken);

            await Assert.ThrowsAsync<InvalidOperationException>(() =>
                repository.UpsertAsync(NewRecord(project.Id, Guid.NewGuid()), TestContext.Current.CancellationToken));
        }
        finally
        {
            if (Directory.Exists(projectRoot))
            {
                Directory.Delete(projectRoot, recursive: true);
            }
        }
    }

    [Fact]
    public async Task UpsertAsync_rejects_project_and_segment_ownership_mismatches()
    {
        string projectRoot = Path.Join(Path.GetTempPath(), "Trackdub.Infrastructure.Tests", Guid.NewGuid().ToString("N"), "Reviews-Ownership.trackdub");
        try
        {
            var database = new SqliteProjectDatabase(projectRoot);
            var projectRepository = new SqliteProjectRepository(database);
            var repository = new SqliteSegmentReviewRepository(database);
            DateTimeOffset now = DateTimeOffset.UtcNow;
            var projectA = new TrackdubProject(Guid.NewGuid(), "Reviews-Ownership-A", now, now);
            var projectB = new TrackdubProject(Guid.NewGuid(), "Reviews-Ownership-B", now, now);
            await projectRepository.InitializeAsync(projectA, TestContext.Current.CancellationToken);
            await projectRepository.InitializeAsync(projectB, TestContext.Current.CancellationToken);
            Guid revisionA = Guid.NewGuid();
            Guid revisionB = Guid.NewGuid();
            await SeedRevisionAsync(database, projectA.Id, revisionA);
            await SeedRevisionAsync(database, projectB.Id, revisionB);

            await Assert.ThrowsAsync<InvalidOperationException>(() => repository.UpsertAsync(
                NewRecord(projectB.Id, revisionA),
                TestContext.Current.CancellationToken));
            await Assert.ThrowsAsync<InvalidOperationException>(() => repository.UpsertAsync(
                NewRecord(projectA.Id, revisionA) with { SegmentId = revisionB },
                TestContext.Current.CancellationToken));
        }
        finally
        {
            if (Directory.Exists(projectRoot))
            {
                Directory.Delete(projectRoot, recursive: true);
            }
        }
    }

    [Fact]
    public async Task Segment_reviews_database_constraints_reject_cross_revision_segment()
    {
        string projectRoot = Path.Join(Path.GetTempPath(), "Trackdub.Infrastructure.Tests", Guid.NewGuid().ToString("N"), "Reviews-ForeignKeys.trackdub");
        try
        {
            var database = new SqliteProjectDatabase(projectRoot);
            var projectRepository = new SqliteProjectRepository(database);
            DateTimeOffset now = DateTimeOffset.UtcNow;
            var project = new TrackdubProject(Guid.NewGuid(), "Reviews-ForeignKeys", now, now);
            await projectRepository.InitializeAsync(project, TestContext.Current.CancellationToken);
            Guid revisionA = Guid.NewGuid();
            Guid revisionB = Guid.NewGuid();
            await SeedRevisionAsync(database, project.Id, revisionA);
            await SeedRevisionAsync(database, project.Id, revisionB);

            await using SqliteConnection connection = await database.OpenConnectionAsync(TestContext.Current.CancellationToken);
            await using SqliteCommand command = connection.CreateCommand();
            command.CommandText =
                """
                INSERT INTO segment_reviews (
                    id, project_id, source_revision_id, segment_id, decision,
                    original_text, edited_text, speaker_id, stage_run_id,
                    created_at_utc, updated_at_utc, schema_version)
                VALUES (
                    $id, $projectId, $revisionA, $segmentB, 1,
                    'Test segment', NULL, NULL, NULL,
                    $createdAtUtc, $createdAtUtc, 1);
                """;
            command.Parameters.AddWithValue("$id", Guid.NewGuid().ToString());
            command.Parameters.AddWithValue("$projectId", project.Id.ToString());
            command.Parameters.AddWithValue("$revisionA", revisionA.ToString());
            command.Parameters.AddWithValue("$segmentB", revisionB.ToString());
            command.Parameters.AddWithValue("$createdAtUtc", now.ToString("O"));

            await Assert.ThrowsAsync<SqliteException>(async () =>
                await command.ExecuteNonQueryAsync(TestContext.Current.CancellationToken));
        }
        finally
        {
            if (Directory.Exists(projectRoot))
            {
                Directory.Delete(projectRoot, recursive: true);
            }
        }
    }

    [Fact]
    public async Task Reviews_cascade_on_project_delete()
    {
        string projectRoot = Path.Join(Path.GetTempPath(), "Trackdub.Infrastructure.Tests", Guid.NewGuid().ToString("N"), "Reviews-Cascade.trackdub");
        try
        {
            var database = new SqliteProjectDatabase(projectRoot);
            var projectRepository = new SqliteProjectRepository(database);
            var repository = new SqliteSegmentReviewRepository(database);
            DateTimeOffset now = DateTimeOffset.UtcNow;
            var project = new TrackdubProject(Guid.NewGuid(), "Reviews-Cascade", now, now);

            await projectRepository.InitializeAsync(project, TestContext.Current.CancellationToken);
            Guid revisionId = Guid.NewGuid();
            await SeedRevisionAsync(database, project.Id, revisionId);
            await repository.UpsertAsync(NewRecord(project.Id, revisionId), TestContext.Current.CancellationToken);

            var builder = new SqliteConnectionStringBuilder
            {
                DataSource = database.DatabasePath,
                ForeignKeys = true,
                Pooling = false
            };
            await using (SqliteConnection connection = new SqliteConnection(builder.ConnectionString))
            {
                await connection.OpenAsync(TestContext.Current.CancellationToken);
                await using SqliteCommand command = connection.CreateCommand();
                command.CommandText = "DELETE FROM projects WHERE id = $id;";
                command.Parameters.AddWithValue("$id", project.Id.ToString());
                await command.ExecuteNonQueryAsync(TestContext.Current.CancellationToken);
            }

            IReadOnlyList<SegmentReviewRecord> reloaded = await repository.ListByProjectAsync(project.Id, TestContext.Current.CancellationToken);
            Assert.Empty(reloaded);
        }
        finally
        {
            if (Directory.Exists(projectRoot))
            {
                Directory.Delete(projectRoot, recursive: true);
            }
        }
    }
}
