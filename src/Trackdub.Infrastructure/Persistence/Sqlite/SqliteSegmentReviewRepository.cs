using Trackdub.Contracts;
using Trackdub.Contracts.Transcripts;
using Trackdub.Domain.Transcript;
using Microsoft.Data.Sqlite;

namespace Trackdub.Infrastructure.Persistence.Sqlite;

public sealed class SqliteSegmentReviewRepository(
    SqliteProjectDatabase database,
    IScopedConnectionProvider? scopedConnectionProvider = null)
    : ISegmentReviewRepository
{
    private readonly SqliteProjectDatabase database = database ?? throw new ArgumentNullException(nameof(database));

    public async Task<SegmentReviewRecord> UpsertAsync(SegmentReviewRecord record, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(record);

        await database.InitializeAsync(cancellationToken).ConfigureAwait(false);
        await using SqliteConnectionLease connectionLease = await OpenConnectionAsync(cancellationToken).ConfigureAwait(false);
        SqliteConnection connection = connectionLease.Connection;
        await EnsureReviewOwnershipAsync(record, connection, cancellationToken).ConfigureAwait(false);
        await using SqliteCommand command = connection.CreateCommand();
        command.CommandText =
            """
            INSERT INTO segment_reviews (
                id, project_id, source_revision_id, segment_id, decision,
                original_text, edited_text, speaker_id, stage_run_id,
                created_at_utc, updated_at_utc, schema_version)
            VALUES (
                $id, $projectId, $sourceRevisionId, $segmentId, $decision,
                $originalText, $editedText, $speakerId, $stageRunId,
                $createdAtUtc, $updatedAtUtc, $schemaVersion)
            ON CONFLICT(project_id, source_revision_id, segment_id) DO UPDATE SET
                decision = excluded.decision,
                original_text = excluded.original_text,
                edited_text = excluded.edited_text,
                speaker_id = excluded.speaker_id,
                stage_run_id = excluded.stage_run_id,
                updated_at_utc = excluded.updated_at_utc,
                schema_version = excluded.schema_version
            RETURNING id, project_id, source_revision_id, segment_id, decision,
                      original_text, edited_text, speaker_id, stage_run_id,
                      created_at_utc, updated_at_utc, schema_version;
            """;
        BindRecord(command, record);
        await using SqliteDataReader reader = await command.ExecuteReaderAsync(cancellationToken).ConfigureAwait(false);
        if (!await reader.ReadAsync(cancellationToken).ConfigureAwait(false))
        {
            throw new InvalidOperationException("Segment review upsert did not return the stored record.");
        }

        return ReadRecord(reader);
    }

    public async Task<IReadOnlyList<SegmentReviewRecord>> ListByRevisionAsync(
        Guid projectId,
        Guid sourceRevisionId,
        CancellationToken cancellationToken)
    {
        if (!File.Exists(database.DatabasePath))
        {
            return [];
        }

        await database.InitializeAsync(cancellationToken).ConfigureAwait(false);
        await using SqliteConnectionLease connectionLease = await OpenConnectionAsync(cancellationToken).ConfigureAwait(false);
        await using SqliteCommand command = connectionLease.Connection.CreateCommand();
        command.CommandText =
            """
            SELECT id, project_id, source_revision_id, segment_id, decision,
                   original_text, edited_text, speaker_id, stage_run_id,
                   created_at_utc, updated_at_utc, schema_version
            FROM segment_reviews
            WHERE project_id = $projectId AND source_revision_id = $sourceRevisionId
            ORDER BY created_at_utc;
            """;
        command.Parameters.AddWithValue("$projectId", SqliteValueConverters.ToDbValue(projectId));
        command.Parameters.AddWithValue("$sourceRevisionId", SqliteValueConverters.ToDbValue(sourceRevisionId));
        return await ReadRecordsAsync(command, cancellationToken).ConfigureAwait(false);
    }

    public async Task<IReadOnlyList<SegmentReviewRecord>> ListByProjectAsync(
        Guid projectId,
        CancellationToken cancellationToken)
    {
        if (!File.Exists(database.DatabasePath))
        {
            return [];
        }

        await database.InitializeAsync(cancellationToken).ConfigureAwait(false);
        await using SqliteConnectionLease connectionLease = await OpenConnectionAsync(cancellationToken).ConfigureAwait(false);
        await using SqliteCommand command = connectionLease.Connection.CreateCommand();
        command.CommandText =
            """
            SELECT id, project_id, source_revision_id, segment_id, decision,
                   original_text, edited_text, speaker_id, stage_run_id,
                   created_at_utc, updated_at_utc, schema_version
            FROM segment_reviews
            WHERE project_id = $projectId
            ORDER BY created_at_utc;
            """;
        command.Parameters.AddWithValue("$projectId", SqliteValueConverters.ToDbValue(projectId));
        return await ReadRecordsAsync(command, cancellationToken).ConfigureAwait(false);
    }

    private static async Task<IReadOnlyList<SegmentReviewRecord>> ReadRecordsAsync(
        SqliteCommand command,
        CancellationToken cancellationToken)
    {
        var records = new List<SegmentReviewRecord>();
        await using SqliteDataReader reader = await command.ExecuteReaderAsync(cancellationToken).ConfigureAwait(false);
        while (await reader.ReadAsync(cancellationToken).ConfigureAwait(false))
        {
            records.Add(ReadRecord(reader));
        }

        return records;
    }

    private async Task EnsureReviewOwnershipAsync(
        SegmentReviewRecord record,
        SqliteConnection connection,
        CancellationToken cancellationToken)
    {
        await using SqliteCommand command = connection.CreateCommand();
        command.CommandText =
            """
            SELECT 1
            FROM transcript_revisions revision
            INNER JOIN transcript_segments segment
                ON segment.transcript_revision_id = revision.id
            WHERE revision.id = $sourceRevisionId
              AND revision.project_id = $projectId
              AND segment.id = $segmentId
            LIMIT 1;
            """;
        command.Parameters.AddWithValue("$projectId", SqliteValueConverters.ToDbValue(record.ProjectId));
        command.Parameters.AddWithValue("$sourceRevisionId", SqliteValueConverters.ToDbValue(record.SourceRevisionId));
        command.Parameters.AddWithValue("$segmentId", SqliteValueConverters.ToDbValue(record.SegmentId));

        object? result = await command.ExecuteScalarAsync(cancellationToken).ConfigureAwait(false);
        if (result is null)
        {
            throw new InvalidOperationException(
                $"Cannot record a review for project '{record.ProjectId}', revision '{record.SourceRevisionId}', and segment '{record.SegmentId}' unless the segment belongs to that revision and project.");
        }
    }

    private static SegmentReviewRecord ReadRecord(SqliteDataReader reader) =>
        new(
            SqliteValueConverters.ParseGuid(reader.GetString(0)),
            SqliteValueConverters.ParseGuid(reader.GetString(1)),
            SqliteValueConverters.ParseGuid(reader.GetString(2)),
            SqliteValueConverters.ParseGuid(reader.GetString(3)),
            (SegmentReviewDecision)reader.GetInt64(4),
            reader.GetString(5),
            reader.IsDBNull(6) ? null : reader.GetString(6),
            reader.IsDBNull(7) ? null : SqliteValueConverters.ParseGuid(reader.GetString(7)),
            reader.IsDBNull(8) ? null : SqliteValueConverters.ParseGuid(reader.GetString(8)),
            SqliteValueConverters.ParseDateTimeOffset(reader.GetString(9)),
            SqliteValueConverters.ParseDateTimeOffset(reader.GetString(10)),
            reader.GetInt32(11));

    private static void BindRecord(SqliteCommand command, SegmentReviewRecord record)
    {
        command.Parameters.AddWithValue("$id", SqliteValueConverters.ToDbValue(record.Id));
        command.Parameters.AddWithValue("$projectId", SqliteValueConverters.ToDbValue(record.ProjectId));
        command.Parameters.AddWithValue("$sourceRevisionId", SqliteValueConverters.ToDbValue(record.SourceRevisionId));
        command.Parameters.AddWithValue("$segmentId", SqliteValueConverters.ToDbValue(record.SegmentId));
        command.Parameters.AddWithValue("$decision", (long)record.Decision);
        command.Parameters.AddWithValue("$originalText", record.OriginalText);
        command.Parameters.AddWithValue("$editedText", record.EditedText is null ? DBNull.Value : record.EditedText);
        command.Parameters.AddWithValue("$speakerId", record.SpeakerId is { } speakerId ? SqliteValueConverters.ToDbValue(speakerId) : DBNull.Value);
        command.Parameters.AddWithValue("$stageRunId", record.StageRunId is { } stageRunId ? SqliteValueConverters.ToDbValue(stageRunId) : DBNull.Value);
        command.Parameters.AddWithValue("$createdAtUtc", SqliteValueConverters.ToDbValue(record.CreatedAtUtc));
        command.Parameters.AddWithValue("$updatedAtUtc", SqliteValueConverters.ToDbValue(record.UpdatedAtUtc));
        command.Parameters.AddWithValue("$schemaVersion", record.SchemaVersion);
    }

    private Task<SqliteConnectionLease> OpenConnectionAsync(CancellationToken cancellationToken) =>
        SqliteConnectionLease.OpenAsync(database, scopedConnectionProvider, cancellationToken);
}
