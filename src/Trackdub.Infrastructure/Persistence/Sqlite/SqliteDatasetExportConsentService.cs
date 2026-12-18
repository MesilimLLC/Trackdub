using Trackdub.Contracts;
using Trackdub.Domain.Projects;
using Microsoft.Data.Sqlite;

namespace Trackdub.Infrastructure.Persistence.Sqlite;

public sealed class SqliteDatasetExportConsentService(
    SqliteProjectDatabase database,
    IScopedConnectionProvider? scopedConnectionProvider = null)
    : IDatasetExportConsentService
{
    private readonly SqliteProjectDatabase database = database ?? throw new ArgumentNullException(nameof(database));

    public async Task<bool> IsConsentGrantedAsync(Guid projectId, CancellationToken cancellationToken)
    {
        DatasetExportConsentRecord? record = await GetConsentAsync(projectId, cancellationToken).ConfigureAwait(false);
        return record?.IsActive == true;
    }

    public async Task<DatasetExportConsentRecord?> GetConsentAsync(Guid projectId, CancellationToken cancellationToken)
    {
        if (!File.Exists(database.DatabasePath))
        {
            return null;
        }

        await database.InitializeAsync(cancellationToken).ConfigureAwait(false);
        await using SqliteConnectionLease connectionLease = await OpenConnectionAsync(cancellationToken).ConfigureAwait(false);
        SqliteConnection connection = connectionLease.Connection;
        await using SqliteCommand command = connection.CreateCommand();
        command.CommandText =
            """
            SELECT id, project_id, granted_at_utc, consent_version, notes, expires_at_utc, revoked_at_utc
            FROM dataset_export_consents
            WHERE project_id = $projectId;
            """;
        command.Parameters.AddWithValue("$projectId", SqliteValueConverters.ToDbValue(projectId));

        await using SqliteDataReader reader = await command.ExecuteReaderAsync(cancellationToken).ConfigureAwait(false);
        if (!await reader.ReadAsync(cancellationToken).ConfigureAwait(false))
        {
            return null;
        }

        return ReadRecord(reader);
    }

    public async Task<DatasetExportConsentRecord> RecordConsentAsync(
        Guid projectId,
        string? notes,
        CancellationToken cancellationToken)
    {
        DatasetExportConsentRecord record = DatasetExportConsentRecord.Create(projectId, notes);

        await database.InitializeAsync(cancellationToken).ConfigureAwait(false);
        await using SqliteConnectionLease connectionLease = await OpenConnectionAsync(cancellationToken).ConfigureAwait(false);
        SqliteConnection connection = connectionLease.Connection;
        await EnsureProjectExistsAsync(projectId, connection, cancellationToken).ConfigureAwait(false);
        await using SqliteCommand command = connection.CreateCommand();
        command.CommandText =
            """
            INSERT INTO dataset_export_consents (
                id, project_id, granted_at_utc, consent_version, notes, expires_at_utc, revoked_at_utc)
            VALUES (
                $id, $projectId, $grantedAtUtc, $consentVersion, $notes, $expiresAtUtc, $revokedAtUtc)
            ON CONFLICT(project_id) DO UPDATE SET
                consent_version = excluded.consent_version,
                notes = excluded.notes,
                revoked_at_utc = NULL
            RETURNING id, project_id, granted_at_utc, consent_version, notes, expires_at_utc, revoked_at_utc;
            """;
        BindRecord(command, record);
        await using SqliteDataReader reader = await command.ExecuteReaderAsync(cancellationToken).ConfigureAwait(false);
        if (!await reader.ReadAsync(cancellationToken).ConfigureAwait(false))
        {
            throw new InvalidOperationException("Dataset export consent upsert did not return the stored record.");
        }

        return ReadRecord(reader);
    }

    public async Task RevokeConsentAsync(Guid projectId, CancellationToken cancellationToken)
    {
        if (!File.Exists(database.DatabasePath))
        {
            return;
        }

        await database.InitializeAsync(cancellationToken).ConfigureAwait(false);
        await using SqliteConnectionLease connectionLease = await OpenConnectionAsync(cancellationToken).ConfigureAwait(false);
        SqliteConnection connection = connectionLease.Connection;
        await using SqliteCommand command = connection.CreateCommand();
        command.CommandText =
            """
            UPDATE dataset_export_consents
            SET revoked_at_utc = $revokedAtUtc
            WHERE project_id = $projectId AND revoked_at_utc IS NULL;
            """;
        command.Parameters.AddWithValue("$projectId", SqliteValueConverters.ToDbValue(projectId));
        command.Parameters.AddWithValue("$revokedAtUtc", SqliteValueConverters.ToDbValue(DateTimeOffset.UtcNow));
        await command.ExecuteNonQueryAsync(cancellationToken).ConfigureAwait(false);
    }

    private async Task EnsureProjectExistsAsync(Guid projectId, SqliteConnection connection, CancellationToken cancellationToken)
    {
        await using SqliteCommand command = connection.CreateCommand();
        command.CommandText =
            """
            SELECT 1
            FROM projects
            WHERE id = $projectId
            LIMIT 1;
            """;
        command.Parameters.AddWithValue("$projectId", SqliteValueConverters.ToDbValue(projectId));

        object? result = await command.ExecuteScalarAsync(cancellationToken).ConfigureAwait(false);
        if (result is null)
        {
            throw new InvalidOperationException($"Cannot record dataset export consent for missing project '{projectId}'.");
        }
    }

    private static DatasetExportConsentRecord ReadRecord(SqliteDataReader reader) =>
        new(
            SqliteValueConverters.ParseGuid(reader.GetString(0)),
            SqliteValueConverters.ParseGuid(reader.GetString(1)),
            SqliteValueConverters.ParseDateTimeOffset(reader.GetString(2)),
            reader.GetString(3),
            reader.IsDBNull(4) ? null : reader.GetString(4),
            reader.IsDBNull(5) ? null : SqliteValueConverters.ParseDateTimeOffset(reader.GetString(5)),
            reader.IsDBNull(6) ? null : SqliteValueConverters.ParseDateTimeOffset(reader.GetString(6)));

    private static void BindRecord(SqliteCommand command, DatasetExportConsentRecord record)
    {
        command.Parameters.AddWithValue("$id", SqliteValueConverters.ToDbValue(record.Id));
        command.Parameters.AddWithValue("$projectId", SqliteValueConverters.ToDbValue(record.ProjectId));
        command.Parameters.AddWithValue("$grantedAtUtc", SqliteValueConverters.ToDbValue(record.GrantedAtUtc));
        command.Parameters.AddWithValue("$consentVersion", record.ConsentVersion);
        command.Parameters.AddWithValue("$notes", record.Notes is null ? DBNull.Value : record.Notes);
        command.Parameters.AddWithValue("$expiresAtUtc", record.ExpiresAtUtc is { } exp ? SqliteValueConverters.ToDbValue(exp) : DBNull.Value);
        command.Parameters.AddWithValue("$revokedAtUtc", record.RevokedAtUtc is { } rev ? SqliteValueConverters.ToDbValue(rev) : DBNull.Value);
    }

    private Task<SqliteConnectionLease> OpenConnectionAsync(CancellationToken cancellationToken) =>
        SqliteConnectionLease.OpenAsync(database, scopedConnectionProvider, cancellationToken);
}
