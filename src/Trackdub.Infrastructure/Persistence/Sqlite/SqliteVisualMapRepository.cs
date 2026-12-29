using System.Security.Cryptography;
using System.Text.Json;
using Microsoft.Data.Sqlite;
using Trackdub.Contracts;
using Trackdub.Contracts.Transcripts;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Infrastructure.Persistence.Sqlite;

public sealed class SqliteVisualMapRepository(SqliteProjectDatabase database, IArtifactStore store) : IVisualMapRepository
{
    private static string Manifest(Guid id) => $"artifacts/visual-map/{id:N}.json";

    public async Task<Guid?> GetCurrentIdAsync(Guid projectId, Guid assetId, CancellationToken cancellationToken)
    {
        await database.InitializeAsync(cancellationToken).ConfigureAwait(false);
        await using var connection = await database.OpenConnectionAsync(cancellationToken).ConfigureAwait(false);
        await using var command = connection.CreateCommand();
        command.CommandText =
            """
            SELECT id FROM visual_map_revisions
            WHERE project_id = $project AND asset_id = $asset ORDER BY sequence DESC LIMIT 1;
            """;
        command.Parameters.AddWithValue("$project", projectId.ToString("D"));
        command.Parameters.AddWithValue("$asset", assetId.ToString("D"));
        return await command.ExecuteScalarAsync(cancellationToken).ConfigureAwait(false) is string id
            ? Guid.Parse(id) : null;
    }

    public async Task<VisualMapRevision?> ReadAsync(
        Guid projectId, Guid assetId, Guid? revisionId, CancellationToken cancellationToken)
    {
        await database.InitializeAsync(cancellationToken).ConfigureAwait(false);
        await using var connection = await database.OpenConnectionAsync(cancellationToken).ConfigureAwait(false);
        await using var command = connection.CreateCommand();
        command.CommandText =
            """
            SELECT r.id, r.sha256, r.schema_version, m.fingerprint_sha256, r.parent_id
            FROM visual_map_revisions r
            JOIN media_assets m ON m.id = r.asset_id AND m.project_id = r.project_id
            WHERE r.project_id = $project AND r.asset_id = $asset AND ($id IS NULL OR r.id = $id)
            ORDER BY r.sequence DESC LIMIT 1;
            """;
        command.Parameters.AddWithValue("$project", projectId.ToString("D"));
        command.Parameters.AddWithValue("$asset", assetId.ToString("D"));
        command.Parameters.AddWithValue("$id", (object?)revisionId?.ToString("D") ?? DBNull.Value);
        await using var reader = await command.ExecuteReaderAsync(cancellationToken).ConfigureAwait(false);
        if (!await reader.ReadAsync(cancellationToken).ConfigureAwait(false))
        {
            return null;
        }

        Guid id = Guid.Parse(reader.GetString(0));
        int schema = reader.GetInt32(2);
        if (schema is not (1 or 2))
        {
            throw new InvalidDataException("Unsupported visual map schema.");
        }

        byte[] bytes = await File.ReadAllBytesAsync(store.GetPath(Manifest(id)), cancellationToken).ConfigureAwait(false);
        if (Convert.ToHexString(SHA256.HashData(bytes)) != reader.GetString(1))
        {
            throw new InvalidDataException("Visual map integrity check failed.");
        }

        var revision = JsonSerializer.Deserialize<VisualMapRevision>(bytes);
        Guid? parent = reader.IsDBNull(4) ? null : Guid.Parse(reader.GetString(4));
        if (revision?.Map?.Source is not { } source || revision.Id != id || revision.ParentId != parent ||
            source.ProjectId != projectId || source.MediaAssetId != assetId ||
            !string.Equals(source.Sha256, reader.GetString(3), StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidDataException("Visual map does not match the recorded media or revision.");
        }

        revision.Map.Validate();
        if (schema != SchemaVersion(revision.Map))
        {
            throw new InvalidDataException("Visual map conditioning schema does not match the recorded version.");
        }
        await VerifyConditioningAsync(revision.Map, cancellationToken).ConfigureAwait(false);
        return revision;
    }

    public async Task<VisualMapRevision> PublishAsync(
        VisualMap map, Guid? expectedParent, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        ArgumentNullException.ThrowIfNull(map);
        map.Validate();
        var revision = new VisualMapRevision(Guid.NewGuid(), expectedParent, DateTimeOffset.UtcNow, map);
        await database.InitializeAsync(cancellationToken).ConfigureAwait(false);
        await store.EnsureLayoutAsync(cancellationToken).ConfigureAwait(false);
        await VerifyConditioningAsync(map, cancellationToken).ConfigureAwait(false);
        await using var handle = store.CreateWriteHandle(Manifest(revision.Id));
        byte[] bytes = JsonSerializer.SerializeToUtf8Bytes(revision);
        string hash = Convert.ToHexString(SHA256.HashData(bytes));
        await File.WriteAllBytesAsync(handle.TemporaryPath, bytes, cancellationToken).ConfigureAwait(false);

        await using var connection = await database.OpenConnectionAsync(cancellationToken).ConfigureAwait(false);
        using var transaction = connection.BeginTransaction(deferred: false);
        await InsertRevisionAsync(connection, transaction, revision, hash, cancellationToken).ConfigureAwait(false);
        await RecordSpeakersAsync(connection, transaction, revision, cancellationToken).ConfigureAwait(false);

        // Readers only discover the immutable file through a committed row. Never remove a file
        // after an uncertain commit outcome. A crash may leave an unreferenced, uniquely named file.
        var receipt = new ArtifactPromotionReceipt(revision.Id, handle, hash);
        await store.CommitNewAsync(handle, receipt, cancellationToken).ConfigureAwait(false);
        cancellationToken.ThrowIfCancellationRequested();
        transaction.Commit();
        return revision;
    }

    private static int SchemaVersion(VisualMap map) =>
        map.ConditioningArtifacts.IsEmpty && map.ConditioningGaps.IsEmpty ? 1 : 2;

    private async Task VerifyConditioningAsync(VisualMap map, CancellationToken cancellationToken)
    {
        foreach (var artifact in map.ConditioningArtifacts.DistinctBy(a => (a.RelativePath, a.ByteCount)))
        {
            cancellationToken.ThrowIfCancellationRequested();
            await using var stream = File.OpenRead(store.GetPath(artifact.RelativePath));
            if (stream.Length != artifact.ByteCount ||
                !string.Equals(Convert.ToHexString(await SHA256.HashDataAsync(stream, cancellationToken)
                    .ConfigureAwait(false)), artifact.Sha256, StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidDataException("Visual conditioning artifact integrity check failed.");
            }
        }
    }

    private static async Task InsertRevisionAsync(SqliteConnection connection, SqliteTransaction transaction,
        VisualMapRevision revision, string hash, CancellationToken cancellationToken)
    {
        var source = revision.Map.Source;
        await using var command = connection.CreateCommand();
        command.Transaction = transaction;
        command.CommandText =
            """
            INSERT INTO visual_map_revisions(id, project_id, asset_id, parent_id, sha256, schema_version)
            SELECT $id, $project, $asset, $parent, $hash, $schema
            FROM media_assets
            WHERE id = $asset AND project_id = $project AND has_video = 1
              AND fingerprint_sha256 = $fingerprint COLLATE NOCASE
              AND $parent IS (SELECT id FROM visual_map_revisions
                  WHERE project_id = $project AND asset_id = $asset ORDER BY sequence DESC LIMIT 1);
            """;
        command.Parameters.AddWithValue("$project", source.ProjectId.ToString("D"));
        command.Parameters.AddWithValue("$asset", source.MediaAssetId.ToString("D"));
        command.Parameters.AddWithValue("$fingerprint", source.Sha256);
        command.Parameters.AddWithValue("$id", revision.Id.ToString("D"));
        command.Parameters.AddWithValue("$parent", (object?)revision.ParentId?.ToString("D") ?? DBNull.Value);
        command.Parameters.AddWithValue("$hash", hash);
        command.Parameters.AddWithValue("$schema", SchemaVersion(revision.Map));
        if (await command.ExecuteNonQueryAsync(cancellationToken).ConfigureAwait(false) != 1)
        {
            throw new InvalidOperationException("The video source or visual map revision changed. Reload before saving.");
        }
    }

    private static async Task RecordSpeakersAsync(SqliteConnection connection, SqliteTransaction transaction,
        VisualMapRevision revision, CancellationToken cancellationToken)
    {
        await using var command = connection.CreateCommand();
        command.Transaction = transaction;
        command.CommandText =
            """
            INSERT INTO visual_map_speakers(revision_id, speaker_id)
            SELECT $revision, id FROM speakers
            WHERE id = $speaker AND project_id = $project AND merged_into_speaker_id IS NULL;
            """;
        command.Parameters.AddWithValue("$revision", revision.Id.ToString("D"));
        command.Parameters.AddWithValue("$project", revision.Map.Source.ProjectId.ToString("D"));
        var speaker = command.Parameters.Add("$speaker", SqliteType.Text);
        foreach (Guid id in revision.Map.ReferencedSpeakers())
        {
            speaker.Value = id.ToString("D");
            if (await command.ExecuteNonQueryAsync(cancellationToken).ConfigureAwait(false) != 1)
            {
                throw new InvalidOperationException("Visual map references an unknown or archived project speaker.");
            }
        }
    }
}
