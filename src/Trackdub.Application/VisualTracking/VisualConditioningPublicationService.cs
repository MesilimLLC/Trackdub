using System.Collections.Immutable;
using System.Diagnostics.CodeAnalysis;
using System.Globalization;
using System.Security.Cryptography;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Application.VisualTracking;

/// <summary>A decoded source frame or an explicit gap for one planned conditioning cell.
/// The producer owns source/media verification and the named model's preprocessing.</summary>
public sealed record VisualConditioningFramePublication(long? SourcePts, string? Path,
    string? Sha256, VisualConditioningGapReason? GapReason);

/// <summary>Publishes track-scoped conditioning without choosing, confirming or authorizing a speaker.</summary>
public sealed class VisualConditioningPublicationService(IVisualMapRepository maps, IVisualConditioningArtifactStore store)
{
    public async Task<VisualMapRevision> PublishAsync(Guid expectedRevisionId, Guid trackId,
        VisualFrameGridPlan plan, VisualConditioningKind kind, string producerVersion, string? modelSha256,
        IReadOnlyList<VisualConditioningFramePublication> cells, CancellationToken cancellationToken,
        bool requireCompleteCoverage = false)
    {
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(plan.Source, nameof(plan));
        ArgumentNullException.ThrowIfNull(cells);
        ArgumentException.ThrowIfNullOrWhiteSpace(producerVersion);
        if (modelSha256 is not null && !IsLowerSha256(modelSha256))
        {
            throw new ArgumentException("Model SHA-256 must be 64 lowercase hexadecimal characters.", nameof(modelSha256));
        }
        cancellationToken.ThrowIfCancellationRequested();
        var source = plan.Source;
        var revision = await maps.ReadAsync(source.ProjectId, source.MediaAssetId, expectedRevisionId, cancellationToken)
            .ConfigureAwait(false) ?? throw new InvalidOperationException("Visual map revision is unavailable.");
        await EnsureCurrentAsync(source, expectedRevisionId, cancellationToken).ConfigureAwait(false);
        if (revision.Id != expectedRevisionId || revision.Map.Source != source)
        {
            throw new InvalidOperationException("Visual map source or revision changed.");
        }

        var map = revision.Map;
        map.Validate();
        var track = map.Tracks.SingleOrDefault(t => t.Id == trackId)
            ?? throw new ArgumentException("Visual track is unavailable.", nameof(trackId));
        var shot = map.Shots.Single(s => s.Id == track.ShotId);
        plan.Validate(source, shot);
        var profile = VisualConditioningFrameProfile.ForKind(kind);
        if (plan.FrameRate != profile.Rate || cells.Count != plan.Cells.Length ||
            (Int128)cells.Count * profile.Bytes > VisualConditioningFrameProfile.MaxStagedBytes)
        {
            throw new ArgumentException("Conditioning frame rate, coverage or working set is unsupported.");
        }
        if (requireCompleteCoverage && plan.Cells.Any(cell => !cell.SourcePts.HasValue))
        {
            throw new ArgumentException("Complete conditioning coverage requires a real source frame in every cell.", nameof(cells));
        }

        var artifacts = ImmutableArray.CreateBuilder<VisualConditioningArtifact>();
        var gaps = ImmutableArray.CreateBuilder<VisualConditioningGap>();
        var paths = new List<(VisualConditioningArtifact Artifact, string Path)>();
        for (int index = 0; index < cells.Count; index++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var cell = cells[index];
            ArgumentNullException.ThrowIfNull(cell, nameof(cells));
            var mapped = plan.Cells[index];
            if (cell.SourcePts != mapped.SourcePts)
            {
                throw new ArgumentException("Conditioning frame does not match its original source PTS.", nameof(cells));
            }
            if (requireCompleteCoverage && cell.GapReason is not null)
            {
                throw new ArgumentException("Complete conditioning coverage cannot contain an explicit gap.", nameof(cells));
            }

            if (cell.GapReason is { } reason)
            {
                if (cell.Path is not null || cell.Sha256 is not null ||
                    (!mapped.SourcePts.HasValue && reason != VisualConditioningGapReason.Missing))
                {
                    throw new ArgumentException("Explicit gaps must not carry bytes or inferred source observations.", nameof(cells));
                }
                gaps.Add(new(kind, trackId, null, mapped.TargetRange, reason));
                continue;
            }

            if (mapped.SourcePts is not long originalPts || string.IsNullOrWhiteSpace(cell.Path) ||
                !IsLowerSha256(cell.Sha256))
            {
                throw new ArgumentException("A conditioning frame requires its original source PTS and verified hash.", nameof(cells));
            }

            // Preserve the existing map schema while recording versioned producer, exact source PTS
            // and the rebased inference clock when the plan carries one. Keep source-pts-sha256
            // and frame-pts as the final two fields: the regional mask parser uses that suffix.
            string provenance = producerVersion;
            if (mapped.TimestampSeconds is double timestamp)
            {
                if (!double.IsFinite(timestamp) || timestamp < 0)
                {
                    throw new ArgumentException("Inference timestamp is invalid.", nameof(plan));
                }
                provenance = string.Concat(provenance, ";inference-timestamp=",
                    timestamp.ToString("R", CultureInfo.InvariantCulture));
            }
            provenance = string.Concat(provenance, ";source-pts-sha256=", plan.OriginalPtsSha256,
                ";frame-pts=", originalPts.ToString(CultureInfo.InvariantCulture));
            var artifact = new VisualConditioningArtifact(kind, trackId, null, mapped.TargetRange,
                cell.Sha256, profile.Bytes, provenance, profile.Recipe, modelSha256);
            artifacts.Add(artifact);
            paths.Add((artifact, cell.Path));
        }

        bool Replaces(Guid? id, VisualConditioningKind priorKind, VisualInterval range) =>
            id == trackId && priorKind == kind && range.Intersects(plan.Range);
        if (map.ConditioningArtifacts.Any(a => Replaces(a.TrackId, a.Kind, a.Range) && !plan.Range.Contains(a.Range)) ||
            map.ConditioningGaps.Any(g => Replaces(g.TrackId, g.Kind, g.Range) && !plan.Range.Contains(g.Range)))
        {
            throw new ArgumentException("Replacement cannot split an existing conditioning cell.");
        }

        var updated = map with
        {
            ConditioningArtifacts = map.ConditioningArtifacts.Where(a => !Replaces(a.TrackId, a.Kind, a.Range))
                .Concat(artifacts).ToImmutableArray(),
            ConditioningGaps = map.ConditioningGaps.Where(g => !Replaces(g.TrackId, g.Kind, g.Range))
                .Concat(gaps).ToImmutableArray()
        };
        updated.Validate();
        if (paths.Count > 0)
        {
            byte[] buffer = new byte[profile.Bytes];
            var verifiedFiles = new HashSet<(string Path, string Sha256)>();
            var publishedHashes = new HashSet<string>(StringComparer.Ordinal);
            foreach (var item in paths)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (!verifiedFiles.Add((item.Path, item.Artifact.Sha256)))
                {
                    continue;
                }

                await using var input = new FileStream(item.Path, FileMode.Open, FileAccess.Read, FileShare.Read,
                    bufferSize: 8192, FileOptions.Asynchronous | FileOptions.SequentialScan);
                if (input.Length != profile.Bytes)
                {
                    throw new InvalidDataException("Conditioning frame byte count is invalid.");
                }
                await input.ReadExactlyAsync(buffer, cancellationToken).ConfigureAwait(false);
                if (input.ReadByte() != -1 || !string.Equals(Convert.ToHexString(SHA256.HashData(buffer)),
                        item.Artifact.Sha256, StringComparison.OrdinalIgnoreCase))
                {
                    throw new InvalidDataException("Conditioning frame hash is invalid.");
                }

                profile.ValidateBytes(buffer);
                if (publishedHashes.Add(item.Artifact.Sha256))
                {
                    using var verified = new MemoryStream(buffer, writable: false);
                    await store.PublishAsync(item.Artifact, verified, cancellationToken).ConfigureAwait(false);
                }
            }
        }

        await EnsureCurrentAsync(source, expectedRevisionId, cancellationToken).ConfigureAwait(false);
        return await maps.PublishAsync(updated, expectedRevisionId, cancellationToken).ConfigureAwait(false);
    }

    private static bool IsLowerSha256([NotNullWhen(true)] string? value) =>
        value is { Length: 64 } && value.All(char.IsAsciiHexDigitLower);

    private async Task EnsureCurrentAsync(VisualSourceKey source, Guid revisionId, CancellationToken cancellationToken)
    {
        if (await maps.GetCurrentIdAsync(source.ProjectId, source.MediaAssetId, cancellationToken)
            .ConfigureAwait(false) != revisionId)
        {
            throw new InvalidOperationException("Visual map changed. Reload before publishing conditioning.");
        }
    }
}
