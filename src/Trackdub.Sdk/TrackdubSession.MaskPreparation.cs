using System.Collections.Immutable;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Trackdub.Application.SemanticPrompts;
using Trackdub.Application.VisualTracking;
using Trackdub.Contracts.SemanticPrompts;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Sdk;

public sealed record PreparedMaskFrame(
    VisualInterval TargetRange,
    long SourcePts,
    double TimestampSeconds,
    ExactSourceFrameFile ExportedFrame);

public sealed record PreparedShotMasks(
    Guid ShotId,
    Guid TrackId,
    VisualInterval RequestedRange,
    RegionalAudioTrimReceipt Trim,
    VisualFrameGridPlan? InferencePlan,
    string Status,
    string? BlockedReason,
    ImmutableArray<PreparedMaskFrame> Frames);

public sealed record MultiShotMaskPreparationResult(
    Guid RevisionId,
    DateTimeOffset CreatedAtUtc,
    MultiShotRegionalSeparationRequest Request,
    string ExportDirectory,
    ImmutableArray<PreparedShotMasks> Shots);

public sealed record ReviewedMaskDigest(
    long SourcePts,
    string TensorSha256,
    long ByteCount);

public sealed record MaskReviewEvidence(
    string Reviewer,
    DateTimeOffset ReviewedAtUtc,
    ImmutableArray<long> ReviewedSourcePts,
    ImmutableArray<ReviewedMaskDigest> ReviewedMasks,
    string TrackerRecipeJson,
    string TrackerRecipeSha256,
    bool Accepted);

public sealed partial class TrackdubSession
{
    private const int MaxRevisionParentWalk = 256;

    /// <summary>Prepares exact real-PTS frames for shots whose inference-grid masks are missing or stale.
    /// Holds the project lock across read, probe, validation, and the single verified export pass,
    /// and releases it before returning so interactive tracking and review never run under the lock.</summary>
    public async Task<MultiShotMaskPreparationResult> PrepareMultiShotMasksAsync(
        MultiShotRegionalSeparationRequest request, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ValidateMultiShotRequestShape(request);
        cancellationToken.ThrowIfCancellationRequested();

        using var projectLock = ProjectLock.Acquire(ProjectRootPath);
        var (_, media, revision) = await ReadReviewedSourceAsync(request.RevisionId, cancellationToken)
            .ConfigureAwait(false);
        var source = revision.Map.Source;
        revision.Map.Validate();

        var audioProbe = Services.GetRequiredService<IRegionalSourceAudioProbe>();
        var audioFormat = await audioProbe.ProbeAsync(media.SourceFilePath, source, cancellationToken)
            .ConfigureAwait(false);

        var frameDecoder = Services.GetRequiredService<IExactSourceFrameDecoder>();
        await using var frameSession = await frameDecoder.OpenSessionAsync(
            media.SourceFilePath, source, cancellationToken).ConfigureAwait(false);
        var timeline = await frameSession.EnumerateFramePtsAsync(cancellationToken).ConfigureAwait(false);

        var validation = MultiShotTargetValidator.Validate(
            revision, source, request.SpeakerId,
            request.Targets.Select(ToValidationTarget).ToArray(),
            timeline, audioFormat, request.AudioTrim, request.MaximumAudioTrimMilliseconds,
            requirePublishedMasks: false);

        var unionPts = validation.Targets
            .Where(t => t.MaskStatus == MultiShotMaskStatus.NeedsGeneration && t.InferencePlan is not null)
            .SelectMany(t => t.InferencePlan!.Cells.Select(cell => cell.SourcePts!.Value))
            .Distinct()
            .OrderBy(pts => pts)
            .ToArray();

        string exportDir = Path.Join(ProjectRootPath, "artifacts", "mask-preparation", Guid.NewGuid().ToString("N"));
        var exportedByPts = new Dictionary<long, ExactSourceFrameFile>(unionPts.Length);
        if (unionPts.Length > 0)
        {
            Directory.CreateDirectory(exportDir);
            int maxFramesPerBatch = ExactSourceFrameLimits.MaxFramesFor(source);
            for (int offset = 0; offset < unionPts.Length; offset += maxFramesPerBatch)
            {
                long[] batch = unionPts[offset..Math.Min(offset + maxFramesPerBatch, unionPts.Length)];
                var exported = await frameSession.ExportFramesAsync(batch, exportDir, cancellationToken)
                    .ConfigureAwait(false);
                foreach (var file in exported)
                {
                    exportedByPts[file.SourcePts] = file;
                }
            }
        }

        await frameSession.CompleteAsync(cancellationToken).ConfigureAwait(false);

        var shots = ImmutableArray.CreateBuilder<PreparedShotMasks>(validation.Targets.Length);
        foreach (var item in validation.Targets)
        {
            var trimReceipt = RegionalAudioTrimReceipt.FromPlan(item.TrimPlan);
            if (item.MaskStatus != MultiShotMaskStatus.NeedsGeneration || item.InferencePlan is null)
            {
                shots.Add(new(item.ShotId, item.TrackId, item.RequestedRange, trimReceipt,
                    item.InferencePlan, item.MaskStatus, item.BlockedReason, []));
                continue;
            }

            var frames = ImmutableArray.CreateBuilder<PreparedMaskFrame>(item.InferencePlan.Cells.Length);
            foreach (var cell in item.InferencePlan.Cells)
            {
                long pts = cell.SourcePts!.Value;
                if (!exportedByPts.TryGetValue(pts, out var file))
                {
                    throw new InvalidDataException($"Prepared export is missing source frame PTS {pts}.");
                }
                frames.Add(new(cell.TargetRange, pts, cell.TimestampSeconds!.Value, file));
            }
            shots.Add(new(item.ShotId, item.TrackId, item.RequestedRange, trimReceipt,
                item.InferencePlan, MultiShotMaskStatus.NeedsGeneration, item.BlockedReason,
                frames.MoveToImmutable()));
        }

        return new(revision.Id, DateTimeOffset.UtcNow, request, exportDir, shots.MoveToImmutable());
    }

    /// <summary>Publishes complete, operator-reviewed inference masks for one prepared shot.
    /// Recomputes trim and inference geometry, verifies per-mask byte counts/SHA-256 against the
    /// reviewed digests, and verifies the exact tracker recipe JSON and SHA-256.</summary>
    public async Task<VisualMapRevision> PublishPreparedMasksAsync(
        MultiShotMaskPreparationResult preparation,
        Guid shotId,
        Guid expectedRevisionId,
        IReadOnlyList<VisualConditioningFramePublication> cells,
        string producerVersion,
        string? modelSha256,
        MaskReviewEvidence review,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(preparation);
        ArgumentNullException.ThrowIfNull(cells);
        ArgumentException.ThrowIfNullOrWhiteSpace(producerVersion);
        ArgumentNullException.ThrowIfNull(review);
        cancellationToken.ThrowIfCancellationRequested();

        var preparedShot = preparation.Shots.SingleOrDefault(s => s.ShotId == shotId)
            ?? throw new ArgumentException($"Shot {shotId:D} is not present in the mask preparation.", nameof(shotId));
        if (preparedShot.Status != MultiShotMaskStatus.NeedsGeneration || preparedShot.InferencePlan is null)
        {
            throw new InvalidOperationException($"Shot {shotId:D} is not awaiting mask publication (status: {preparedShot.Status}).");
        }
        if (!review.Accepted || string.IsNullOrWhiteSpace(review.Reviewer))
        {
            throw new InvalidOperationException("Operator review acceptance and reviewer identity are required before publishing masks.");
        }
        if (review.ReviewedAtUtc < preparation.CreatedAtUtc)
        {
            throw new InvalidOperationException("Review timestamp precedes mask preparation.");
        }

        using var projectLock = ProjectLock.Acquire(ProjectRootPath);
        var (_, media, currentRevision) = await ReadReviewedSourceAsync(expectedRevisionId, cancellationToken)
            .ConfigureAwait(false);
        var source = currentRevision.Map.Source;
        currentRevision.Map.Validate();

        if (!await IsAncestorOrSameRevisionAsync(source, currentRevision, preparation.RevisionId, cancellationToken)
                .ConfigureAwait(false))
        {
            throw new InvalidOperationException("StalePreparation: preparation revision is not an ancestor of the current map revision.");
        }
        if (preparedShot.InferencePlan.Source != source)
        {
            throw new InvalidOperationException("StalePreparation: project source changed after mask preparation.");
        }

        var audioProbe = Services.GetRequiredService<IRegionalSourceAudioProbe>();
        var audioFormat = await audioProbe.ProbeAsync(media.SourceFilePath, source, cancellationToken)
            .ConfigureAwait(false);

        var frameDecoder = Services.GetRequiredService<IExactSourceFrameDecoder>();
        await using var frameSession = await frameDecoder.OpenSessionAsync(
            media.SourceFilePath, source, cancellationToken).ConfigureAwait(false);
        var timeline = await frameSession.EnumerateFramePtsAsync(cancellationToken).ConfigureAwait(false);
        await frameSession.CompleteAsync(cancellationToken).ConfigureAwait(false);

        var target = preparation.Request.Targets.SingleOrDefault(t => t.ShotId == shotId)
            ?? throw new InvalidOperationException("StalePreparation: shot target missing from preparation request.");
        var validation = MultiShotTargetValidator.Validate(
            currentRevision, source, preparation.Request.SpeakerId,
            [ToValidationTarget(target)], timeline, audioFormat,
            preparation.Request.AudioTrim, preparation.Request.MaximumAudioTrimMilliseconds,
            requirePublishedMasks: false);
        var validated = AssertSingleValidated(validation);
        if (validated.MaskStatus == MultiShotMaskStatus.Blocked || validated.InferencePlan is null)
        {
            throw new InvalidOperationException($"StalePreparation: {validated.BlockedReason ?? "target is blocked."}");
        }

        VerifyPreparedMatchesRecomputed(preparedShot, validated.TrimPlan, validated.InferencePlan);
        await VerifyExportedFrameHashesAsync(preparedShot, cancellationToken).ConfigureAwait(false);
        ValidateTrackerRecipe(review, producerVersion, modelSha256, validated.InferencePlan);
        await ValidateReviewedMaskDigestsAsync(cells, review, validated.InferencePlan, cancellationToken)
            .ConfigureAwait(false);

        var publisher = Services.GetRequiredService<VisualConditioningPublicationService>();
        return await publisher.PublishAsync(
            expectedRevisionId,
            preparedShot.TrackId,
            validated.InferencePlan,
            VisualConditioningKind.SegmentationMasks,
            producerVersion,
            modelSha256,
            cells,
            cancellationToken,
            requireCompleteCoverage: true).ConfigureAwait(false);
    }

    private async Task<bool> IsAncestorOrSameRevisionAsync(
        VisualSourceKey source, VisualMapRevision current, Guid targetRevisionId, CancellationToken ct)
    {
        VisualMapRevision? cursor = current;
        for (int depth = 0; depth <= MaxRevisionParentWalk && cursor is not null; depth++)
        {
            if (cursor.Id == targetRevisionId)
            {
                return true;
            }
            if (cursor.ParentId is not Guid parentId)
            {
                return false;
            }
            cursor = await VisualMaps.ReadAsync(source.ProjectId, source.MediaAssetId, parentId, ct)
                .ConfigureAwait(false);
        }
        return false;
    }

    private static MultiShotValidatedTarget AssertSingleValidated(MultiShotValidationResult validation)
    {
        if (validation.Targets.Length != 1)
        {
            throw new InvalidOperationException("StalePreparation: " + string.Join("; ", validation.Errors));
        }
        return validation.Targets[0];
    }

    private static void VerifyPreparedMatchesRecomputed(
        PreparedShotMasks prepared, RegionalAudioTrimPlan recomputedTrim, VisualFrameGridPlan recomputed)
    {
        if (prepared.Trim.EffectiveRange != recomputedTrim.EffectiveRange ||
            prepared.Trim.AudioStreamStartPts != recomputedTrim.AudioStreamStartPts ||
            prepared.Trim.AudioStreamEndPts != recomputedTrim.AudioStreamEndPts ||
            prepared.Trim.AudioStartOffsetFromVideoOrigin != recomputedTrim.AudioStartOffsetFromVideoOrigin ||
            prepared.Trim.AudioFormat != recomputedTrim.AudioFormat)
        {
            throw new InvalidOperationException("StalePreparation: recomputed audio trim plan no longer matches preparation.");
        }
        if (prepared.InferencePlan is null ||
            prepared.InferencePlan.Range != recomputed.Range ||
            prepared.InferencePlan.Cells.Length != recomputed.Cells.Length ||
            prepared.Frames.Length != recomputed.Cells.Length)
        {
            throw new InvalidOperationException("StalePreparation: recomputed inference grid no longer matches preparation.");
        }
        for (int i = 0; i < recomputed.Cells.Length; i++)
        {
            var expected = recomputed.Cells[i];
            var preparedFrame = prepared.Frames[i];
            if (preparedFrame.TargetRange != expected.TargetRange ||
                preparedFrame.SourcePts != expected.SourcePts ||
                Math.Abs(preparedFrame.TimestampSeconds - expected.TimestampSeconds!.Value) > 1e-9d)
            {
                throw new InvalidOperationException("StalePreparation: prepared frame geometry or timestamps drifted from current source/map.");
            }
        }
    }

    private static async Task VerifyExportedFrameHashesAsync(PreparedShotMasks prepared, CancellationToken ct)
    {
        foreach (var frame in prepared.Frames)
        {
            if (!File.Exists(frame.ExportedFrame.Path))
            {
                throw new InvalidOperationException($"StalePreparation: exported frame '{frame.ExportedFrame.Path}' is missing.");
            }
            await using var stream = File.OpenRead(frame.ExportedFrame.Path);
            string actual = Convert.ToHexString(await SHA256.HashDataAsync(stream, ct).ConfigureAwait(false));
            if (!string.Equals(actual, frame.ExportedFrame.Sha256, StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidOperationException("StalePreparation: exported preparation frame hash changed.");
            }
        }
    }

    private static void ValidateTrackerRecipe(
        MaskReviewEvidence review, string producerVersion, string? modelSha256, VisualFrameGridPlan plan)
    {
        if (string.IsNullOrWhiteSpace(review.TrackerRecipeJson) || string.IsNullOrWhiteSpace(review.TrackerRecipeSha256))
        {
            throw new InvalidDataException("Tracker recipe JSON and SHA-256 are required for reviewed mask publication.");
        }
        byte[] recipeBytes = Encoding.UTF8.GetBytes(review.TrackerRecipeJson);
        string computedHash = Convert.ToHexString(SHA256.HashData(recipeBytes)).ToLowerInvariant();
        if (!string.Equals(computedHash, review.TrackerRecipeSha256, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidDataException("Tracker recipe SHA-256 does not match TrackerRecipeJson UTF-8 bytes.");
        }

        using var doc = JsonDocument.Parse(recipeBytes);
        var root = doc.RootElement;
        string? recipeProducer = root.TryGetProperty("producerVersion", out var p) ? p.GetString() : null;
        string? recipeModel = root.TryGetProperty("modelSha256", out var m) ? m.GetString() : null;
        string? workerContract = root.TryGetProperty("workerContract", out var w) ? w.GetString() : null;
        string? maskRecipe = root.TryGetProperty("maskRecipe", out var mr) ? mr.GetString() : null;
        if (modelSha256 is not { Length: 64 } expectedModelHash || !expectedModelHash.All(char.IsAsciiHexDigit) ||
            recipeModel is not { Length: 64 } actualModelHash || !actualModelHash.All(char.IsAsciiHexDigit) ||
            !string.Equals(recipeProducer, producerVersion, StringComparison.Ordinal) ||
            !string.Equals(actualModelHash, expectedModelHash, StringComparison.OrdinalIgnoreCase) ||
            string.IsNullOrWhiteSpace(workerContract) ||
            !string.Equals(maskRecipe, VisualConditioningFrameProfile.ForKind(VisualConditioningKind.SegmentationMasks).Recipe, StringComparison.Ordinal))
        {
            throw new InvalidDataException("Tracker recipe producer, model hash, worker contract, or mask recipe does not match publication arguments.");
        }

        if (!root.TryGetProperty("sourcePts", out var ptsProp) || ptsProp.ValueKind != JsonValueKind.Array ||
            !root.TryGetProperty("timestamps", out var tsProp) || tsProp.ValueKind != JsonValueKind.Array)
        {
            throw new InvalidDataException("Tracker recipe must record ordered sourcePts and timestamps.");
        }
        long[] recipePts;
        double[] recipeTs;
        try
        {
            recipePts = ptsProp.EnumerateArray().Select(e => e.GetInt64()).ToArray();
            recipeTs = tsProp.EnumerateArray().Select(e => e.GetDouble()).ToArray();
        }
        catch (InvalidOperationException ex)
        {
            throw new InvalidDataException("Tracker recipe sourcePts or timestamps contain an invalid JSON value type.", ex);
        }
        if (recipePts.Length != plan.Cells.Length || recipeTs.Length != plan.Cells.Length)
        {
            throw new InvalidDataException("Tracker recipe frame count does not match the recomputed inference plan.");
        }
        for (int i = 0; i < plan.Cells.Length; i++)
        {
            if (recipePts[i] != plan.Cells[i].SourcePts!.Value ||
                Math.Abs(recipeTs[i] - plan.Cells[i].TimestampSeconds!.Value) > 1e-9d)
            {
                throw new InvalidDataException("Tracker recipe source PTS or inference timestamps do not match the recomputed inference plan.");
            }
        }
    }

    private static async Task ValidateReviewedMaskDigestsAsync(
        IReadOnlyList<VisualConditioningFramePublication> cells,
        MaskReviewEvidence review,
        VisualFrameGridPlan plan,
        CancellationToken ct)
    {
        if (cells.Count != plan.Cells.Length ||
            review.ReviewedSourcePts.Length != plan.Cells.Length ||
            review.ReviewedMasks.Length != plan.Cells.Length)
        {
            throw new InvalidDataException("Reviewed mask evidence and publication cells must cover every inference cell completely.");
        }

        for (int i = 0; i < plan.Cells.Length; i++)
        {
            long expectedPts = plan.Cells[i].SourcePts!.Value;
            var cell = cells[i];
            var digest = review.ReviewedMasks[i];
            if (review.ReviewedSourcePts[i] != expectedPts ||
                digest.SourcePts != expectedPts ||
                cell.SourcePts != expectedPts ||
                cell.GapReason is not null ||
                string.IsNullOrWhiteSpace(cell.Path) ||
                string.IsNullOrWhiteSpace(cell.Sha256))
            {
                throw new InvalidDataException($"Incomplete or mismatched mask publication cell at index {i}.");
            }
            if (!File.Exists(cell.Path))
            {
                throw new InvalidDataException($"MaskChangedAfterReview: mask file '{cell.Path}' is missing.");
            }

            long actualLength = new FileInfo(cell.Path).Length;
            await using var stream = File.OpenRead(cell.Path);
            string actualHash = Convert.ToHexString(await SHA256.HashDataAsync(stream, ct).ConfigureAwait(false));
            if (actualLength != digest.ByteCount ||
                !string.Equals(actualHash, digest.TensorSha256, StringComparison.OrdinalIgnoreCase) ||
                !string.Equals(actualHash, cell.Sha256, StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidDataException(
                    $"MaskChangedAfterReview: mask tensor bytes or SHA-256 for source PTS {expectedPts} changed after operator review.");
            }
        }
    }
}
