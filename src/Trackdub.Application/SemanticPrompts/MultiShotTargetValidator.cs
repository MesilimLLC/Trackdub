using System.Collections.Immutable;
using System.Globalization;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Application.SemanticPrompts;

public sealed record MultiShotValidationTarget(
    Guid ShotId,
    Guid TrackId,
    VisualInterval RequestedRange,
    long FramePts);

public static class MultiShotMaskStatus
{
    public const string Ready = "Ready";
    public const string NeedsGeneration = "NeedsGeneration";
    public const string Blocked = "Blocked";
}

public sealed record MultiShotValidatedTarget(
    Guid ShotId,
    Guid TrackId,
    VisualInterval RequestedRange,
    long FramePts,
    RegionalAudioTrimPlan TrimPlan,
    VisualFrameGridPlan? InferencePlan,
    string MaskStatus,
    string? BlockedReason);

public sealed record MultiShotValidationResult(
    ImmutableArray<MultiShotValidatedTarget> Targets,
    ImmutableArray<string> Errors)
{
    public bool IsValid => Errors.IsDefaultOrEmpty;
}

/// <summary>Validates all multi-shot targets upfront before any semantic model or separation runs.
/// Never chooses a different track, larger face, or neighboring shot.</summary>
public static class MultiShotTargetValidator
{
    public const int MaximumTargetCount = 64;

    public static MultiShotValidationResult Validate(
        VisualMapRevision revision,
        VisualSourceKey expectedSource,
        Guid speakerId,
        IReadOnlyList<MultiShotValidationTarget> targets,
        IReadOnlyList<long> sourceTimeline,
        RegionalSourceAudioFormat audioFormat,
        RegionalAudioTrimMode audioTrimMode,
        int maximumAudioTrimMilliseconds,
        bool requirePublishedMasks)
    {
        ArgumentNullException.ThrowIfNull(revision);
        ArgumentNullException.ThrowIfNull(expectedSource);
        ArgumentNullException.ThrowIfNull(targets);
        ArgumentNullException.ThrowIfNull(sourceTimeline);
        ArgumentNullException.ThrowIfNull(audioFormat);

        revision.Map.Validate();
        var map = revision.Map;
        var errors = ImmutableArray.CreateBuilder<string>();
        var results = ImmutableArray.CreateBuilder<MultiShotValidatedTarget>(targets.Count);

        if (speakerId == Guid.Empty)
        {
            errors.Add("Target speaker ID must be non-empty.");
            return new([], errors.ToImmutable());
        }
        if (map.Source != expectedSource)
        {
            errors.Add("Reviewed visual map source does not match the expected project source.");
            return new([], errors.ToImmutable());
        }
        if (targets.Count == 0 || targets.Count > MaximumTargetCount)
        {
            errors.Add($"Multi-shot target count must be between 1 and {MaximumTargetCount}.");
            return new([], errors.ToImmutable());
        }

        var seenShots = new HashSet<Guid>();
        long? previousEnd = null;
        var profile = VisualConditioningFrameProfile.ForKind(VisualConditioningKind.SegmentationMasks);
        long maxSkewPts = expectedSource.TimeBaseDenominator /
            checked(2L * expectedSource.TimeBaseNumerator * profile.Rate);

        foreach (var target in targets)
        {
            if (target is null)
            {
                errors.Add("Multi-shot target entry cannot be null.");
                continue;
            }

            var trimPlan = RegionalAudioTrim.Plan(expectedSource, target.RequestedRange, audioFormat,
                audioTrimMode, maximumAudioTrimMilliseconds);

            string? blockReason = null;
            if (!seenShots.Add(target.ShotId))
            {
                blockReason = $"Duplicate shot ID {target.ShotId:D} in multi-shot request.";
            }
            else if (previousEnd.HasValue && target.RequestedRange.Start < previousEnd.Value)
            {
                blockReason = "Multi-shot target ranges must be non-overlapping and ordered by start PTS.";
            }
            previousEnd = previousEnd.HasValue
                ? Math.Max(previousEnd.Value, target.RequestedRange.End)
                : target.RequestedRange.End;

            VisualShot? shot = map.Shots.SingleOrDefault(s => s.Id == target.ShotId);
            if (blockReason is null && shot is null)
            {
                blockReason = $"Shot {target.ShotId:D} is not present in the reviewed visual map.";
            }
            else if (blockReason is null && !shot!.Range.Contains(target.RequestedRange))
            {
                blockReason = $"Requested range for shot {target.ShotId:D} lies outside the reviewed shot.";
            }

            VisualTrack? track = map.Tracks.SingleOrDefault(t => t.Id == target.TrackId);
            if (blockReason is null && (track is null || track.ShotId != target.ShotId))
            {
                blockReason = $"Track {target.TrackId:D} does not exist on shot {target.ShotId:D}.";
            }

            if (blockReason is null && trimPlan.IsBlocked)
            {
                blockReason = trimPlan.BlockedReason ?? "Audio trim plan is blocked.";
            }

            VisualInterval effectiveRange = trimPlan.EffectiveRange ?? target.RequestedRange;
            if (blockReason is null)
            {
                var reviewed = VisualConditioningResolver.SelectReviewedTarget(
                    revision, expectedSource, speakerId, effectiveRange);
                if (reviewed.Status != VisualConditioningSelectionStatus.EvidenceSelected ||
                    reviewed.TrackId != target.TrackId)
                {
                    blockReason = $"Reviewed speaker binding or activity is unavailable for track {target.TrackId:D}: {reviewed.Status}.";
                }
            }

            if (blockReason is null &&
                (target.FramePts < effectiveRange.Start || target.FramePts >= effectiveRange.End ||
                 !track!.Observations.Any(obs => obs.Pts == target.FramePts) ||
                 !sourceTimeline.Contains(target.FramePts)))
            {
                blockReason = $"Frame PTS {target.FramePts} is not an exact observation on track {target.TrackId:D} inside the effective range and decoded source timeline.";
            }

            if (blockReason is null &&
                ((((Int128)effectiveRange.Start * expectedSource.TimeBaseNumerator * 16000) % expectedSource.TimeBaseDenominator) != 0 ||
                 (((Int128)effectiveRange.End * expectedSource.TimeBaseNumerator * 16000) % expectedSource.TimeBaseDenominator) != 0))
            {
                blockReason = "Effective range does not land on exact 16 kHz semantic decoder sample boundaries.";
            }

            VisualFrameGridPlan? inferencePlan = null;
            if (blockReason is null)
            {
                try
                {
                    inferencePlan = VisualFrameGridPlan.BuildInference(
                        expectedSource, shot!, effectiveRange, profile.Rate, maxSkewPts, sourceTimeline);
                    if (inferencePlan.Cells.Any(cell => !cell.SourcePts.HasValue))
                    {
                        blockReason = $"Inference grid for shot {target.ShotId:D} has a missing real source frame (NoSourceFrame).";
                        inferencePlan = null;
                    }
                    else if ((Int128)inferencePlan.Cells.Length * profile.Bytes > VisualConditioningFrameProfile.MaxStagedBytes)
                    {
                        blockReason = $"Inference grid for shot {target.ShotId:D} exceeds the maximum staged conditioning size limit.";
                        inferencePlan = null;
                    }
                }
                catch (Exception ex) when (ex is ArgumentException or InvalidDataException or NotSupportedException)
                {
                    blockReason = ex.Message;
                    inferencePlan = null;
                }
            }

            if (blockReason is not null)
            {
                results.Add(new(target.ShotId, target.TrackId, target.RequestedRange, target.FramePts,
                    trimPlan, null, MultiShotMaskStatus.Blocked, blockReason));
                errors.Add(blockReason);
                continue;
            }

            bool masksMatch = HasMatchingInferenceMasks(revision, expectedSource, speakerId,
                target.TrackId, effectiveRange, inferencePlan!, profile);

            if (masksMatch)
            {
                results.Add(new(target.ShotId, target.TrackId, target.RequestedRange, target.FramePts,
                    trimPlan, inferencePlan, MultiShotMaskStatus.Ready, null));
            }
            else
            {
                string needsReason = $"Inference masks for shot {target.ShotId:D} are missing, stale, or published for a different grid origin (NeedsGeneration).";
                results.Add(new(target.ShotId, target.TrackId, target.RequestedRange, target.FramePts,
                    trimPlan, inferencePlan, MultiShotMaskStatus.NeedsGeneration, needsReason));
                if (requirePublishedMasks)
                {
                    errors.Add(needsReason);
                }
            }
        }

        return new(results.MoveToImmutable(), errors.ToImmutable());
    }

    private static bool HasMatchingInferenceMasks(
        VisualMapRevision revision,
        VisualSourceKey expectedSource,
        Guid speakerId,
        Guid trackId,
        VisualInterval effectiveRange,
        VisualFrameGridPlan inferencePlan,
        VisualConditioningFrameProfile profile)
    {
        var selection = VisualConditioningResolver.SelectVisual(
            revision, expectedSource, speakerId, effectiveRange, VisualConditioningKind.SegmentationMasks);
        if (selection.Status != VisualConditioningSelectionStatus.EvidenceSelected ||
            selection.TrackId != trackId ||
            selection.Artifacts.Length != inferencePlan.Cells.Length)
        {
            return false;
        }

        for (int index = 0; index < inferencePlan.Cells.Length; index++)
        {
            var cell = inferencePlan.Cells[index];
            var artifact = selection.Artifacts[index];
            if (!cell.SourcePts.HasValue || !cell.TimestampSeconds.HasValue ||
                artifact.TrackId != trackId ||
                artifact.Range != cell.TargetRange ||
                artifact.ByteCount != profile.Bytes ||
                artifact.Recipe != profile.Recipe ||
                artifact.ModelSha256 is not { Length: 64 } modelHash ||
                !modelHash.All(char.IsAsciiHexDigit) ||
                !VisualFrameGridPlan.TryParseInferenceProvenance(
                    artifact.ProducerVersion, out string ptsSha256, out long pts, out double ts) ||
                !string.Equals(ptsSha256, inferencePlan.OriginalPtsSha256, StringComparison.OrdinalIgnoreCase) ||
                pts != cell.SourcePts.Value ||
                Math.Abs(ts - cell.TimestampSeconds.Value) > 1e-9d)
            {
                return false;
            }
        }
        return true;
    }
}
