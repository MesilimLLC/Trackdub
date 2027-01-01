using System.Collections.Immutable;
using System.Security.Cryptography;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Trackdub.Application.SemanticPrompts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.SemanticPrompts;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Sdk;

public sealed record MultiShotSeparationTarget(
    Guid ShotId,
    Guid TrackId,
    VisualInterval RequestedRange,
    long FramePts);

public sealed record MultiShotRegionalSeparationRequest(
    Guid RevisionId,
    Guid SpeakerId,
    ImmutableArray<MultiShotSeparationTarget> Targets,
    RegionalSeparationConditioning Conditioning = RegionalSeparationConditioning.CombinedWithGenericFallback,
    RegionalAudioTrimMode AudioTrim = RegionalAudioTrimMode.InwardContained,
    int MaximumAudioTrimMilliseconds = 20);

public sealed record MultiShotSegmentResult(
    Guid ShotId,
    Guid TrackId,
    RegionalSeparationResult Separation);

public sealed record MultiShotRegionalSeparationResult(
    string OutputDirectory,
    Guid RevisionId,
    Guid SpeakerId,
    ImmutableArray<MultiShotSegmentResult> Segments,
    string ReceiptSha256);

public sealed partial class TrackdubSession
{
    internal delegate Task<RegionalSeparationResult> MultiShotChildExecutor(
        RegionalSeparationRequest request,
        ProjectLock heldLock,
        RegionalSourceAudioFormat probedAudioFormat,
        IReadOnlyList<long> sourceFramePts,
        IProgress<StemSeparationProgress>? progress,
        CancellationToken cancellationToken);

    /// <summary>Validates all reviewed shot targets upfront, then separates each shot sequentially
    /// under one batch-owned project lock on its own effective inference clock. Returns ordered
    /// per-shot receipts; never merges child WAVs or invents cross-shot tracks.</summary>
    public Task<MultiShotRegionalSeparationResult> SeparateReviewedShotsAsync(
        MultiShotRegionalSeparationRequest request,
        IProgress<StemSeparationProgress>? progress = null,
        CancellationToken cancellationToken = default) =>
        SeparateReviewedShotsCoreAsync(request, childExecutor: null, progress, cancellationToken);

    internal async Task<MultiShotRegionalSeparationResult> SeparateReviewedShotsCoreAsync(
        MultiShotRegionalSeparationRequest request,
        MultiShotChildExecutor? childExecutor,
        IProgress<StemSeparationProgress>? progress,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ValidateMultiShotRequestShape(request);
        cancellationToken.ThrowIfCancellationRequested();

        using var batchLock = ProjectLock.Acquire(ProjectRootPath);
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
        await frameSession.CompleteAsync(cancellationToken).ConfigureAwait(false);

        var validation = MultiShotTargetValidator.Validate(
            revision, source, request.SpeakerId,
            request.Targets.Select(ToValidationTarget).ToArray(),
            timeline, audioFormat, request.AudioTrim, request.MaximumAudioTrimMilliseconds,
            requirePublishedMasks: true);
        if (!validation.IsValid)
        {
            throw new InvalidOperationException(
                "Multi-shot separation blocked before execution: " + string.Join(" | ", validation.Errors));
        }

        string runDir = Path.Join(ProjectRootPath, "artifacts", "multishot-separation", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(runDir);
        string receiptPath = Path.Join(runDir, "receipt.json");

        var segments = ImmutableArray.CreateBuilder<MultiShotSegmentResult>(validation.Targets.Length);
        var executor = childExecutor ?? ((req, held, fmt, pts, prog, ct) =>
            SeparateReviewedRegionCoreAsync(req, held, fmt, pts, prog, ct));

        Guid? activeShotId = null;
        try
        {
            for (int index = 0; index < validation.Targets.Length; index++)
            {
                var target = validation.Targets[index];
                activeShotId = target.ShotId;
                cancellationToken.ThrowIfCancellationRequested();
                await RevalidateSourceAndRevisionAsync(request.RevisionId, source, cancellationToken)
                    .ConfigureAwait(false);

                var effectiveRange = target.TrimPlan.EffectiveRange
                    ?? throw new InvalidOperationException($"Shot {target.ShotId:D} is missing an effective audio trim range.");
                var childRequest = new RegionalSeparationRequest(
                    RevisionId: request.RevisionId,
                    SpeakerId: request.SpeakerId,
                    TrackId: target.TrackId,
                    Region: effectiveRange,
                    FramePts: target.FramePts,
                    Conditioning: request.Conditioning,
                    AnchorEvidence: null,
                    SemanticAudioRange: effectiveRange,
                    ConditioningGrid: VisualFrameGridAnchor.InferenceRange,
                    AudioTrim: request.AudioTrim,
                    MaximumAudioTrimMilliseconds: request.MaximumAudioTrimMilliseconds,
                    RequestedSourceRange: target.RequestedRange);

                var childResult = await executor(childRequest, batchLock, audioFormat, timeline,
                    progress, cancellationToken).ConfigureAwait(false);
                segments.Add(new(target.ShotId, target.TrackId, childResult));
                await RevalidateSourceAndRevisionAsync(request.RevisionId, source, cancellationToken)
                    .ConfigureAwait(false);
                if (index + 1 < validation.Targets.Length)
                {
                    await WriteParentReceiptAtomicAsync(receiptPath, request, segments.ToArray(),
                        status: "InProgress", failedShotId: null, failureMessage: null, cancellationToken)
                        .ConfigureAwait(false);
                }
            }

            activeShotId = null;
            string receiptHash = await WriteParentReceiptAtomicAsync(receiptPath, request, segments.ToArray(),
                status: "Completed", failedShotId: null, failureMessage: null, cancellationToken).ConfigureAwait(false);
            return new(runDir, request.RevisionId, request.SpeakerId, segments.MoveToImmutable(), receiptHash);
        }
        catch (OperationCanceledException)
        {
            await TryWriteFailureReceiptAfterRevalidationAsync(receiptPath, request, source,
                segments.ToArray(), status: "Canceled", failedShotId: activeShotId,
                failureMessage: "Multi-shot separation was canceled.").ConfigureAwait(false);
            throw;
        }
        catch (Exception ex)
        {
            await TryWriteFailureReceiptAfterRevalidationAsync(receiptPath, request, source,
                segments.ToArray(), status: "Failed", failedShotId: activeShotId,
                failureMessage: ex.Message).ConfigureAwait(false);
            throw;
        }
    }

    private async Task TryWriteFailureReceiptAfterRevalidationAsync(
        string receiptPath,
        MultiShotRegionalSeparationRequest request,
        VisualSourceKey expectedSource,
        MultiShotSegmentResult[] completedSegments,
        string status,
        Guid? failedShotId,
        string failureMessage)
    {
        try
        {
            await RevalidateSourceAndRevisionAsync(request.RevisionId, expectedSource, CancellationToken.None)
                .ConfigureAwait(false);
            await WriteParentReceiptAtomicAsync(receiptPath, request, completedSegments,
                status, failedShotId, failureMessage, CancellationToken.None).ConfigureAwait(false);
        }
        catch (InvalidOperationException ex)
        {
            // Do not publish a parent receipt if source/map revalidation fails.
            System.Diagnostics.Trace.TraceWarning(
                $"Skipping multi-shot failure receipt after revalidation failed: {ex.Message}");
        }
    }

    private async Task RevalidateSourceAndRevisionAsync(
        Guid expectedRevisionId, VisualSourceKey expectedSource, CancellationToken ct)
    {
        var (_, _, current) = await ReadReviewedSourceAsync(expectedRevisionId, ct).ConfigureAwait(false);
        if (current.Id != expectedRevisionId || current.Map.Source != expectedSource)
        {
            throw new InvalidOperationException("Source media or reviewed visual map changed during multi-shot separation.");
        }
    }

    private static async Task<string> WriteParentReceiptAtomicAsync(
        string receiptPath,
        MultiShotRegionalSeparationRequest request,
        MultiShotSegmentResult[] completedSegments,
        string status,
        Guid? failedShotId,
        string? failureMessage,
        CancellationToken ct)
    {
        var payload = new
        {
            request.RevisionId,
            request.SpeakerId,
            request.Conditioning,
            request.AudioTrim,
            request.MaximumAudioTrimMilliseconds,
            Status = status,
            FailedShotId = failedShotId,
            FailureMessage = failureMessage,
            Segments = completedSegments.Select(seg => new
            {
                seg.ShotId,
                seg.TrackId,
                seg.Separation.OutputDirectory,
                seg.Separation.AudioTrim,
                InferenceGrid = new
                {
                    GridAnchor = seg.Separation.Request.ConditioningGrid.ToString(),
                    OriginPts = seg.Separation.Request.Region.Start,
                    MaskCount = seg.Separation.Masks.Length,
                    MaskRanges = seg.Separation.Masks.Select(m => m.Range).ToArray(),
                    MaskProvenance = seg.Separation.Masks.Select(m => m.ProducerVersion).ToArray(),
                },
                seg.Separation.PromptText,
                seg.Separation.SemanticTarget,
                seg.Separation.SemanticFallbackReasons,
                seg.Separation.ModelSha256,
                seg.Separation.Runtime,
                seg.Separation.RuntimeMetadata,
                seg.Separation.Input,
                seg.Separation.Target,
                seg.Separation.NativeResidual,
            }).ToArray(),
        };

        byte[] bytes = JsonSerializer.SerializeToUtf8Bytes(payload);
        string tempPath = receiptPath + "." + Guid.NewGuid().ToString("N") + ".tmp";
        await File.WriteAllBytesAsync(tempPath, bytes, ct).ConfigureAwait(false);
        try
        {
            File.Move(tempPath, receiptPath, overwrite: true);
        }
        catch
        {
            try
            {
                File.Delete(tempPath);
            }
            catch (IOException ex)
            {
                System.Diagnostics.Trace.TraceWarning(
                    $"Failed to remove temporary parent receipt '{tempPath}': {ex.Message}");
            }
            throw;
        }
        return Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();
    }

    private static void ValidateMultiShotRequestShape(MultiShotRegionalSeparationRequest request)
    {
        if (request.RevisionId == Guid.Empty || request.SpeakerId == Guid.Empty)
        {
            throw new ArgumentException("Multi-shot separation requires a valid revision ID and speaker ID.");
        }
        if (request.Targets.IsDefaultOrEmpty || request.Targets.Length > MultiShotTargetValidator.MaximumTargetCount)
        {
            throw new ArgumentException($"Multi-shot separation requires between 1 and {MultiShotTargetValidator.MaximumTargetCount} targets.");
        }
        if (!Enum.IsDefined(request.Conditioning) ||
            request.Conditioning == RegionalSeparationConditioning.CombinedWithAnchors)
        {
            throw new ArgumentException("Choose a supported multi-shot conditioning mode.");
        }
        if (!Enum.IsDefined(request.AudioTrim))
        {
            throw new ArgumentOutOfRangeException(nameof(request.AudioTrim));
        }
        if (request.MaximumAudioTrimMilliseconds is < 0 or > RegionalAudioTrim.MaxTrimMillisecondsLimit)
        {
            throw new ArgumentOutOfRangeException(nameof(request.MaximumAudioTrimMilliseconds));
        }

        var seenShots = new HashSet<Guid>();
        long? previousEnd = null;
        foreach (var target in request.Targets)
        {
            if (target is null || target.ShotId == Guid.Empty || target.TrackId == Guid.Empty ||
                target.RequestedRange.End <= target.RequestedRange.Start)
            {
                throw new ArgumentException("Each multi-shot target requires valid non-empty IDs and positive range.");
            }
            if (!seenShots.Add(target.ShotId))
            {
                throw new ArgumentException($"Duplicate shot ID {target.ShotId:D} in multi-shot request.");
            }
            if (previousEnd.HasValue && target.RequestedRange.Start < previousEnd.Value)
            {
                throw new ArgumentException("Multi-shot target ranges must be non-overlapping and ordered.");
            }
            previousEnd = target.RequestedRange.End;
        }
    }

    private static MultiShotValidationTarget ToValidationTarget(MultiShotSeparationTarget target) =>
        new(target.ShotId, target.TrackId, target.RequestedRange, target.FramePts);
}
