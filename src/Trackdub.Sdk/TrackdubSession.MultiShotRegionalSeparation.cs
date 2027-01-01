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

        for (int index = 0; index < validation.Targets.Length; index++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            var target = validation.Targets[index];
            await RevalidateSourceAndRevisionAsync(request.RevisionId, source, cancellationToken)
                .ConfigureAwait(false);

            var childRequest = new RegionalSeparationRequest(
                RevisionId: request.RevisionId,
                SpeakerId: request.SpeakerId,
                TrackId: target.TrackId,
                Region: target.TrimPlan.EffectiveRange!.Value,
                FramePts: target.FramePts,
                Conditioning: request.Conditioning,
                AnchorEvidence: null,
                SemanticAudioRange: target.TrimPlan.EffectiveRange.Value,
                ConditioningGrid: VisualFrameGridAnchor.InferenceRange,
                AudioTrim: request.AudioTrim,
                MaximumAudioTrimMilliseconds: request.MaximumAudioTrimMilliseconds,
                RequestedSourceRange: target.RequestedRange);

            try
            {
                var childResult = await executor(childRequest, batchLock, audioFormat, timeline,
                    progress, cancellationToken).ConfigureAwait(false);
                segments.Add(new(target.ShotId, target.TrackId, childResult));
                await RevalidateSourceAndRevisionAsync(request.RevisionId, source, cancellationToken)
                    .ConfigureAwait(false);
                await WriteParentReceiptAtomicAsync(receiptPath, request, segments.ToArray(),
                    failedShotId: null, failureMessage: null, cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                await WriteParentReceiptAtomicAsync(receiptPath, request, segments.ToArray(),
                    failedShotId: target.ShotId, failureMessage: ex.Message, CancellationToken.None)
                    .ConfigureAwait(false);
                throw;
            }
        }

        string receiptHash = await WriteParentReceiptAtomicAsync(receiptPath, request, segments.ToArray(),
            failedShotId: null, failureMessage: null, cancellationToken).ConfigureAwait(false);
        return new(runDir, request.RevisionId, request.SpeakerId, segments.MoveToImmutable(), receiptHash);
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
            Status = failedShotId.HasValue ? "Failed" : "Completed",
            FailedShotId = failedShotId,
            FailureMessage = failureMessage,
            Segments = completedSegments.Select(seg => new
            {
                seg.ShotId,
                seg.TrackId,
                seg.Separation.OutputDirectory,
                seg.Separation.AudioTrim,
                seg.Separation.PromptText,
                seg.Separation.SemanticTarget,
                seg.Separation.SemanticFallbackReasons,
                seg.Separation.ModelSha256,
                seg.Separation.Runtime,
                seg.Separation.Input,
                seg.Separation.Target,
                seg.Separation.NativeResidual,
            }).ToArray(),
        };

        byte[] bytes = JsonSerializer.SerializeToUtf8Bytes(payload);
        string tempPath = receiptPath + "." + Guid.NewGuid().ToString("N") + ".tmp";
        await File.WriteAllBytesAsync(tempPath, bytes, ct).ConfigureAwait(false);
        File.Move(tempPath, receiptPath, overwrite: true);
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
    }

    private static MultiShotValidationTarget ToValidationTarget(MultiShotSeparationTarget target) =>
        new(target.ShotId, target.TrackId, target.RequestedRange, target.FramePts);
}
