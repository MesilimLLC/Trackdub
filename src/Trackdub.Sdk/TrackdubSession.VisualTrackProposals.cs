using System.Collections.Immutable;
using System.Runtime.CompilerServices;
using Microsoft.Extensions.DependencyInjection;
using Trackdub.Application.Projects;
using Trackdub.Contracts;
using Trackdub.Application.VisualTracking;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Sdk;

public sealed record VisualTrackProposalRequest(
    Guid RevisionId, string ModelAlias, FaceTrackSamplingPolicy SamplingPolicy,
    ImmutableArray<Guid> ShotIds, bool Publish)
{
    public const int MaximumShotCount = 64;
}

public sealed partial class TrackdubSession
{
    /// <summary>Detects shot-local face-track proposals without establishing speaker identity.
    /// Real source PTS are enumerated once and all selected frames share one verified session.</summary>
    public async Task<VisualTrackProposalResult> ProposeVisualTracksAsync(
        VisualTrackProposalRequest request, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentException.ThrowIfNullOrWhiteSpace(request.ModelAlias);
        ArgumentNullException.ThrowIfNull(request.SamplingPolicy);
        if (request.RevisionId == Guid.Empty ||
            (!request.ShotIds.IsDefaultOrEmpty && request.ShotIds.Length > VisualTrackProposalRequest.MaximumShotCount))
        {
            throw new ArgumentException("Select a map revision and a bounded set of shots.");
        }
        request.SamplingPolicy.Validate();
        cancellationToken.ThrowIfCancellationRequested();

        var settings = Services.GetService<IStudioSettingsService>();
        if (settings is not null)
        {
            var loaded = await settings.LoadAsync(cancellationToken).ConfigureAwait(false);
            if (loaded.RequirePreferredExecutionProviders &&
                ((loaded.PreferredExecutionProvider is { } preferred && preferred != ExecutionProviderKind.Cpu) ||
                 loaded.HardwareOverrides?.Values.Any(provider => provider != ExecutionProviderKind.Cpu) == true))
            {
                throw new NotSupportedException("Face-track proposals are CPU-only and cannot honor a required non-CPU provider.");
            }
        }

        using var projectLock = ProjectLock.Acquire(ProjectRootPath);
        var (_, media, revision) = await ReadReviewedSourceAsync(request.RevisionId, cancellationToken)
            .ConfigureAwait(false);
        var source = revision.Map.Source;
        revision.Map.Validate();
        var selectedShots = SelectProposalShots(revision.Map, request.ShotIds);
        if (selectedShots.Length > VisualTrackProposalRequest.MaximumShotCount)
        {
            throw new InvalidOperationException("Too many shots for one bounded proposal run.");
        }

        var decoder = Services.GetRequiredService<IExactSourceFrameDecoder>();
        var detector = Services.GetRequiredService<ISourceFaceCandidateDetector>();
        await using var session = await decoder.OpenSessionAsync(
            media.SourceFilePath, source, cancellationToken).ConfigureAwait(false);
        IReadOnlyList<long> timeline = await session.EnumerateFramePtsAsync(cancellationToken).ConfigureAwait(false);
        string timelineHash = VisualFrameGridPlan.HashOriginalPts(source, timeline);
        var plans = selectedShots.Select(shot => BuildSamplingPlan(
            source, shot, timeline, request.SamplingPolicy)).ToImmutableArray();
        long[] union = plans.SelectMany(plan => plan.RealPts).OrderBy(pts => pts).ToArray();
        if (union.Length != union.Distinct().Count())
        {
            throw new InvalidDataException("Shot sampling reused a source frame across shots.");
        }
        if (union.Length == 0)
        {
            throw new InvalidDataException("No real source frames are available for the requested shots.");
        }

        var cursor = new FrameCursor(DecodeFrameBatches(session, source, union, cancellationToken)
            .GetAsyncEnumerator(cancellationToken));
        var shotCandidates = new List<(ShotSamplingPlan Plan, SourceFaceCandidates? Candidates)>();
        try
        {
            foreach (var plan in plans)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (plan.RealPts.Count == 0)
                {
                    shotCandidates.Add((plan, null));
                    continue;
                }
                var reader = new ShotFrameReader(cursor, plan.RealPts);
                var candidates = await detector.DetectAsync(source, reader, request.ModelAlias,
                    cancellationToken).ConfigureAwait(false);
                if (reader.Consumed != plan.RealPts.Count || candidates.Source != source)
                {
                    throw new InvalidDataException("Detector did not consume the exact shot frame sequence.");
                }
                shotCandidates.Add((plan, candidates));
            }
            if (await cursor.MoveNextAsync(cancellationToken).ConfigureAwait(false))
            {
                throw new InvalidDataException("Decoder returned frames outside the requested shot sampling.");
            }
        }
        finally
        {
            await cursor.DisposeAsync().ConfigureAwait(false);
        }

        var template = shotCandidates.Select(item => item.Candidates)
            .FirstOrDefault(candidates => candidates is not null)
            ?? throw new InvalidDataException("No real source frames were detected for the requested shots.");
        var proposalShots = ImmutableArray.CreateBuilder<VisualTrackProposalShot>(shotCandidates.Count);
        foreach (var (plan, detected) in shotCandidates)
        {
            var candidates = detected ?? new SourceFaceCandidates(source, template.ProviderVersion,
                MergeFrames(plan, null), template.DetectorModelId, template.DetectorRevision,
                template.DetectorGraphSha256, template.DetectorRecipeVersion);
            if (detected is not null)
            {
                candidates = candidates with { Frames = MergeFrames(plan, candidates) };
            }
            proposalShots.Add(new(plan.Shot, timelineHash, candidates));
        }

        await session.CompleteAsync(cancellationToken).ConfigureAwait(false);
        var service = Services.GetRequiredService<VisualTrackProposalService>();
        return await service.ProposeAsync(new(source, revision.Id, request.SamplingPolicy,
            proposalShots.ToImmutable(), request.Publish), cancellationToken).ConfigureAwait(false);
    }

    internal static IReadOnlyList<long[]> BatchFrameRequests(
        VisualSourceKey source, IReadOnlyList<long> framePts)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(framePts);
        if (framePts.Count == 0)
        {
            return [];
        }

        int maximum = ExactSourceFrameLimits.MaxFramesFor(source);
        var batches = new List<long[]>((framePts.Count + maximum - 1) / maximum);
        for (int start = 0; start < framePts.Count; start += maximum)
        {
            int count = Math.Min(maximum, framePts.Count - start);
            var batch = new long[count];
            for (int index = 0; index < count; index++)
            {
                batch[index] = framePts[start + index];
            }
            batches.Add(batch);
        }
        return batches;
    }

    internal static ImmutableArray<VisualShot> SelectProposalShots(
        VisualMap map, ImmutableArray<Guid> requested)
    {
        if (requested.IsDefaultOrEmpty)
        {
            return map.Shots.OrderBy(shot => shot.Range.Start).ToImmutableArray();
        }
        if (requested.Distinct().Count() != requested.Length)
        {
            throw new ArgumentException("Shot IDs must be unique.");
        }
        var shots = requested.Select(id => map.Shots.SingleOrDefault(shot => shot.Id == id)
            ?? throw new ArgumentException("A requested shot is unavailable in the visual map."))
            .OrderBy(shot => shot.Range.Start).ToImmutableArray();
        return shots;
    }

    internal static ShotSamplingPlan BuildSamplingPlan(VisualSourceKey source, VisualShot shot,
        IReadOnlyList<long> timeline, FaceTrackSamplingPolicy policy)
    {
        var cells = VisualFrameGridPlan.CalculateShotLocalCells(source, shot, shot.Range, policy.SampleFps);
        if (cells.Count > policy.MaximumFramesPerShot)
        {
            throw new InvalidDataException("Shot sampling exceeds the configured per-shot frame bound.");
        }
        var selected = new long?[cells.Count];
        var realPts = ImmutableArray.CreateBuilder<long>();
        int cursor = 0;
        long? lastSelected = null;
        for (int index = 0; index < cells.Count; index++)
        {
            var cell = cells[index];
            while (cursor < timeline.Count && timeline[cursor] < cell.TargetRange.Start)
            {
                cursor++;
            }
            long? best = null;
            Int128 bestDistance = default;
            int scan = cursor;
            Int128 midpointTwice = (Int128)cell.TargetRange.Start + cell.TargetRange.End;
            for (; scan < timeline.Count && timeline[scan] < cell.TargetRange.End; scan++)
            {
                long candidate = timeline[scan];
                if (lastSelected.HasValue && candidate <= lastSelected.Value)
                {
                    continue;
                }
                Int128 distance = Int128.Abs(((Int128)candidate * 2) - midpointTwice);
                if (best is null || distance < bestDistance ||
                    (distance == bestDistance && candidate < best.Value))
                {
                    best = candidate;
                    bestDistance = distance;
                }
            }
            cursor = scan;
            selected[index] = best;
            if (best is long pts)
            {
                realPts.Add(pts);
                lastSelected = pts;
            }
        }
        return new(shot, cells, selected, realPts.ToImmutable());
    }

    internal static ImmutableArray<VisualFaceFrame> MergeFrames(
        ShotSamplingPlan plan, SourceFaceCandidates? detected)
    {
        var byPts = detected?.Frames.ToDictionary(frame => frame.Pts);
        if (detected is not null && (detected.Frames.Length != plan.RealPts.Count ||
            plan.RealPts.Any(pts => !byPts!.ContainsKey(pts))))
        {
            throw new InvalidDataException("Detector output does not match the shot's real source PTS.");
        }
        var frames = ImmutableArray.CreateBuilder<VisualFaceFrame>(plan.Cells.Count);
        int realIndex = 0;
        for (int index = 0; index < plan.Cells.Count; index++)
        {
            if (plan.Selected[index] is long pts)
            {
                var frame = byPts![pts];
                if (frame.IsSourceGap)
                {
                    throw new InvalidDataException("Detector cannot return a source-gap marker for a real frame.");
                }
                frames.Add(frame);
                realIndex++;
            }
            else
            {
                frames.Add(new(plan.Cells[index].TargetRange.Start, [], IsSourceGap: true));
            }
        }
        if (realIndex != plan.RealPts.Count)
        {
            throw new InvalidDataException("Merged shot frames do not cover the sampling cells.");
        }
        return frames.ToImmutable();
    }

    internal sealed record ShotSamplingPlan(VisualShot Shot,
        IReadOnlyList<VisualFrameGridCell> Cells, long?[] Selected, IReadOnlyList<long> RealPts);

    private static async IAsyncEnumerable<SourceRgbaFrame> DecodeFrameBatches(
        IExactSourceFrameSession session, VisualSourceKey source, IReadOnlyList<long> framePts,
        [EnumeratorCancellation] CancellationToken cancellationToken)
    {
        foreach (long[] batch in BatchFrameRequests(source, framePts))
        {
            // Each decoder enumeration holds the session gate; dispose it before
            // requesting the next bounded batch from the same verified session.
            await using var frames = session.DecodeFramesAsync(batch, cancellationToken)
                .GetAsyncEnumerator(cancellationToken);
            while (await frames.MoveNextAsync().ConfigureAwait(false))
            {
                yield return frames.Current;
            }
        }
    }

    private sealed class FrameCursor(IAsyncEnumerator<SourceRgbaFrame> inner)
    {
        public SourceRgbaFrame Current => inner.Current;

        public async ValueTask<bool> MoveNextAsync(CancellationToken cancellationToken)
        {
            cancellationToken.ThrowIfCancellationRequested();
            return await inner.MoveNextAsync().ConfigureAwait(false);
        }

        public ValueTask DisposeAsync() => inner.DisposeAsync();
    }

    private sealed class ShotFrameReader(FrameCursor cursor, IReadOnlyList<long> expected)
        : IAsyncEnumerable<SourceRgbaFrame>
    {
        public int Consumed { get; private set; }

        public async IAsyncEnumerator<SourceRgbaFrame> GetAsyncEnumerator(
            CancellationToken cancellationToken = default)
        {
            foreach (long pts in expected)
            {
                if (!await cursor.MoveNextAsync(cancellationToken).ConfigureAwait(false) ||
                    cursor.Current.Pts != pts)
                {
                    throw new InvalidDataException("Decoder did not return the requested real source PTS.");
                }
                yield return cursor.Current;
                // Count only after the consumer resumes past the yielded frame.
                // A detector that stops early leaves the count short and is rejected.
                Consumed++;
            }
        }
    }
}
