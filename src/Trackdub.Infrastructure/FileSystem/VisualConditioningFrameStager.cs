using Trackdub.Contracts.Pipeline;
using System.Collections.Immutable;
using System.Globalization;
using System.Security.Cryptography;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Infrastructure.FileSystem;

public sealed class VisualConditioningFrameStager(
    IVisualMapRepository maps, IVisualConditioningArtifactStore artifacts) : IVisualConditioningFrameStager
{
    public const string MouthRecipe = VisualConditioningFrameProfile.MouthRecipe;
    public const string SamTvRecipe = VisualConditioningFrameProfile.SamTvRecipe;
    private const long MaxStagedBytes = VisualConditioningFrameProfile.MaxStagedBytes;

    public async Task<IVisualConditioningFrameLease> StageAsync(
        VisualConditioningStagingRequest request, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        cancellationToken.ThrowIfCancellationRequested();
        var source = request.Source;
        var revision = await maps.ReadAsync(source.ProjectId, source.MediaAssetId, request.RevisionId, cancellationToken)
            .ConfigureAwait(false) ?? throw new InvalidOperationException("Visual map revision is unavailable.");
        await EnsureCurrentAsync(request, cancellationToken).ConfigureAwait(false);
        var selection = VisualConditioningResolver.SelectVisual(revision, source, request.SpeakerId,
            request.Range, request.Kind);
        if (selection.Status != VisualConditioningSelectionStatus.EvidenceSelected)
        {
            throw new InvalidOperationException($"Visual conditioning unavailable: {selection.Status}.");
        }

        var profile = VisualConditioningFrameProfile.ForKind(request.Kind);
        if (request.RegionAudioOriginPts != request.Range.Start ||
            !Enum.IsDefined(request.GridAnchor) || request.Range.End <= request.Range.Start)
        {
            throw new InvalidOperationException("Conditioning requires an exact region origin and supported frame grid.");
        }

        var track = revision.Map.Tracks.Single(t => t.Id == selection.TrackId!.Value);
        var shot = revision.Map.Shots.Single(s => s.Id == track.ShotId);
        if (!shot.Range.Contains(request.Range))
        {
            throw new InvalidOperationException("Conditioning range must stay inside the selected track's shot.");
        }

        string extension = request.Kind == VisualConditioningKind.MouthFrames ? ".u8" : ".f32";
        IReadOnlyList<ExpectedStagedCell> expected;
        if (request.GridAnchor == VisualFrameGridAnchor.SourceOrigin)
        {
            expected = SourceOriginCells(source, request.Range, profile.Rate);
        }
        else if (request.GridAnchor == VisualFrameGridAnchor.ShotStart)
        {
            expected = ShotLocalCells(source, shot, request.Range, profile.Rate);
        }
        else
        {
            if (request.InferenceRange != request.Range)
            {
                throw new InvalidOperationException("Inference staging requires the effective inference range.");
            }
            expected = InferenceCells(source, shot, request.Range, profile.Rate, request.SourceFramePts);
        }

        if (expected.Count != selection.Artifacts.Length ||
            (Int128)expected.Count * profile.Bytes > MaxStagedBytes)
        {
            throw new InvalidOperationException("Conditioning frame coverage or staging size is unsupported.");
        }
        var sourcePts = new long[expected.Count];
        for (int index = 0; index < expected.Count; index++)
        {
            var artifact = selection.Artifacts[index];
            if (artifact.TrackId != track.Id || artifact.Range != expected[index].Range ||
                artifact.ByteCount != profile.Bytes || artifact.Recipe != profile.Recipe)
            {
                throw new InvalidDataException("Conditioning frame time, recipe, source provenance or byte count is incompatible.");
            }
            sourcePts[index] = ResolveSourcePts(request.GridAnchor, request.Range, expected[index], artifact.ProducerVersion);
        }

        string directory = Directory.CreateTempSubdirectory("trackdub-conditioning-").FullName;
        try
        {
            var staged = ImmutableArray.CreateBuilder<StagedVisualConditioningFrame>(expected.Count);
            byte[] buffer = new byte[profile.Bytes];
            for (int index = 0; index < expected.Count; index++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var artifact = selection.Artifacts[index];
                await using var read = await artifacts.OpenVerifiedAsync(artifact, cancellationToken).ConfigureAwait(false);
                await read.ReadExactlyAsync(buffer, cancellationToken).ConfigureAwait(false);
                if (read.ReadByte() != -1 || !string.Equals(Convert.ToHexString(SHA256.HashData(buffer)),
                    artifact.Sha256, StringComparison.OrdinalIgnoreCase))
                {
                    throw new InvalidDataException("Conditioning source changed while staging.");
                }
                profile.ValidateBytes(buffer);
                string path = Path.Join(directory, $"{index:D7}{extension}");
                await File.WriteAllBytesAsync(path, buffer, cancellationToken).ConfigureAwait(false);
                var cell = expected[index];
                staged.Add(new(sourcePts[index], cell.TimestampSeconds, path, artifact.Sha256));
            }

            await EnsureCurrentAsync(request, cancellationToken).ConfigureAwait(false);
            return new Lease(directory, revision.Id, selection.SpeakerId, selection.TrackId!.Value, request.Kind,
                staged.MoveToImmutable(), token => EnsureCurrentAsync(request, token));
        }
        catch
        {
            Cleanup(directory);
            throw;
        }
    }

    private static long ResolveSourcePts(VisualFrameGridAnchor anchor, VisualInterval range,
        ExpectedStagedCell cell, string producerVersion)
    {
        if (anchor == VisualFrameGridAnchor.SourceOrigin)
        {
            return cell.SourcePts;
        }
        if (!TryReadFramePts(producerVersion, out long published))
        {
            throw new InvalidDataException("Conditioning frame source provenance is incompatible with the staged grid.");
        }
        bool valid = anchor == VisualFrameGridAnchor.InferenceRange
            ? published == cell.SourcePts
            : published >= range.Start && published < range.End;
        if (!valid)
        {
            throw new InvalidDataException("Conditioning frame source provenance is incompatible with the staged grid.");
        }
        return published;
    }

    private static bool TryReadFramePts(string producerVersion, out long sourcePts)
    {
        const string marker = ";frame-pts=";
        sourcePts = default;
        int start = producerVersion.LastIndexOf(marker, StringComparison.Ordinal);
        if (start < 0)
        {
            return false;
        }
        start += marker.Length;
        int end = producerVersion.IndexOf(';', start);
        ReadOnlySpan<char> value = end < 0
            ? producerVersion.AsSpan(start)
            : producerVersion.AsSpan(start, end - start);
        return long.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out sourcePts);
    }

    private static IReadOnlyList<ExpectedStagedCell> SourceOriginCells(
        VisualSourceKey source, VisualInterval range, int frameRate)
    {
        long divisor = (long)source.TimeBaseNumerator * frameRate;
        if (divisor <= 0 || source.TimeBaseDenominator % divisor != 0)
        {
            throw new InvalidOperationException("Conditioning requires an exact source-aligned frame grid and region origin.");
        }
        long step = source.TimeBaseDenominator / divisor;
        long duration = range.End - range.Start;
        if (step <= 0 || ((Int128)range.Start - source.OriginPts) % step != 0 || duration % step != 0)
        {
            throw new InvalidOperationException("Conditioning requires an exact source-aligned frame grid and region origin.");
        }

        long count = duration / step;
        if (count <= 0 || count > 10000)
        {
            throw new InvalidOperationException("Conditioning frame coverage is unsupported.");
        }
        var cells = ImmutableArray.CreateBuilder<ExpectedStagedCell>(checked((int)count));
        for (long index = 0; index < count; index++)
        {
            long pts = checked(range.Start + (index * step));
            cells.Add(new(new(pts, checked(pts + step)), pts, index / (double)frameRate, false));
        }
        return cells.MoveToImmutable();
    }

    private static IReadOnlyList<ExpectedStagedCell> ShotLocalCells(
        VisualSourceKey source, VisualShot shot, VisualInterval range, int frameRate)
    {
        var geometry = VisualFrameGridPlan.CalculateShotLocalCells(source, shot, range, frameRate);
        var cells = ImmutableArray.CreateBuilder<ExpectedStagedCell>(geometry.Count);
        foreach (var cell in geometry)
        {
            double timestamp = (double)(cell.TargetRange.Start - range.Start) * source.TimeBaseNumerator /
                source.TimeBaseDenominator;
            cells.Add(new(cell.TargetRange, cell.TargetRange.Start, timestamp, cell.IsPartialEdge));
        }
        return cells.MoveToImmutable();
    }

    private static IReadOnlyList<ExpectedStagedCell> InferenceCells(
        VisualSourceKey source, VisualShot shot, VisualInterval effectiveRange, int frameRate,
        ImmutableArray<long> sourceFramePts)
    {
        if (sourceFramePts.IsDefaultOrEmpty)
        {
            throw new InvalidDataException("Inference conditioning requires the enumerated source timeline.");
        }
        long? previousPts = null;
        foreach (long pts in sourceFramePts)
        {
            if ((previousPts.HasValue && pts <= previousPts.Value) || pts < source.OriginPts ||
                (Int128)pts - source.OriginPts >= source.DurationPts)
            {
                throw new InvalidDataException("Source frame PTS must be strictly ordered and inside the source.");
            }
            previousPts = pts;
        }

        var geometry = VisualFrameGridPlan.CalculateInferenceCells(source, shot, effectiveRange, frameRate);
        var cells = ImmutableArray.CreateBuilder<ExpectedStagedCell>(geometry.Count);
        int cursor = 0;
        long? lastSelected = null;
        for (int index = 0; index < geometry.Count; index++)
        {
            var cell = geometry[index];
            while (cursor < sourceFramePts.Length && sourceFramePts[cursor] < cell.TargetRange.Start)
            {
                cursor++;
            }

            long? best = null;
            Int128 bestDistance = default;
            int scan = cursor;
            Int128 midpointTwice = (Int128)cell.TargetRange.Start + cell.TargetRange.End;
            for (; scan < sourceFramePts.Length && sourceFramePts[scan] < cell.TargetRange.End; scan++)
            {
                long candidate = sourceFramePts[scan];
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
            if (best is not long selected)
            {
                throw new InvalidDataException("Inference conditioning contains an explicit source-frame gap.");
            }
            lastSelected = selected;
            cells.Add(new(cell.TargetRange, selected, index / (double)frameRate, cell.IsPartialEdge));
        }
        return cells.MoveToImmutable();
    }

    private async Task EnsureCurrentAsync(VisualConditioningStagingRequest request, CancellationToken cancellationToken)
    {
        if (await maps.GetCurrentIdAsync(request.Source.ProjectId, request.Source.MediaAssetId, cancellationToken)
            .ConfigureAwait(false) != request.RevisionId)
        {
            throw new InvalidOperationException("Visual map changed. Reload target evidence before staging.");
        }
    }

    private static void Cleanup(string directory)
    {
        // Only a randomly named directory created by this stage is passed here.
        try
        {
            Directory.Delete(directory, recursive: true);
        }
        catch (IOException ex)
        {
            System.Diagnostics.Trace.TraceWarning($"Failed to delete staged visual conditioning directory '{directory}': {ex.Message}");
        }
        catch (UnauthorizedAccessException ex)
        {
            System.Diagnostics.Trace.TraceWarning($"Access denied deleting staged visual conditioning directory '{directory}': {ex.Message}");
        }
    }

    private sealed record ExpectedStagedCell(
        VisualInterval Range, long SourcePts, double TimestampSeconds, bool IsPartialEdge);

    private sealed class Lease(string directory, Guid revisionId, Guid speakerId, Guid trackId, VisualConditioningKind kind,
        ImmutableArray<StagedVisualConditioningFrame> frames, Func<CancellationToken, Task> ensureCurrent) : IVisualConditioningFrameLease
    {
        private string? ownedDirectory = directory;
        public Guid RevisionId { get; } = revisionId;
        public Guid TrackId { get; } = trackId;
        public VisualConditioningKind Kind { get; } = kind;
        public IReadOnlyList<StagedVisualConditioningFrame> Frames { get; } = frames;

        public StemSeparationVideoPrompt CreateSamTvPrompt()
        {
            ObjectDisposedException.ThrowIf(ownedDirectory is null, this);
            if (Kind != VisualConditioningKind.SegmentationMasks)
            {
                throw new InvalidOperationException("SAM-Audio TV requires staged mask-conditioned RGB frames.");
            }
            return new(frames.Select(f => new StemSeparationVideoFrame(f.RegionTimestampSeconds, f.Path)).ToArray());
        }

        public async Task<OverlapRescueTarget> CreateMouthOverlapTargetAsync(CancellationToken cancellationToken)
        {
            ObjectDisposedException.ThrowIf(ownedDirectory is null, this);
            if (Kind != VisualConditioningKind.MouthFrames)
            {
                throw new InvalidOperationException("Visual overlap rescue requires staged mouth crops.");
            }

            cancellationToken.ThrowIfCancellationRequested();
            await ensureCurrent(cancellationToken).ConfigureAwait(false);
            ObjectDisposedException.ThrowIf(ownedDirectory is null, this);
            return new OverlapRescueTarget(speakerId, VisualTrackId: TrackId,
                MouthFrames: Frames.Select(f => new OverlapRescueMouthFrame(f.RegionTimestampSeconds, f.Path, f.Sha256)).ToArray());
        }

        public ValueTask DisposeAsync()
        {
            if (Interlocked.Exchange(ref ownedDirectory, null) is string owned)
            {
                Cleanup(owned);
            }
            return ValueTask.CompletedTask;
        }
    }
}
