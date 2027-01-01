using System.Collections.Immutable;

namespace Trackdub.Domain.VisualTracking;

/// <summary>Half-open presentation timestamps in the original stream timebase.</summary>
public readonly record struct VisualInterval(long Start, long End)
{
    public bool Contains(VisualInterval other) => Start <= other.Start && other.Start < other.End && other.End <= End;
    public bool Intersects(VisualInterval other) => Start < other.End && other.Start < End;
}

/// <summary>A half-open discrete range relative to source origin (samples or constant-rate frames).</summary>
public readonly record struct VisualSourceUnitRange(long Start, long End)
{
    public long Count => End - Start;
}

/// <summary>Display coordinates are normalized after applying the versioned decode recipe.</summary>
public sealed record VisualSourceKey(
    Guid ProjectId, Guid MediaAssetId, string Sha256, int StreamIndex,
    int TimeBaseNumerator, int TimeBaseDenominator, long OriginPts, long DurationPts,
    int Width, int Height, int Rotation, int SarNumerator, int SarDenominator, string DecodeRecipe)
{
    public long SampleOffset(long pts, int sampleRate) => Scale(pts, sampleRate, false);
    /// <summary>Ceiling frame boundary. Near the end this can be the exclusive frame count.</summary>
    public long FirstFrameAtOrAfter(long pts, int fps) => Scale(pts, fps, true);

    /// <summary>Floor start, ceil end to cover a source interval for audio processing.
    /// The sample clock must share this source origin; caller must account for audio artifact
    /// offset, trim and resampling. This is not authorization to edit adjacent speech.</summary>
    public VisualSourceUnitRange SampleRangeCovering(VisualInterval interval, int sampleRate)
    {
        ValidateInterval(interval);
        return new(Scale(interval.Start, sampleRate, false), Scale(interval.End, sampleRate, true, allowExclusiveEnd: true));
    }

    /// <summary>Return only complete constant-rate frame intervals inside the requested source span.
    /// This does not infer original VFR presentation timestamps.</summary>
    public VisualSourceUnitRange ContainedFrameRange(VisualInterval interval, int fps)
    {
        ValidateInterval(interval);
        long start = Scale(interval.Start, fps, true);
        long end = Scale(interval.End, fps, false, allowExclusiveEnd: true);
        return new(start, Math.Max(start, end));
    }

    private void ValidateInterval(VisualInterval interval)
    {
        Validate();
        if (interval.Start >= interval.End || interval.Start < OriginPts ||
            (Int128)interval.End - OriginPts > DurationPts)
        {
            throw new ArgumentOutOfRangeException(nameof(interval), "Interval must be nonempty and contained in the source timeline.");
        }
    }

    private long Scale(long pts, int rate, bool roundUp, bool allowExclusiveEnd = false)
    {
        Validate();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rate);
        Int128 delta = (Int128)pts - OriginPts;
        if (delta < 0 || delta > DurationPts || (!allowExclusiveEnd && delta == DurationPts))
        {
            throw new ArgumentOutOfRangeException(nameof(pts));
        }

        Int128 scaled = delta * TimeBaseNumerator * rate;
        return checked((long)((scaled + (roundUp ? TimeBaseDenominator - 1 : 0)) / TimeBaseDenominator));
    }

    internal void Validate()
    {
        if (ProjectId == Guid.Empty || MediaAssetId == Guid.Empty || Sha256 is not { Length: 64 } ||
            !Sha256.All(char.IsAsciiHexDigit) || StreamIndex < 0 || TimeBaseNumerator <= 0 ||
            TimeBaseDenominator <= 0 || DurationPts <= 0 || OriginPts > long.MaxValue - DurationPts ||
            Width <= 0 || Height <= 0 || Rotation is not (0 or 90 or 180 or 270) ||
            SarNumerator <= 0 || SarDenominator <= 0 || string.IsNullOrWhiteSpace(DecodeRecipe))
        {
            throw new ArgumentException("Invalid visual source identity, timeline or display geometry.");
        }
    }
}

public sealed record VisualShot(Guid Id, VisualInterval Range);
public sealed record VisualObservation(long Pts, double X, double Y, double Width, double Height, double Confidence);
public sealed record VisualTrack(Guid Id, Guid ShotId, string Kind, string ProviderVersion,
    ImmutableArray<VisualObservation> Observations)
{
    public VisualTrackProposalMetadata? Proposal { get; init; }
}

public enum BindingStatus { Proposed, Confirmed, Rejected, Stale }
public enum ActivityStatus { Visible, OffScreen, Uncertain, Overlap }
public sealed record SpeakerVisualBinding(Guid SpeakerId, Guid TrackId, VisualInterval Range, BindingStatus Status)
{
    public VisualAssociationProvenance? AssociationEvidence { get; init; }
}

public sealed record VisualAssociationProvenance(long SupportPts, string PolicyVersion,
    ImmutableArray<string> AudioEvidenceSha256, ImmutableArray<string> VisualEvidenceSha256,
    ImmutableArray<string> VisualProducerVersions);
public sealed record ActiveSpeakerSpan(Guid? SpeakerId, Guid? TrackId, VisualInterval Range, ActivityStatus Status);

/// <summary>Identity and speaking evidence only. A binding never authorizes synthesis.</summary>
public sealed record VisualMap(
    VisualSourceKey Source, ImmutableArray<VisualShot> Shots, ImmutableArray<VisualTrack> Tracks,
    ImmutableArray<SpeakerVisualBinding> Bindings, ImmutableArray<ActiveSpeakerSpan> Activity)
{
    public ImmutableArray<VisualConditioningArtifact> ConditioningArtifacts { get; init; } = [];
    public ImmutableArray<VisualConditioningGap> ConditioningGaps { get; init; } = [];

    public VisualMap ReviewBinding(int index, BindingStatus decision)
    {
        if (index < 0 || index >= Bindings.Length)
        {
            throw new ArgumentOutOfRangeException(nameof(index));
        }
        if (decision is not (BindingStatus.Confirmed or BindingStatus.Rejected))
        {
            throw new ArgumentOutOfRangeException(nameof(decision));
        }

        var proposal = Bindings[index];
        if (proposal.Status != BindingStatus.Proposed)
        {
            throw new InvalidOperationException("Only a pending identity proposal can be reviewed.");
        }

        if (decision == BindingStatus.Confirmed && Bindings.Any(b =>
            b.TrackId == proposal.TrackId && b.Range.Intersects(proposal.Range) &&
            (b.Status == BindingStatus.Confirmed ||
             (b.SpeakerId == proposal.SpeakerId && b.Status == BindingStatus.Rejected))))
        {
            throw new InvalidOperationException("The proposed link conflicts with a prior decision.");
        }

        return this with { Bindings = Bindings.SetItem(index, proposal with { Status = decision }) };
    }

    public IEnumerable<Guid> ReferencedSpeakers() => Bindings.Select(b => b.SpeakerId)
        .Concat(Activity.Where(a => a.SpeakerId.HasValue).Select(a => a.SpeakerId!.Value))
        .Concat(ConditioningArtifacts.Where(a => a.SpeakerId.HasValue).Select(a => a.SpeakerId!.Value))
        .Concat(ConditioningGaps.Where(a => a.SpeakerId.HasValue).Select(a => a.SpeakerId!.Value)).Distinct();

    public void Validate()
    {
        ArgumentNullException.ThrowIfNull(Source);
        Source.Validate();
        if (Shots.IsDefault || Tracks.IsDefault || Bindings.IsDefault || Activity.IsDefault ||
            ConditioningArtifacts.IsDefault || ConditioningGaps.IsDefault)
        {
            throw new ArgumentException("Missing visual map collection.");
        }

        VisualInterval media = new(Source.OriginPts, Source.OriginPts + Source.DurationPts);
        var shots = Shots.ToDictionary(s => s.Id);
        long end = media.Start;
        foreach (var shot in Shots.OrderBy(s => s.Range.Start))
        {
            if (shot.Id == Guid.Empty || !media.Contains(shot.Range) || shot.Range.Start < end)
            {
                throw new ArgumentException("Shots must be disjoint and within the source.");
            }
            end = shot.Range.End;
        }

        var tracks = Tracks.ToDictionary(t => t.Id);
        foreach (var track in Tracks)
        {
            if (track.Id == Guid.Empty || !shots.TryGetValue(track.ShotId, out var shot) ||
                string.IsNullOrWhiteSpace(track.ProviderVersion) || string.IsNullOrWhiteSpace(track.Kind) ||
                track.Observations.IsDefaultOrEmpty)
            {
                throw new ArgumentException("Incomplete visual track.");
            }
            ValidateObservations(track, shot.Range);
        }

        bool WithinTrack(Guid id, VisualInterval range) =>
            tracks.TryGetValue(id, out var track) && shots[track.ShotId].Range.Contains(range);
        ValidateConditioning(media, WithinTrack);
        foreach (var binding in Bindings)
        {
            if (binding.SpeakerId == Guid.Empty || !Enum.IsDefined(binding.Status) ||
                !WithinTrack(binding.TrackId, binding.Range))
            {
                throw new ArgumentException("Invalid speaker binding or cross-shot interval.");
            }
            if (binding.AssociationEvidence is { } evidence)
            {
                static bool ValidHashes(ImmutableArray<string> hashes) => !hashes.IsDefaultOrEmpty &&
                    hashes.All(h => h is { Length: 64 } && h.All(char.IsAsciiHexDigitLower));
                if (evidence.SupportPts <= 0 || evidence.SupportPts > (Int128)binding.Range.End - binding.Range.Start ||
                    string.IsNullOrWhiteSpace(evidence.PolicyVersion) ||
                    !ValidHashes(evidence.AudioEvidenceSha256) || !ValidHashes(evidence.VisualEvidenceSha256) ||
                    evidence.VisualProducerVersions.IsDefaultOrEmpty || evidence.VisualProducerVersions.Any(string.IsNullOrWhiteSpace))
                {
                    throw new ArgumentException("Invalid speaker association provenance.");
                }
            }
        }

        foreach (var group in Bindings.Where(b => b.Status == BindingStatus.Confirmed).GroupBy(b => b.TrackId))
        {
            long previousEnd = media.Start;
            foreach (var item in group.OrderBy(b => b.Range.Start))
            {
                if (item.Range.Start < previousEnd)
                {
                    throw new ArgumentException("A track cannot have concurrent confirmed bindings.");
                }
                previousEnd = item.Range.End;
            }
        }

        foreach (var span in Activity)
        {
            if (!media.Contains(span.Range) || span.SpeakerId == Guid.Empty || !Enum.IsDefined(span.Status) ||
                (span.Status == ActivityStatus.OffScreen && span.TrackId.HasValue) ||
                (span.Status == ActivityStatus.Visible && !span.TrackId.HasValue) ||
                (span.TrackId is Guid trackId && !WithinTrack(trackId, span.Range)))
            {
                throw new ArgumentException("Invalid speaking activity.");
            }
        }
    }

    private void ValidateConditioning(VisualInterval media, Func<Guid, VisualInterval, bool> withinTrack)
    {
        static bool IsHash(string? hash) => hash is { Length: 64 } && hash.All(char.IsAsciiHexDigit);

        bool ValidScope(VisualConditioningKind kind, Guid? track, Guid? speaker, VisualInterval range) =>
            Enum.IsDefined(kind) && media.Contains(range) &&
            (kind == VisualConditioningKind.SpeakerEnrollment
                ? track is null && speaker is Guid speakerId && speakerId != Guid.Empty
                : speaker is null && track is Guid trackId && withinTrack(trackId, range));

        foreach (var artifact in ConditioningArtifacts)
        {
            if (!ValidScope(artifact.Kind, artifact.TrackId, artifact.SpeakerId, artifact.Range) ||
                !IsHash(artifact.Sha256) || artifact.ByteCount <= 0 ||
                string.IsNullOrWhiteSpace(artifact.ProducerVersion) || string.IsNullOrWhiteSpace(artifact.Recipe) ||
                (artifact.ModelSha256 is not null && !IsHash(artifact.ModelSha256)))
            {
                throw new ArgumentException("Invalid conditioning artifact scope or provenance.");
            }
        }

        // A content hash identifies one immutable byte sequence, regardless of range or target.
        if (ConditioningArtifacts.GroupBy(a => a.RelativePath)
            .Any(g => g.Select(a => a.ByteCount).Distinct().Skip(1).Any()))
        {
            throw new ArgumentException("Conditioning references disagree on the length of the same content.");
        }

        foreach (var gap in ConditioningGaps)
        {
            if (!ValidScope(gap.Kind, gap.TrackId, gap.SpeakerId, gap.Range) || !Enum.IsDefined(gap.Reason))
            {
                throw new ArgumentException("Invalid conditioning gap.");
            }
        }

        // A revision has one coverage state per kind and target. Adjacent intervals are allowed.
        var coverage = ConditioningArtifacts.Select(a => (a.Kind, a.TrackId, a.SpeakerId, a.Range))
            .Concat(ConditioningGaps.Select(g => (g.Kind, g.TrackId, g.SpeakerId, g.Range)));
        foreach (var group in coverage.GroupBy(a => (a.Kind, a.TrackId, a.SpeakerId)))
        {
            long end = media.Start;
            foreach (var item in group.OrderBy(a => a.Range.Start))
            {
                if (item.Range.Start < end)
                {
                    throw new ArgumentException("Conditioning coverage overlaps another artifact or gap.");
                }
                end = item.Range.End;
            }
        }
    }

    private static void ValidateObservations(VisualTrack track, VisualInterval shot)
    {
        long? last = null;
        foreach (var point in track.Observations)
        {
            if (point.Pts < shot.Start || point.Pts >= shot.End || point.Pts <= last ||
                !(point.X >= 0 && point.Y >= 0 && point.Width > 0 && point.Height > 0 &&
                  point.X + point.Width <= 1 && point.Y + point.Height <= 1 &&
                  point.Confidence >= 0 && point.Confidence <= 1))
            {
                throw new ArgumentException("Invalid observation time, normalized bounds or confidence.");
            }
            last = point.Pts;
        }
    }
}

public sealed record VisualMapRevision(Guid Id, Guid? ParentId, DateTimeOffset CreatedAtUtc, VisualMap Map);
