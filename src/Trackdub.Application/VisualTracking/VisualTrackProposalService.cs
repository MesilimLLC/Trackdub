using System.Collections.Immutable;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Application.VisualTracking;

public sealed record VisualTrackProposalShot(
    VisualShot Shot, string SourceTimelineSha256, SourceFaceCandidates Candidates);

public sealed record VisualTrackProposalBatch(
    VisualSourceKey Source, Guid BaseRevisionId, FaceTrackSamplingPolicy SamplingPolicy,
    ImmutableArray<VisualTrackProposalShot> Shots, bool Publish);

/// <summary>Builds deterministic shot-local face-track proposals and reconciles them
/// without rewriting manual, confirmed or otherwise referenced evidence.</summary>
public sealed class VisualTrackProposalService(IVisualMapRepository maps)
{
    public async Task<VisualTrackProposalResult> ProposeAsync(
        VisualTrackProposalBatch batch, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(batch);
        ArgumentNullException.ThrowIfNull(batch.Source);
        ArgumentNullException.ThrowIfNull(batch.SamplingPolicy);
        if (batch.BaseRevisionId == Guid.Empty || batch.Shots.IsDefaultOrEmpty)
        {
            throw new ArgumentException("Proposal batch requires a base revision and at least one shot.");
        }
        if (batch.Shots.Select(shot => shot.Shot.Id).Distinct().Count() != batch.Shots.Length)
        {
            throw new ArgumentException("A shot may appear only once in a proposal batch.");
        }
        batch.SamplingPolicy.Validate();
        cancellationToken.ThrowIfCancellationRequested();

        var source = batch.Source;
        var revision = await maps.ReadAsync(source.ProjectId, source.MediaAssetId,
            batch.BaseRevisionId, cancellationToken).ConfigureAwait(false)
            ?? throw new InvalidOperationException("Visual map revision is unavailable.");
        if (revision.Id != batch.BaseRevisionId || revision.Map.Source != source)
        {
            throw new InvalidOperationException("Visual map source or revision changed.");
        }
        if (await maps.GetCurrentIdAsync(source.ProjectId, source.MediaAssetId, cancellationToken)
            .ConfigureAwait(false) != batch.BaseRevisionId)
        {
            throw new InvalidOperationException("Visual map changed. Reload before proposing tracks.");
        }

        var map = revision.Map;
        map.Validate();
        string samplingPolicySha256 = VisualTrackProposalHashing.SamplingPolicySha256(batch.SamplingPolicy);
        var proposed = map;
        var families = ImmutableArray.CreateBuilder<VisualTrackProposalFamily>();
        var issues = ImmutableArray.CreateBuilder<FaceTrackIssue>();
        var conflicts = ImmutableArray.CreateBuilder<VisualTrackProposalConflict>();

        foreach (var shotInput in batch.Shots.OrderBy(shot => shot.Shot.Range.Start))
        {
            cancellationToken.ThrowIfCancellationRequested();
            var shot = map.Shots.SingleOrDefault(candidate => candidate.Id == shotInput.Shot.Id)
                ?? throw new ArgumentException("Proposal shot is unavailable in the visual map.");
            if (shot.Range != shotInput.Shot.Range)
            {
                throw new ArgumentException("Proposal shot range differs from the visual map.");
            }
            var candidates = shotInput.Candidates;
            if (candidates.Source != source || candidates.DetectorModelId is not { Length: > 0 } ||
                candidates.DetectorRevision is not { Length: > 0 } ||
                candidates.DetectorGraphSha256 is not { Length: > 0 } ||
                candidates.DetectorRecipeVersion is not { Length: > 0 })
            {
                throw new InvalidDataException("Proposal detector identity metadata is incomplete.");
            }
            if (candidates.Frames.IsDefault || string.IsNullOrWhiteSpace(shotInput.SourceTimelineSha256))
            {
                throw new InvalidDataException("Proposal frames or source timeline provenance are incomplete.");
            }
            if (candidates.Frames.Length > batch.SamplingPolicy.MaximumFramesPerShot)
            {
                throw new InvalidDataException("Proposal sampling exceeds the per-shot frame bound.");
            }

            var built = ShotFaceTrackBuilder.Build(source, [shot], candidates.Frames,
                candidates.ProviderVersion, batch.SamplingPolicy.MaximumFrameGapPts,
                batch.SamplingPolicy.MinimumConfidence,
                batch.SamplingPolicy.MinimumIntersectionOverUnion);
            string familyKey = VisualTrackProposalHashing.FamilyKey(source, shot,
                candidates.DetectorModelId, candidates.DetectorRevision,
                candidates.DetectorGraphSha256, candidates.DetectorRecipeVersion,
                samplingPolicySha256);
            string familyEvidence = VisualTrackProposalHashing.FamilyEvidenceSha256(
                shotInput.SourceTimelineSha256, candidates.Frames);

            var idMap = new Dictionary<Guid, Guid>();
            var newTracks = ImmutableArray.CreateBuilder<VisualTrack>();
            var familyTracks = ImmutableArray.CreateBuilder<VisualTrackProposalTrack>();
            foreach (var track in built.Tracks)
            {
                string trackEvidence = VisualTrackProposalHashing.TrackEvidenceSha256(track.Observations);
                Guid deterministicId = VisualTrackProposalHashing.TrackId(familyKey, trackEvidence);
                if (!idMap.TryAdd(track.Id, deterministicId) || newTracks.Any(item => item.Id == deterministicId))
                {
                    throw new InvalidDataException("Deterministic proposal track identity collision.");
                }
                var metadata = new VisualTrackProposalMetadata(familyKey, familyEvidence,
                    trackEvidence, candidates.DetectorModelId, candidates.DetectorRevision,
                    candidates.DetectorGraphSha256, candidates.DetectorRecipeVersion,
                    samplingPolicySha256);
                newTracks.Add(new VisualTrack(deterministicId, track.ShotId, track.Kind,
                    track.ProviderVersion, track.Observations)
                { Proposal = metadata });
                familyTracks.Add(new(deterministicId, trackEvidence));
            }
            foreach (var issue in built.Issues)
            {
                Guid? trackId = issue.TrackId is Guid original
                    ? idMap.TryGetValue(original, out Guid mapped) ? mapped : original
                    : null;
                issues.Add(issue with { TrackId = trackId });
            }
            families.Add(new(shot.Id, familyKey, familyEvidence, samplingPolicySha256,
                familyTracks.ToImmutable()));

            var existingFamily = proposed.Tracks
                .Where(track => track.Proposal?.FamilyKey == familyKey).ToImmutableArray();
            bool hasStaleUnreferencedFamily = proposed.Tracks.Any(track =>
                track.ShotId == shot.Id && track.Proposal is { } proposal &&
                proposal.FamilyKey != familyKey && !IsReferenced(proposed, track.Id));
            if (!hasStaleUnreferencedFamily && existingFamily.Length == newTracks.Count &&
                newTracks.All(track => existingFamily.Any(existing => SameTrack(existing, track))))
            {
                continue;
            }

            var protectedIds = proposed.Tracks
                .Where(track => track.ShotId == shot.Id && IsReferenced(proposed, track.Id))
                .Select(track => track.Id).ToHashSet();
            // A detector/recipe/policy change creates a new family key. Remove every
            // unreferenced automatic proposal in this shot before overlap checks;
            // manual and referenced evidence is retained.
            var remaining = proposed.Tracks.Where(track =>
                track.ShotId != shot.Id || track.Proposal is null ||
                protectedIds.Contains(track.Id)).ToImmutableArray();
            var additions = ImmutableArray.CreateBuilder<VisualTrack>();
            foreach (var track in newTracks)
            {
                var existing = remaining.SingleOrDefault(candidate => candidate.Id == track.Id);
                if (existing is not null)
                {
                    if (existing.Proposal is { } metadata && metadata.FamilyKey == familyKey &&
                        metadata.TrackEvidenceSha256 == track.Proposal!.TrackEvidenceSha256)
                    {
                        // Same evidence: preserve the already reviewed/referenced track and its
                        // original family-evidence provenance rather than cloning it.
                        continue;
                    }
                    conflicts.Add(new(shot.Id, existing.Id, track.Id,
                        "Deterministic proposal ID collides with a different protected track."));
                    continue;
                }
                var overlap = remaining.FirstOrDefault(candidate => OverlapsAtSamePts(candidate, track));
                if (overlap is not null)
                {
                    conflicts.Add(new(shot.Id, overlap.Id, track.Id,
                        "New proposal overlaps a protected track at the same source PTS."));
                    continue;
                }
                additions.Add(track);
            }
            proposed = proposed with { Tracks = remaining.AddRange(additions) };
        }

        if (conflicts.Count > 0)
        {
            return new(batch.BaseRevisionId, map, null, false, families.ToImmutable(),
                issues.ToImmutable(), conflicts.ToImmutable());
        }

        bool changed = !SameTrackSet(map.Tracks, proposed.Tracks);
        VisualMapRevision? published = null;
        if (changed && batch.Publish)
        {
            if (await maps.GetCurrentIdAsync(source.ProjectId, source.MediaAssetId, cancellationToken)
                .ConfigureAwait(false) != batch.BaseRevisionId)
            {
                throw new InvalidOperationException("Visual map changed. Reload before publishing proposals.");
            }
            published = await maps.PublishAsync(proposed, batch.BaseRevisionId, cancellationToken)
                .ConfigureAwait(false);
        }
        return new(batch.BaseRevisionId, proposed, published, changed,
            families.ToImmutable(), issues.ToImmutable(), conflicts.ToImmutable());
    }

    private static bool SameTrackSet(
        ImmutableArray<VisualTrack> first, ImmutableArray<VisualTrack> second)
    {
        if (first.Length != second.Length)
        {
            return false;
        }
        var byId = second.ToDictionary(track => track.Id);
        return first.All(track => byId.TryGetValue(track.Id, out var other) && SameTrack(track, other));
    }

    private static bool SameTrack(VisualTrack first, VisualTrack second) =>
        first.Id == second.Id && first.ShotId == second.ShotId &&
        string.Equals(first.Kind, second.Kind, StringComparison.Ordinal) &&
        string.Equals(first.ProviderVersion, second.ProviderVersion, StringComparison.Ordinal) &&
        first.Observations.SequenceEqual(second.Observations) && first.Proposal == second.Proposal;

    private static bool IsReferenced(VisualMap map, Guid trackId) =>
        map.Bindings.Any(binding => binding.TrackId == trackId) ||
        map.Activity.Any(activity => activity.TrackId == trackId) ||
        map.ConditioningArtifacts.Any(artifact => artifact.TrackId == trackId) ||
        map.ConditioningGaps.Any(gap => gap.TrackId == trackId);

    private static bool OverlapsAtSamePts(VisualTrack first, VisualTrack second) =>
        first.Observations.Any(a => second.Observations.Any(b =>
            a.Pts == b.Pts && IntersectionOverUnion(a, b) > 0));

    private static double IntersectionOverUnion(VisualObservation first, VisualObservation second)
    {
        double width = Math.Max(0, Math.Min(first.X + first.Width, second.X + second.Width) -
            Math.Max(first.X, second.X));
        double height = Math.Max(0, Math.Min(first.Y + first.Height, second.Y + second.Height) -
            Math.Max(first.Y, second.Y));
        double intersection = width * height;
        double union = (first.Width * first.Height) + (second.Width * second.Height) - intersection;
        return union > 0 ? intersection / union : 0;
    }
}
