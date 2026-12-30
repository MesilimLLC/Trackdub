using System.Collections.Immutable;

namespace Trackdub.Domain.VisualTracking;

/// <summary>Stable project speaker activity previously mapped to the source clock by the caller.
/// Overlap flags are preserved independently from speaker IDs.</summary>
public sealed record SourceSpeakerActivity(Guid SpeakerId, VisualInterval Range, bool HasOverlap, string EvidenceSha256);

/// <summary>Independent evidence that this tracked person is speaking. A detection or a
/// visible face alone must not be converted into this record.</summary>
public sealed record TrackSpeakingEvidence(Guid TrackId, VisualInterval Range, double Confidence,
    string ProducerVersion, string EvidenceSha256);

public sealed record SpeakerVisualProposal(SpeakerVisualBinding Binding, long SupportPts,
    ImmutableArray<string> AudioEvidenceSha256, ImmutableArray<string> VisualEvidenceSha256);

public enum VisualAssociationOutcome { Proposed, NoIndependentEvidence, InsufficientSupport, Ambiguous, ExistingDecision }
public sealed record VisualAssociationDiagnostic(Guid TrackId, Guid? CandidateSpeakerId,
    long WinnerSupportPts, long CompetingSupportPts, VisualAssociationOutcome Outcome);
public sealed record SpeakerVisualProposalResult(ImmutableArray<SpeakerVisualProposal> Proposals,
    ImmutableArray<VisualAssociationDiagnostic> Diagnostics);

/// <summary>Produces reviewable proposals from independently verified source-clock evidence.
/// Does not modify the visual map, approve identities, or select a synthesis target.</summary>
public static class SpeakerVisualAssociationProposer
{
    public static SpeakerVisualProposalResult Propose(VisualMap map, VisualSourceKey expectedSource,
        IReadOnlyList<SourceSpeakerActivity> audio, IReadOnlyList<TrackSpeakingEvidence> visual,
        long minimumSupportPts, double minimumVisualConfidence, double minimumDominantShare)
    {
        ArgumentNullException.ThrowIfNull(map);
        ArgumentNullException.ThrowIfNull(expectedSource);
        ArgumentNullException.ThrowIfNull(audio);
        ArgumentNullException.ThrowIfNull(visual);
        map.Validate();
        expectedSource.Validate();
        if (map.Source != expectedSource)
        {
            throw new ArgumentException("Association evidence must share the visual map source.", nameof(expectedSource));
        }
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(minimumSupportPts);
        if (!(minimumVisualConfidence >= 0 && minimumVisualConfidence <= 1))
        {
            throw new ArgumentOutOfRangeException(nameof(minimumVisualConfidence));
        }
        if (!(minimumDominantShare > .5 && minimumDominantShare <= 1))
        {
            throw new ArgumentOutOfRangeException(nameof(minimumDominantShare));
        }
        VisualInterval media = new(map.Source.OriginPts, map.Source.OriginPts + map.Source.DurationPts);
        var tracks = map.Tracks.ToDictionary(t => t.Id);
        var shots = map.Shots.ToDictionary(s => s.Id);
        static bool IsSha(string? value) => value is { Length: 64 } && value.All(char.IsAsciiHexDigit);
        foreach (var item in audio)
        {
            if (item.SpeakerId == Guid.Empty || !media.Contains(item.Range) || !IsSha(item.EvidenceSha256))
            {
                throw new ArgumentException("Invalid source speaker evidence.");
            }
        }
        foreach (var item in visual)
        {
            if (!tracks.TryGetValue(item.TrackId, out var track) || !shots[track.ShotId].Range.Contains(item.Range) ||
                item.Range.Start < track.Observations[0].Pts || item.Range.End > track.Observations[^1].Pts ||
                !(item.Confidence >= 0 && item.Confidence <= 1) ||
                !IsSha(item.EvidenceSha256) || string.IsNullOrWhiteSpace(item.ProducerVersion))
            {
                throw new ArgumentException("Invalid independently measured visual speaking evidence.");
            }
        }

        var confident = visual.Where(v => v.Confidence >= minimumVisualConfidence).ToArray();
        var edges = audio.SelectMany(a => new[] { a.Range.Start, a.Range.End })
            .Concat(confident.SelectMany(v => new[] { v.Range.Start, v.Range.End })).Distinct().Order().ToArray();
        var audioStarts = Enumerable.Range(0, audio.Count).ToLookup(i => audio[i].Range.Start);
        var audioEnds = Enumerable.Range(0, audio.Count).ToLookup(i => audio[i].Range.End);
        var visualStarts = Enumerable.Range(0, confident.Length).ToLookup(i => confident[i].Range.Start);
        var visualEnds = Enumerable.Range(0, confident.Length).ToLookup(i => confident[i].Range.End);
        var activeAudio = new SortedSet<int>();
        var activeVisual = new SortedSet<int>();
        var support = new Dictionary<(Guid Track, Guid Speaker), List<Support>>();
        for (int index = 1; index < edges.Length; index++)
        {
            VisualInterval interval = new(edges[index - 1], edges[index]);
            // Half-open boundaries: ending evidence leaves before starting evidence joins.
            activeAudio.ExceptWith(audioEnds[interval.Start]);
            activeAudio.UnionWith(audioStarts[interval.Start]);
            activeVisual.ExceptWith(visualEnds[interval.Start]);
            activeVisual.UnionWith(visualStarts[interval.Start]);
            var a = activeAudio.Select(i => audio[i]).ToArray();
            var v = activeVisual.Select(i => confident[i]).ToArray();
            var speakers = a.Select(item => item.SpeakerId).Distinct().ToArray();
            var visible = v.Select(item => item.TrackId).Distinct().ToArray();
            if (speakers.Length != 1 || a.Any(item => item.HasOverlap) || visible.Length != 1)
            {
                // No credit for overlapping speakers or ambiguous visual speaking evidence.
                continue;
            }
            var key = (visible[0], speakers[0]);
            if (!support.TryGetValue(key, out var list))
            {
                list = [];
                support.Add(key, list);
            }
            list.Add(new(interval, a.Select(item => item.EvidenceSha256.ToLowerInvariant()).ToImmutableArray(),
                v.Select(item => item.EvidenceSha256.ToLowerInvariant()).ToImmutableArray(),
                v.Select(item => item.ProducerVersion).ToImmutableArray()));
        }

        var proposals = ImmutableArray.CreateBuilder<SpeakerVisualProposal>();
        var diagnostics = ImmutableArray.CreateBuilder<VisualAssociationDiagnostic>();
        foreach (var track in map.Tracks)
        {
            var candidates = support.Where(kv => kv.Key.Track == track.Id).Select(kv =>
                (Speaker: kv.Key.Speaker, Support: kv.Value, Duration: kv.Value.Sum(s => s.Range.End - s.Range.Start)))
                .OrderByDescending(item => item.Duration)
                .ThenBy(item => item.Speaker)
                .ToArray();
            if (candidates.Length == 0)
            {
                diagnostics.Add(new(track.Id, null, 0, 0, VisualAssociationOutcome.NoIndependentEvidence));
                continue;
            }
            var top = candidates[0];
            long competing = candidates.Skip(1).Sum(item => item.Duration);
            VisualAssociationOutcome outcome;
            if (top.Duration < minimumSupportPts)
            {
                outcome = VisualAssociationOutcome.InsufficientSupport;
            }
            else if (top.Duration / (double)((Int128)top.Duration + competing) < minimumDominantShare)
            {
                outcome = VisualAssociationOutcome.Ambiguous;
            }
            else if (map.Bindings.Any(b => b.TrackId == track.Id && b.Status == BindingStatus.Confirmed && b.SpeakerId != top.Speaker))
            {
                outcome = VisualAssociationOutcome.ExistingDecision;
            }
            else
            {
                int initialCount = proposals.Count;
                foreach (var group in Contiguous(top.Support))
                {
                    VisualInterval range = new(group[0].Range.Start, group[^1].Range.End);
                    if (map.Bindings.Any(b => b.TrackId == track.Id && b.Range.Intersects(range)))
                    {
                        // A prior decision or pending proposal owns this span. Keep it intact.
                        continue;
                    }
                    var audioHashes = group.SelectMany(s => s.AudioHashes).Distinct(StringComparer.Ordinal).ToImmutableArray();
                    var visualHashes = group.SelectMany(s => s.VisualHashes).Distinct(StringComparer.Ordinal).ToImmutableArray();
                    var versions = group.SelectMany(s => s.VisualVersions).Distinct(StringComparer.Ordinal).ToImmutableArray();
                    var binding = new SpeakerVisualBinding(top.Speaker, track.Id, range, BindingStatus.Proposed)
                    {
                        AssociationEvidence = new(range.End - range.Start,
                            $"isolated-audio-unique-visual-v1:min-support-pts={minimumSupportPts};visual-confidence={minimumVisualConfidence.ToString(System.Globalization.CultureInfo.InvariantCulture)};dominant-share={minimumDominantShare.ToString(System.Globalization.CultureInfo.InvariantCulture)}",
                            audioHashes, visualHashes, versions)
                    };
                    proposals.Add(new(binding, range.End - range.Start, audioHashes, visualHashes));
                }
                outcome = initialCount == proposals.Count ? VisualAssociationOutcome.ExistingDecision : VisualAssociationOutcome.Proposed;
            }
            diagnostics.Add(new(track.Id, top.Speaker, top.Duration, competing, outcome));
        }
        return new(proposals.ToImmutable(), diagnostics.ToImmutable());
    }

    private static IEnumerable<List<Support>> Contiguous(List<Support> input)
    {
        List<Support> group = [];
        foreach (var item in input)
        {
            if (group.Count > 0 && group[^1].Range.End != item.Range.Start)
            {
                yield return group;
                group = [];
            }
            group.Add(item);
        }
        if (group.Count > 0)
        {
            yield return group;
        }
    }

    private sealed record Support(VisualInterval Range, ImmutableArray<string> AudioHashes,
        ImmutableArray<string> VisualHashes, ImmutableArray<string> VisualVersions);
}
