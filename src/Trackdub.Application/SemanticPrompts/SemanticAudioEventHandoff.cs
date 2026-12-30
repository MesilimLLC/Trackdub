using System.Collections.Immutable;
using System.Security.Cryptography;
using System.Text.Json;
using Trackdub.Domain.SemanticPrompts;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Application.SemanticPrompts;

/// <summary>Connects native audio-event proposals to the existing Florence/SAM semantic handoff.
/// Caller must supply the verified derivative-to-source alignment; no clip identities or anchors are confirmed here.</summary>
public static class SemanticAudioEventHandoff
{
    public static SemanticScenePromptPlan PlanAtFrame(AudioEventTaggingEvidence audio, VisualInterval derivativeRange,
        string expectedAudioHash, VisualSemanticEvidence visual)
    {
        ArgumentNullException.ThrowIfNull(visual);
        var candidates = AlignedCandidates(audio, derivativeRange, expectedAudioHash, visual.Source)
            .Where(candidate => candidate.Range.Start <= visual.SourcePts && visual.SourcePts < candidate.Range.End)
            .ToArray();
        SemanticScenePromptPlan seedPlan = SemanticPromptPlanner.Plan(visual.Source.Sha256, null, visual);
        return seedPlan with
        {
            SpeechSuggestions = candidates.Any(candidate => candidate.Prompt == "speech") ? ["speech"] : [],
            OtherSoundSuggestions = [.. candidates.Where(candidate => candidate.Prompt != "speech")
                .Select(candidate => candidate.Prompt).Distinct(StringComparer.Ordinal)]
        };
    }

    public static SemanticTargetDescription DescribeTarget(AudioEventTaggingEvidence audio, VisualInterval derivativeRange,
        string expectedAudioHash, SemanticPersonSeed seed, SemanticTargetCaption? crop)
    {
        ArgumentNullException.ThrowIfNull(seed);
        var speech = AlignedCandidates(audio, derivativeRange, expectedAudioHash, seed.Source)
            .FirstOrDefault(candidate => candidate.Prompt == "speech" &&
                candidate.Range.Start <= seed.SourcePts && seed.SourcePts < candidate.Range.End);
        if (speech is null)
            return SemanticPromptPlanner.DescribeSelectedTarget(seed, crop, null);

        // "person speaking" is a deterministic normalization of generic Speech evidence, NOT
        // a generated scene caption or a prediction of which person is speaking. A crop may
        // enrich the selected visual proposal, but the existing reviewed-track stager is still required.
        // Hash sorted score rows, not arbitrary dictionary enumeration order. The proposal policy
        // recipe is part of the provenance so a policy change cannot reuse an older origin hash.
        byte[] normalized = JsonSerializer.SerializeToUtf8Bytes(new
        {
            audio.SourceSha256,
            audio.AudioInputSha256,
            audio.ModelId,
            audio.Revision,
            audio.TotalSamples,
            AudioEventCandidateSet.Recipe,
            Windows = audio.Windows.Select(w => new
            {
                w.StartSample,
                w.EndSample,
                Scores = w.Scores.OrderBy(p => p.Key, StringComparer.Ordinal)
            })
        });
        var origin = new SemanticEvidenceOrigin(audio.ModelId, audio.Revision,
            Convert.ToHexString(SHA256.HashData(normalized)));
        var audioEvidence = new AudioSemanticEvidence(audio.SourceSha256, "person speaking", ["speech"], origin)
        {
            AudioInputSha256 = audio.AudioInputSha256,
            SourceRange = speech.Range
        };
        return SemanticPromptPlanner.DescribeSelectedTarget(seed, crop, audioEvidence);
    }

    private sealed record AlignedEvent(string Prompt, VisualInterval Range);

    private static ImmutableArray<AlignedEvent> AlignedCandidates(AudioEventTaggingEvidence audio,
        VisualInterval derivativeRange, string expectedAudioHash, VisualSourceKey source)
    {
        ArgumentNullException.ThrowIfNull(audio);
        ArgumentNullException.ThrowIfNull(source);
        if (!string.Equals(audio.SourceSha256, source.Sha256, StringComparison.OrdinalIgnoreCase) ||
            !string.Equals(audio.AudioInputSha256, expectedAudioHash, StringComparison.OrdinalIgnoreCase))
            throw new ArgumentException("Audio event evidence does not match the source or exact derivative.");
        AudioEventCandidateSet candidates = AudioEventCandidatePlanner.Derive(audio);

        // Validate the selected source interval using the existing exact rational sample clock.
        VisualSourceUnitRange covering = source.SampleRangeCovering(derivativeRange, AudioEventCandidatePlanner.SampleRate);
        Int128 numerator = (Int128)source.TimeBaseNumerator * AudioEventCandidatePlanner.SampleRate;
        Int128 denominator = source.TimeBaseDenominator;
        Int128 start = ((Int128)derivativeRange.Start - source.OriginPts) * numerator;
        Int128 end = ((Int128)derivativeRange.End - source.OriginPts) * numerator;
        if (start % denominator != 0 || end % denominator != 0 || covering.Count != audio.TotalSamples)
            throw new ArgumentException("The derivative range does not map exactly to the tagged sample clock.");

        var aligned = ImmutableArray.CreateBuilder<AlignedEvent>();
        foreach (var candidate in candidates.Candidates)
        {
            // Round inward: coarse positive support never extends outside the observed cell.
            long from = checked(derivativeRange.Start +
                (long)((((Int128)candidate.StartSample * denominator) + numerator - 1) / numerator));
            long to = checked(derivativeRange.Start +
                (long)(((Int128)candidate.EndSample * denominator) / numerator));
            if (from >= to)
                continue;
            VisualInterval range = new(from, to);
            if (!derivativeRange.Contains(range))
                throw new ArgumentException("Candidate range extends beyond its derivative.");
            aligned.Add(new(candidate.Prompt, range));
        }
        return aligned.ToImmutable();
    }
}
