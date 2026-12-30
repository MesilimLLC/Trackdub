using Trackdub.Contracts.Pipeline;
using Trackdub.Domain.VisualTracking;
using Trackdub.Domain.Speakers;

namespace Trackdub.Application.SemanticPrompts;

/// <summary>Both evidence snapshots must already be verified against the exact audio/source
/// mapping by their producer. Labels or captions alone are not speaker identity evidence.</summary>
public sealed record SemanticAnchorAudioClockEvidence(Guid RevisionId, VisualSourceKey Source, Guid SpeakerId,
    VisualInterval AudioSourceRange, string SourceAudioSha256, long SampleCount48Khz,
    string DiarizationEvidenceSha256, string SpeechEvidenceSha256,
    IReadOnlyList<SpeakerTurn> Turns, IReadOnlyList<SpeechRegion> SpeechRegions);

/// <summary>Positive anchors are intersections of stable diarized speaker activity,
/// independent speech evidence (VAD/ASR), and the persisted speaker/visual map.
/// No negative anchor is inferred from silence, missing metadata, or a visual caption.</summary>
public static class SemanticTemporalAnchorPlanner
{
    /// <summary>Adapts pipeline VAD/ASR regions and stable diarization turns expressed in
    /// seconds relative to the verified input audio origin. Only high-confidence turns
    /// can produce automatic anchor candidates; uncertain gaps remain null.</summary>
    public static StemSeparationTemporalPrompt PlanFromAudioClock(VisualMapRevision revision, SemanticAnchorAudioClockEvidence evidence)
    {
        ArgumentNullException.ThrowIfNull(revision);
        ArgumentNullException.ThrowIfNull(evidence);
        if (evidence.RevisionId != revision.Id || revision.Map.Source != evidence.Source ||
            evidence.DiarizationEvidenceSha256 is not { Length: 64 } || !evidence.DiarizationEvidenceSha256.All(char.IsAsciiHexDigit) ||
            evidence.SpeechEvidenceSha256 is not { Length: 64 } || !evidence.SpeechEvidenceSha256.All(char.IsAsciiHexDigit) ||
            evidence.Turns is null || evidence.SpeechRegions is null)
        {
            throw new ArgumentException("Audio-clock evidence is missing provenance or belongs to a different revision.");
        }
        revision.Map.Validate();
        VisualInterval? Map(double start, double end)
        {
            if (!double.IsFinite(start) || !double.IsFinite(end) || start < 0 || end < start ||
                end > evidence.SampleCount48Khz / 48000d)
            {
                throw new ArgumentException("Audio-clock evidence contains an invalid interval.");
            }
            decimal scale = (decimal)evidence.Source.TimeBaseDenominator / evidence.Source.TimeBaseNumerator;
            long first = checked(evidence.AudioSourceRange.Start + (long)Math.Ceiling((decimal)start * scale));
            long last = checked(evidence.AudioSourceRange.Start + (long)Math.Floor((decimal)end * scale));
            return first < last ? new VisualInterval(first, last) : null;
        }

        var speakers = new List<SourceSpeakerActivity>();
        foreach (var turn in evidence.Turns)
        {
            if (turn.ProjectId != evidence.Source.ProjectId)
            {
                throw new ArgumentException("Diarization belongs to a different project.");
            }
            var range = Map(turn.StartSeconds, turn.EndSeconds);
            if (range is VisualInterval sourceRange && turn.Confidence is >= .8 and <= 1)
            {
                speakers.Add(new(turn.SpeakerId, sourceRange, turn.HasOverlap, evidence.DiarizationEvidenceSha256));
            }
        }
        var speech = new List<VisualInterval>();
        foreach (var region in evidence.SpeechRegions)
        {
            if (Map(region.StartSeconds, region.EndSeconds) is VisualInterval range)
            {
                speech.Add(range);
            }
        }
        return Plan(revision, evidence.Source, evidence.SpeakerId, evidence.AudioSourceRange,
            evidence.SourceAudioSha256, evidence.SampleCount48Khz, speakers, speech);
    }

    public static StemSeparationTemporalPrompt Plan(VisualMapRevision revision, VisualSourceKey expectedSource,
        Guid speakerId, VisualInterval audioSourceRange, string audioSha256, long sampleCount48Khz,
        IReadOnlyList<SourceSpeakerActivity> speakerEvidence, IReadOnlyList<VisualInterval> speechEvidence)
    {
        ArgumentNullException.ThrowIfNull(revision);
        ArgumentNullException.ThrowIfNull(expectedSource);
        ArgumentNullException.ThrowIfNull(speakerEvidence);
        ArgumentNullException.ThrowIfNull(speechEvidence);
        revision.Map.Validate();
        if (revision.Id == Guid.Empty || speakerId == Guid.Empty || revision.Map.Source != expectedSource ||
            audioSha256 is not { Length: 64 } || !audioSha256.All(char.IsAsciiHexDigit) ||
            sampleCount48Khz <= 0 || sampleCount48Khz > int.MaxValue)
        {
            throw new ArgumentException("Temporal evidence must match the source, audio derivative, and map revision.");
        }
        var media = new VisualInterval(expectedSource.OriginPts, checked(expectedSource.OriginPts + expectedSource.DurationPts));
        if (!media.Contains(audioSourceRange) || !speakerEvidence.All(x => x.SpeakerId != Guid.Empty &&
            media.Contains(x.Range) && x.EvidenceSha256 is { Length: 64 } && x.EvidenceSha256.All(char.IsAsciiHexDigit)) ||
            !speechEvidence.All(media.Contains))
        {
            throw new ArgumentException("Temporal evidence contains an invalid original-source interval.");
        }
        Int128 scale = (Int128)expectedSource.TimeBaseNumerator * 48000;
        var divisor = expectedSource.TimeBaseDenominator;
        Int128 duration = ((Int128)audioSourceRange.End - audioSourceRange.Start) * scale;
        if (duration != (Int128)sampleCount48Khz * divisor)
        {
            throw new ArgumentException("Audio derivative duration must exactly match the declared source range on the 48 kHz clock.");
        }

        var positives = new List<StemSeparationAnchor>();
        foreach (var activity in revision.Map.Activity.Where(x => x.SpeakerId == speakerId &&
                     x.Status is ActivityStatus.Visible or ActivityStatus.OffScreen or ActivityStatus.Overlap))
        {
            foreach (var diarization in speakerEvidence.Where(x => x.SpeakerId == speakerId && x.Range.Intersects(activity.Range)))
            {
                foreach (var speech in speechEvidence.Where(x => x.Intersects(activity.Range) && x.Intersects(diarization.Range)))
                {
                    long start = Math.Max(audioSourceRange.Start, Math.Max(activity.Range.Start, Math.Max(diarization.Range.Start, speech.Start)));
                    long end = Math.Min(audioSourceRange.End, Math.Min(activity.Range.End, Math.Min(diarization.Range.End, speech.End)));
                    var span = new VisualInterval(start, end);
                    if (start >= end || revision.Map.Activity.Any(x => x.SpeakerId == speakerId &&
                        x.Range.Intersects(span) && (x.Status == ActivityStatus.Uncertain || x.TrackId != activity.TrackId)))
                    {
                        continue;
                    }
                    if (activity.Status != ActivityStatus.OffScreen &&
                        (activity.TrackId is not Guid track ||
                            !VisualConditioningResolver.Covers(revision.Map.Bindings
                                .Where(b => b.SpeakerId == speakerId && b.TrackId == track &&
                                    b.Status == BindingStatus.Confirmed)
                                .Select(b => b.Range), span) ||
                            revision.Map.Bindings.Any(b => b.SpeakerId == speakerId && b.TrackId != track &&
                                b.Status == BindingStatus.Confirmed && b.Range.Intersects(span))))
                    {
                        continue;
                    }

                    // Inward rounding: never manufacture evidence outside the source interval.
                    long first = checked((long)(((((Int128)start - audioSourceRange.Start) * scale) + divisor - 1) / divisor));
                    long last = checked((long)((((Int128)end - audioSourceRange.Start) * scale) / divisor));
                    if (first < last)
                    {
                        positives.Add(new(first, last, StemSeparationAnchorKind.Include));
                    }
                }
            }
        }

        var merged = new List<StemSeparationAnchor>();
        foreach (var span in positives.OrderBy(x => x.StartSample48Khz))
        {
            if (merged.Count > 0 && span.StartSample48Khz <= merged[^1].EndSample48Khz)
            {
                merged[^1] = merged[^1] with { EndSample48Khz = Math.Max(merged[^1].EndSample48Khz, span.EndSample48Khz) };
            }
            else
            {
                merged.Add(span);
            }
        }
        return new(audioSha256, sampleCount48Khz, merged.ToArray(), revision.Id);
    }
}
