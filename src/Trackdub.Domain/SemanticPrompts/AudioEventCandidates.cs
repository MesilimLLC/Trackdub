using System.Collections.Immutable;

namespace Trackdub.Domain.SemanticPrompts;

/// <summary>One model score window on the 16 kHz derivative clock; scores are not calibrated probabilities.</summary>
public sealed record AudioEventScoreWindow(int StartSample, int EndSample, ImmutableDictionary<string, float> Scores);

/// <summary>Bound to the source and exact normalized mono derivative; timestamps are derivative-relative, not media PTS.</summary>
public sealed record AudioEventTaggingEvidence(string SourceSha256, string AudioInputSha256, string ModelId,
    string Revision, int TotalSamples, ImmutableArray<AudioEventScoreWindow> Windows);

/// <summary>A positive coarse event proposal; never an identity, negative anchor, or proof of an exact boundary.</summary>
public sealed record AudioEventCandidate(string Label, string Prompt, int StartSample, int EndSample, float PeakScore);
public sealed record AudioEventCandidateSet(string SourceSha256, string AudioInputSha256, string ModelId, string Revision,
    int ObservedStartSample, int ObservedEndSample, bool Calibrated, ImmutableArray<AudioEventCandidate> Candidates)
{
    public const string Recipe = "audio-event-window-3s-hop1s-dev-v1";
}

/// <summary>Conservative developer proposal policy for CED-like multilabel scores. It never authorizes extraction.</summary>
public static class AudioEventCandidatePlanner
{
    public const int SampleRate = 16000;
    public const int WindowSamples = 3 * SampleRate;
    public const int HopSamples = SampleRate;
    public const int MaximumSamples = 600 * SampleRate;
    private static readonly (string Label, string Prompt, float Start, float Continue)[] Rules =
    [
        ("Speech", "speech", .35f, .20f),
        ("Music", "music", .35f, .20f),
        ("Singing", "singing", .50f, .35f),
        ("Laughter", "laughter", .50f, .35f),
        ("Applause", "applause", .50f, .35f),
        ("Bark", "dog barking", .50f, .35f),
        ("Siren", "siren", .50f, .35f),
        ("Door", "door opening or closing", .50f, .35f),
        ("Knock", "knocking", .50f, .35f),
        ("Thunder", "thunder", .50f, .35f),
        ("Rain", "rain", .50f, .35f),
        ("Wind", "wind", .50f, .35f),
        ("Vehicle", "vehicle noise", .50f, .35f),
        ("Computer keyboard", "keyboard typing", .50f, .35f)
    ];

    public static AudioEventCandidateSet Derive(AudioEventTaggingEvidence evidence)
    {
        ArgumentNullException.ThrowIfNull(evidence);
        if (!SemanticPromptPlanner.IsHash(evidence.SourceSha256) || !SemanticPromptPlanner.IsHash(evidence.AudioInputSha256) ||
            string.IsNullOrWhiteSpace(evidence.ModelId) || evidence.ModelId.Length > 256 ||
            string.IsNullOrWhiteSpace(evidence.Revision) || evidence.Revision.Length > 256 ||
            evidence.TotalSamples is < 0 or > MaximumSamples || evidence.Windows.IsDefault)
            throw new ArgumentException("Invalid audio event provenance or size.", nameof(evidence));

        int expectedCount = evidence.TotalSamples < WindowSamples
            ? 0 : ((evidence.TotalSamples - WindowSamples) / HopSamples) + 1;
        if (evidence.Windows.Length != expectedCount)
            throw new ArgumentException("Audio event window grid is incomplete.", nameof(evidence));

        for (int i = 0; i < expectedCount; i++)
        {
            AudioEventScoreWindow window = evidence.Windows[i];
            if (window is null || window.StartSample != i * HopSamples ||
                window.EndSample != window.StartSample + WindowSamples || window.Scores is null ||
                window.Scores.Count > 527 || !window.Scores.ContainsKey("Speech") || !window.Scores.ContainsKey("Music") ||
                window.Scores.Any(pair => string.IsNullOrWhiteSpace(pair.Key) || pair.Key.Length > 128 ||
                    !float.IsFinite(pair.Value) || pair.Value is < 0f or > 1f))
                throw new ArgumentException("Invalid or unbounded audio event score window.", nameof(evidence));
        }

        var candidates = ImmutableArray.CreateBuilder<AudioEventCandidate>();
        // Weak child scores never override the broad speech parent or claim speaker gender/identity.
        foreach (var rule in Rules)
        {
            int? pending = null, start = null;
            int end = 0;
            float pendingScore = 0, peak = 0;
            foreach (AudioEventScoreWindow window in evidence.Windows)
            {
                int centerCellStart = window.StartSample + HopSamples;
                int centerCellEnd = centerCellStart + HopSamples;
                bool present = window.Scores.TryGetValue(rule.Label, out float score);
                if (start is int candidateStart)
                {
                    if (present && score >= rule.Continue)
                    {
                        end = centerCellEnd;
                        peak = Math.Max(peak, score);
                    }
                    else
                    {
                        candidates.Add(new(rule.Label, rule.Prompt, candidateStart, end, peak));
                        start = null;
                        pending = null;
                    }
                }
                else if (present && score >= rule.Start)
                {
                    if (pending is int previous && previous + HopSamples == centerCellStart)
                    {
                        start = previous;
                        end = centerCellEnd;
                        peak = Math.Max(pendingScore, score);
                        pending = null;
                    }
                    else
                    {
                        pending = centerCellStart;
                        pendingScore = score;
                    }
                }
                else
                {
                    pending = null;
                }
            }
            if (start is int finalStart)
                candidates.Add(new(rule.Label, rule.Prompt, finalStart, end, peak));
        }

        int observedStart = expectedCount == 0 ? 0 : HopSamples;
        int observedEnd = expectedCount == 0 ? 0 : evidence.Windows[^1].EndSample - HopSamples;
        return new(evidence.SourceSha256, evidence.AudioInputSha256, evidence.ModelId, evidence.Revision,
            observedStart, observedEnd, false, candidates.ToImmutable());
    }
}
