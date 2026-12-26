namespace Trackdub.Benchmarks.Metrics;

public sealed record DiarizationTurn(
    string SpeakerId,
    double StartSeconds,
    double EndSeconds);

public sealed record DiarizationEvaluationResult(
    double DiarizationErrorRate,
    double MissedSpeechRate,
    double FalseAlarmRate,
    double SpeakerConfusionRate,
    double TotalReferenceSpeechSeconds,
    int ReferenceSpeakerCount,
    int HypothesisSpeakerCount,
    string QualityEvidenceScope);

/// <summary>
/// Computes Diarization Error Rate (DER = (missed + falseAlarm + confusion) / referenceSpeech)
/// with optimal 1-to-1 speaker label alignment over piecewise-constant intervals.
/// </summary>
public static class DiarizationErrorRate
{
    public const string MultiSpeakerScope = "multi_speaker_der";
    public const string SingleSpeakerLimitedScope = "single_speaker_limited_evidence";

    public static DiarizationEvaluationResult Evaluate(
        IReadOnlyList<DiarizationTurn> referenceTurns,
        IReadOnlyList<DiarizationTurn> hypothesisTurns)
    {
        ArgumentNullException.ThrowIfNull(referenceTurns);
        ArgumentNullException.ThrowIfNull(hypothesisTurns);

        DiarizationTurn[] refs = referenceTurns
            .Where(static t => t.EndSeconds > t.StartSeconds && !string.IsNullOrWhiteSpace(t.SpeakerId))
            .ToArray();
        DiarizationTurn[] hyps = hypothesisTurns
            .Where(static t => t.EndSeconds > t.StartSeconds && !string.IsNullOrWhiteSpace(t.SpeakerId))
            .ToArray();

        string[] refSpeakers = refs.Select(static t => t.SpeakerId.Trim()).Distinct(StringComparer.Ordinal).OrderBy(static s => s, StringComparer.Ordinal).ToArray();
        string[] hypSpeakers = hyps.Select(static t => t.SpeakerId.Trim()).Distinct(StringComparer.Ordinal).OrderBy(static s => s, StringComparer.Ordinal).ToArray();

        string scope = refSpeakers.Length >= 2 ? MultiSpeakerScope : SingleSpeakerLimitedScope;

        var boundaries = new SortedSet<double>();
        foreach (DiarizationTurn t in refs)
        {
            boundaries.Add(t.StartSeconds);
            boundaries.Add(t.EndSeconds);
        }
        foreach (DiarizationTurn t in hyps)
        {
            boundaries.Add(t.StartSeconds);
            boundaries.Add(t.EndSeconds);
        }

        if (boundaries.Count < 2 || refs.Length == 0)
        {
            return new DiarizationEvaluationResult(
                DiarizationErrorRate: 0.0,
                MissedSpeechRate: 0.0,
                FalseAlarmRate: 0.0,
                SpeakerConfusionRate: 0.0,
                TotalReferenceSpeechSeconds: 0.0,
                ReferenceSpeakerCount: refSpeakers.Length,
                HypothesisSpeakerCount: hypSpeakers.Length,
                QualityEvidenceScope: scope);
        }

        double[] pts = boundaries.ToArray();
        var refIdx = refSpeakers.Select((s, i) => (s, i)).ToDictionary(x => x.s, x => x.i, StringComparer.Ordinal);
        var hypIdx = hypSpeakers.Select((s, i) => (s, i)).ToDictionary(x => x.s, x => x.i, StringComparer.Ordinal);
        double[,] overlapMatrix = new double[refSpeakers.Length, hypSpeakers.Length];

        double totalRefSpeech = 0.0;
        double missed = 0.0;
        double falseAlarm = 0.0;
        var intervalPairs = new List<(double Duration, int[] RefActive, int[] HypActive)>(pts.Length - 1);

        for (int i = 0; i < pts.Length - 1; i++)
        {
            double a = pts[i];
            double b = pts[i + 1];
            double dur = b - a;
            if (dur <= 1e-9)
            {
                continue;
            }

            int[] activeRef = refs
                .Where(t => t.StartSeconds <= a + 1e-9 && t.EndSeconds >= b - 1e-9)
                .Select(t => refIdx[t.SpeakerId.Trim()])
                .Distinct()
                .ToArray();
            int[] activeHyp = hyps
                .Where(t => t.StartSeconds <= a + 1e-9 && t.EndSeconds >= b - 1e-9)
                .Select(t => hypIdx[t.SpeakerId.Trim()])
                .Distinct()
                .ToArray();

            int nRef = activeRef.Length;
            int nHyp = activeHyp.Length;
            totalRefSpeech += dur * nRef;

            if (nRef > nHyp)
            {
                missed += dur * (nRef - nHyp);
            }
            else if (nHyp > nRef)
            {
                falseAlarm += dur * (nHyp - nRef);
            }

            foreach (int r in activeRef)
            {
                foreach (int h in activeHyp)
                {
                    overlapMatrix[r, h] += dur;
                }
            }

            if (nRef > 0 && nHyp > 0)
            {
                intervalPairs.Add((dur, activeRef, activeHyp));
            }
        }

        if (totalRefSpeech <= 1e-9)
        {
            return new DiarizationEvaluationResult(
                DiarizationErrorRate: 0.0,
                MissedSpeechRate: 0.0,
                FalseAlarmRate: 0.0,
                SpeakerConfusionRate: 0.0,
                TotalReferenceSpeechSeconds: 0.0,
                ReferenceSpeakerCount: refSpeakers.Length,
                HypothesisSpeakerCount: hypSpeakers.Length,
                QualityEvidenceScope: scope);
        }

        int[] mapping = ComputeBestMapping(overlapMatrix, refSpeakers.Length, hypSpeakers.Length);
        double matchedCorrect = 0.0;
        double minOverlapSum = 0.0;
        foreach ((double dur, int[] activeRef, int[] activeHyp) in intervalPairs)
        {
            minOverlapSum += dur * Math.Min(activeRef.Length, activeHyp.Length);
            foreach (int r in activeRef)
            {
                int mappedHyp = mapping[r];
                if (mappedHyp >= 0 && activeHyp.Contains(mappedHyp))
                {
                    matchedCorrect += dur;
                }
            }
        }

        double confusion = Math.Max(0.0, minOverlapSum - matchedCorrect);
        double missedRate = missed / totalRefSpeech;
        double falseAlarmRate = falseAlarm / totalRefSpeech;
        double confusionRate = confusion / totalRefSpeech;
        double der = (missed + falseAlarm + confusion) / totalRefSpeech;

        return new DiarizationEvaluationResult(
            DiarizationErrorRate: Math.Round(der, 6),
            MissedSpeechRate: Math.Round(missedRate, 6),
            FalseAlarmRate: Math.Round(falseAlarmRate, 6),
            SpeakerConfusionRate: Math.Round(confusionRate, 6),
            TotalReferenceSpeechSeconds: Math.Round(totalRefSpeech, 6),
            ReferenceSpeakerCount: refSpeakers.Length,
            HypothesisSpeakerCount: hypSpeakers.Length,
            QualityEvidenceScope: scope);
    }

    public static IReadOnlyList<DiarizationTurn> ParseRttm(string rttmContent, string? recordingId = null)
    {
        if (string.IsNullOrWhiteSpace(rttmContent))
        {
            return [];
        }

        var turns = new List<DiarizationTurn>();
        var seenRecordingIds = new HashSet<string>(StringComparer.Ordinal);
        foreach (string rawLine in rttmContent.Split('\n', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            if (rawLine.StartsWith('#'))
            {
                continue;
            }

            string[] parts = rawLine.Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length < 8 || !string.Equals(parts[0], "SPEAKER", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            string rowRecordingId = parts[1];
            seenRecordingIds.Add(rowRecordingId);
            if (!string.IsNullOrWhiteSpace(recordingId) &&
                !string.Equals(rowRecordingId, recordingId, StringComparison.Ordinal))
            {
                continue;
            }

            if (double.TryParse(parts[3], System.Globalization.CultureInfo.InvariantCulture, out double start) &&
                double.TryParse(parts[4], System.Globalization.CultureInfo.InvariantCulture, out double dur) &&
                dur > 0)
            {
                turns.Add(new DiarizationTurn(parts[7], start, start + dur));
            }
        }

        if (string.IsNullOrWhiteSpace(recordingId) && seenRecordingIds.Count > 1)
        {
            throw new InvalidDataException(
                $"RTTM content contains {seenRecordingIds.Count} distinct recording IDs ({string.Join(", ", seenRecordingIds.Take(5))}); specify a recording ID or provide a single-recording RTTM file.");
        }

        return turns;
    }

    private static int[] ComputeBestMapping(double[,] overlapMatrix, int refCount, int hypCount)
    {
        int[] best = Enumerable.Repeat(-1, refCount).ToArray();
        if (refCount == 0 || hypCount == 0)
        {
            return best;
        }

        // Exact Hungarian (Kuhn-Munkres) maximum-weight bipartite matching for all speaker counts.
        int n = Math.Max(refCount, hypCount);
        double maxWeight = 0.0;
        for (int r = 0; r < refCount; r++)
        {
            for (int h = 0; h < hypCount; h++)
            {
                if (overlapMatrix[r, h] > maxWeight)
                {
                    maxWeight = overlapMatrix[r, h];
                }
            }
        }

        double[] u = new double[n + 1];
        double[] v = new double[n + 1];
        int[] p = new int[n + 1];
        int[] way = new int[n + 1];

        for (int i = 1; i <= n; i++)
        {
            p[0] = i;
            int j0 = 0;
            double[] minv = new double[n + 1];
            Array.Fill(minv, double.PositiveInfinity);
            bool[] used = new bool[n + 1];

            do
            {
                used[j0] = true;
                int i0 = p[j0];
                double delta = double.PositiveInfinity;
                int j1 = 0;

                for (int j = 1; j <= n; j++)
                {
                    if (used[j])
                    {
                        continue;
                    }

                    double weight = (i0 - 1 < refCount && j - 1 < hypCount)
                        ? overlapMatrix[i0 - 1, j - 1]
                        : 0.0;
                    double cur = (maxWeight - weight) - u[i0] - v[j];
                    if (cur < minv[j])
                    {
                        minv[j] = cur;
                        way[j] = j0;
                    }

                    if (minv[j] < delta)
                    {
                        delta = minv[j];
                        j1 = j;
                    }
                }

                for (int j = 0; j <= n; j++)
                {
                    if (used[j])
                    {
                        u[p[j]] += delta;
                        v[j] -= delta;
                    }
                    else
                    {
                        minv[j] -= delta;
                    }
                }

                j0 = j1;
            }
            while (p[j0] != 0);

            do
            {
                int j1 = way[j0];
                p[j0] = p[j1];
                j0 = j1;
            }
            while (j0 != 0);
        }

        for (int j = 1; j <= n; j++)
        {
            int r = p[j] - 1;
            int h = j - 1;
            if (r >= 0 && r < refCount && h >= 0 && h < hypCount && overlapMatrix[r, h] > 0.0)
            {
                best[r] = h;
            }
        }

        return best;
    }
}
