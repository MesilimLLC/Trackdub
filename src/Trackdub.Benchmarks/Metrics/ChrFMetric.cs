using System.Text;

namespace Trackdub.Benchmarks.Metrics;

/// <summary>
/// Character n-gram F-score (chrF, Popovic 2015): the average over n-gram orders 1..6 of the
/// beta=2 F-score computed from multiset n-gram matches. Pure C#, deterministic, case-sensitive.
/// Whitespace is ignored, and orders without reference n-grams are skipped. Identical nonempty texts score 1;
/// two empty texts score 1; an empty text against a nonempty one scores 0.
/// </summary>
internal static class ChrFMetric
{
    private const int MaxOrder = 6;
    private const double Beta = 2d;

    public static double Score(string reference, string candidate)
    {
        Rune[] referenceRunes = Normalize(reference);
        Rune[] candidateRunes = Normalize(candidate);
        if (referenceRunes.Length == 0 || candidateRunes.Length == 0)
        {
            return referenceRunes.Length == candidateRunes.Length ? 1d : 0d;
        }

        double total = 0d;
        int counted = 0;
        for (int order = 1; order <= MaxOrder; order++)
        {
            string[] referenceGrams = NGrams(referenceRunes, order);
            string[] candidateGrams = NGrams(candidateRunes, order);
            if (referenceGrams.Length == 0)
            {
                continue;
            }

            int matches = MultisetMatches(referenceGrams, candidateGrams);
            double precision = candidateGrams.Length == 0 ? 0d : matches / (double)candidateGrams.Length;
            double recall = referenceGrams.Length == 0 ? 0d : matches / (double)referenceGrams.Length;
            double denominator = (Beta * Beta * precision) + recall;
            double f = denominator == 0d ? 0d : (1d + (Beta * Beta)) * precision * recall / denominator;
            total += f;
            counted++;
        }

        return counted == 0 ? 1d : total / counted;
    }

    private static Rune[] Normalize(string text)
    {
        var sanitized = new StringBuilder(text.Length);
        foreach (Rune rune in text.EnumerateRunes())
        {
            sanitized.Append(rune.ToString());
        }

        var normalized = new StringBuilder(sanitized.ToString().Normalize(NormalizationForm.FormC));
        var runes = new List<Rune>();
        foreach (Rune rune in normalized.ToString().EnumerateRunes())
        {
            if (!Rune.IsWhiteSpace(rune))
            {
                runes.Add(rune);
            }
        }

        return runes.ToArray();
    }

    private static string[] NGrams(Rune[] runes, int order)
    {
        if (runes.Length < order)
        {
            return [];
        }

        var grams = new string[runes.Length - order + 1];
        for (int index = 0; index < grams.Length; index++)
        {
            var gram = new StringBuilder();
            for (int runeIndex = index; runeIndex < index + order; runeIndex++)
            {
                gram.Append(runes[runeIndex].ToString());
            }

            grams[index] = gram.ToString();
        }

        return grams;
    }

    private static int MultisetMatches(string[] reference, string[] candidate)
    {
        var remaining = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (string gram in reference)
        {
            remaining[gram] = remaining.TryGetValue(gram, out int count) ? count + 1 : 1;
        }

        int matches = 0;
        foreach (string gram in candidate)
        {
            if (remaining.TryGetValue(gram, out int count) && count > 0)
            {
                matches++;
                remaining[gram] = count - 1;
            }
        }

        return matches;
    }
}
