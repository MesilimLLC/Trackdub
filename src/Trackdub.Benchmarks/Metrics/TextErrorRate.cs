using System.Globalization;
using System.Text;

namespace Trackdub.Benchmarks.Metrics;

internal static class TextErrorRate
{
    public static double WordErrorRate(string reference, string candidate)
    {
        string[] referenceTokens = TokenizeWords(reference);
        string[] candidateTokens = TokenizeWords(candidate);
        if (referenceTokens.Length == 0)
        {
            return candidateTokens.Length == 0 ? 0d : 1d;
        }

        return EditDistance(referenceTokens, candidateTokens) / (double)referenceTokens.Length;
    }

    public static double CharacterErrorRate(string reference, string candidate)
    {
        Rune[] referenceRunes = ToRunes(Normalize(reference));
        Rune[] candidateRunes = ToRunes(Normalize(candidate));
        if (referenceRunes.Length == 0)
        {
            return candidateRunes.Length == 0 ? 0d : 1d;
        }

        return EditDistance(referenceRunes, candidateRunes) / (double)referenceRunes.Length;
    }

    public static double RepetitionRate(string text)
    {
        string[] tokens = TokenizeWords(text);
        if (tokens.Length < 2)
        {
            return 0d;
        }

        int repeats = 0;
        for (int index = 1; index < tokens.Length; index++)
        {
            if (tokens[index].Equals(tokens[index - 1], StringComparison.Ordinal))
            {
                repeats++;
            }
        }

        return repeats / (double)(tokens.Length - 1);
    }

    private static string[] TokenizeWords(string text) =>
        Normalize(text)
            .Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);

    private static string Normalize(string text)
    {
        string canonicalText = text.ToLowerInvariant();
        try
        {
            canonicalText = canonicalText.Normalize(NormalizationForm.FormC);
        }
        catch (ArgumentException)
        {
            // Keep malformed UTF-16 non-fatal; rune enumeration below treats invalid units as separators.
        }

        var normalized = new StringBuilder(canonicalText.Length);
        foreach (Rune rune in canonicalText.EnumerateRunes())
        {
            UnicodeCategory category = Rune.GetUnicodeCategory(rune);
            normalized.Append(Rune.IsLetterOrDigit(rune) || category is
                UnicodeCategory.NonSpacingMark or UnicodeCategory.SpacingCombiningMark or UnicodeCategory.EnclosingMark
                    ? rune.ToString()
                    : " ");
        }

        return string.Join(' ', normalized.ToString().Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries));
    }

    private static Rune[] ToRunes(string text)
    {
        var runes = new List<Rune>();
        foreach (Rune rune in text.EnumerateRunes())
        {
            runes.Add(rune);
        }

        return runes.ToArray();
    }

    private static int EditDistance<T>(IReadOnlyList<T> reference, IReadOnlyList<T> candidate)
        where T : IEquatable<T>
    {
        if (candidate.Count > reference.Count)
        {
            (reference, candidate) = (candidate, reference);
        }

        var previous = new int[candidate.Count + 1];
        var current = new int[candidate.Count + 1];
        for (int j = 0; j <= candidate.Count; j++)
        {
            previous[j] = j;
        }

        for (int i = 1; i <= reference.Count; i++)
        {
            current[0] = i;
            for (int j = 1; j <= candidate.Count; j++)
            {
                int substitutionCost = reference[i - 1].Equals(candidate[j - 1]) ? 0 : 1;
                current[j] = Math.Min(
                    Math.Min(previous[j] + 1, current[j - 1] + 1),
                    previous[j - 1] + substitutionCost);
            }

            (previous, current) = (current, previous);
        }

        return previous[candidate.Count];
    }
}
