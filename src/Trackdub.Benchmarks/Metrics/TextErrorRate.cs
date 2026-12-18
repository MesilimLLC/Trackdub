using System.Globalization;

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
        char[] referenceChars = Normalize(reference).ToCharArray();
        char[] candidateChars = Normalize(candidate).ToCharArray();
        if (referenceChars.Length == 0)
        {
            return candidateChars.Length == 0 ? 0d : 1d;
        }

        return EditDistance(referenceChars, candidateChars) / (double)referenceChars.Length;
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
        var chars = text
            .ToLowerInvariant()
            .Select(character => char.IsLetterOrDigit(character) || char.GetUnicodeCategory(character) is
                UnicodeCategory.NonSpacingMark or UnicodeCategory.SpacingCombiningMark or UnicodeCategory.EnclosingMark
                    ? character
                    : ' ')
            .ToArray();
        return string.Join(' ', new string(chars).Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries));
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
