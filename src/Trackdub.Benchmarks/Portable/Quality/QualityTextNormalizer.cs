using System.Globalization;
using System.Text;

namespace Trackdub.Benchmarks.Portable.Quality;

/// <summary>Exact edit-distance breakdown for word or character error rate scoring.</summary>
public sealed record TextAlignmentCounts(
    int Substitutions,
    int Deletions,
    int Insertions,
    int ReferenceCount,
    int CandidateCount,
    double? ErrorRate,
    int SilenceHallucinationCount);

/// <summary>
/// Versioned text normalizer and exact S/D/I edit-distance aligner for Quality Evaluation Corpus v1.
/// Preserves Unicode NFC, invariant lowercase, letters, digits, and combining marks while converting
/// punctuation and whitespace to single spaces. Silence references (<c>ReferenceCount == 0</c>) yield
/// <c>ErrorRate = null</c> with explicit <c>SilenceHallucinationCount</c> rather than a synthetic 0 WER.
/// </summary>
public static class QualityTextNormalizer
{
    public const string Version = "trackdub-norm-v1";

    public static string Normalize(string? text)
    {
        if (string.IsNullOrEmpty(text))
        {
            return string.Empty;
        }

        var sanitized = new StringBuilder(text.Length);
        foreach (Rune rune in text.EnumerateRunes())
        {
            sanitized.Append(rune);
        }

        string canonical = sanitized.ToString().Normalize(NormalizationForm.FormC).ToLowerInvariant();
        var normalized = new StringBuilder(canonical.Length);
        foreach (Rune rune in canonical.EnumerateRunes())
        {
            UnicodeCategory category = Rune.GetUnicodeCategory(rune);
            if (Rune.IsLetterOrDigit(rune) || category is
                UnicodeCategory.NonSpacingMark or
                UnicodeCategory.SpacingCombiningMark or
                UnicodeCategory.EnclosingMark)
            {
                normalized.Append(rune);
            }
            else
            {
                normalized.Append(' ');
            }
        }

        return string.Join(' ', normalized.ToString().Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries));
    }

    public static string[] TokenizeWords(string? text) =>
        Normalize(text).Split(' ', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries);

    public static Rune[] ToRunes(string? text)
    {
        string normalized = Normalize(text);
        var runes = new List<Rune>(normalized.Length);
        foreach (Rune rune in normalized.EnumerateRunes())
        {
            runes.Add(rune);
        }

        return runes.ToArray();
    }

    public static TextAlignmentCounts ComputeWordAlignment(string? reference, string? candidate) =>
        ComputeAlignment(TokenizeWords(reference), TokenizeWords(candidate));

    public static TextAlignmentCounts ComputeCharacterAlignment(string? reference, string? candidate) =>
        ComputeAlignment(ToRunes(reference), ToRunes(candidate));

    private static TextAlignmentCounts ComputeAlignment<T>(IReadOnlyList<T> reference, IReadOnlyList<T> candidate)
        where T : IEquatable<T>
    {
        int n = reference.Count;
        int m = candidate.Count;

        if (n == 0)
        {
            return new TextAlignmentCounts(
                Substitutions: 0,
                Deletions: 0,
                Insertions: m,
                ReferenceCount: 0,
                CandidateCount: m,
                ErrorRate: null,
                SilenceHallucinationCount: m);
        }

        // Standard Levenshtein DP with backtrace for exact S/D/I counts.
        int[,] dp = new int[n + 1, m + 1];
        for (int i = 0; i <= n; i++)
        {
            dp[i, 0] = i;
        }
        for (int j = 0; j <= m; j++)
        {
            dp[0, j] = j;
        }

        for (int i = 1; i <= n; i++)
        {
            for (int j = 1; j <= m; j++)
            {
                int subCost = reference[i - 1].Equals(candidate[j - 1]) ? 0 : 1;
                int sub = dp[i - 1, j - 1] + subCost;
                int del = dp[i - 1, j] + 1;
                int ins = dp[i, j - 1] + 1;
                dp[i, j] = Math.Min(sub, Math.Min(del, ins));
            }
        }

        int substitutions = 0;
        int deletions = 0;
        int insertions = 0;
        int row = n;
        int col = m;
        while (row > 0 || col > 0)
        {
            if (row > 0 && col > 0)
            {
                int subCost = reference[row - 1].Equals(candidate[col - 1]) ? 0 : 1;
                if (dp[row, col] == dp[row - 1, col - 1] + subCost)
                {
                    if (subCost == 1)
                    {
                        substitutions++;
                    }
                    row--;
                    col--;
                    continue;
                }
            }

            if (row > 0 && dp[row, col] == dp[row - 1, col] + 1)
            {
                deletions++;
                row--;
            }
            else
            {
                insertions++;
                col--;
            }
        }

        double errorRate = (substitutions + deletions + insertions) / (double)n;
        return new TextAlignmentCounts(
            Substitutions: substitutions,
            Deletions: deletions,
            Insertions: insertions,
            ReferenceCount: n,
            CandidateCount: m,
            ErrorRate: Math.Round(errorRate, 6),
            SilenceHallucinationCount: 0);
    }
}
