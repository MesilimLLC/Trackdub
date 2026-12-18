using System.Text.RegularExpressions;

namespace Trackdub.Inference.Onnx.Madlad;

/// <summary>
/// Splits a transcript segment into sentences so each is translated on its own. MADLAD stops early on
/// long multi-sentence inputs and silently drops sentences, so the segment is translated piecewise
/// and rejoined; segment timing is unchanged.
/// </summary>
internal static partial class MadladSentenceSplitter
{
    private const int MinPieceLength = 12;
    private const int MinCompactPieceLength = 4;

    private static readonly HashSet<string> NonTerminalAbbreviations = new(StringComparer.OrdinalIgnoreCase)
    {
        "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "vs.", "etc.", "e.g.", "i.e.", "no.", "u.s.",
        "a.m.", "p.m.", "mme.", "mlle.", "mm.", "sra.", "srta.", "dra.", "lic.", "ing.", "sres.", "z.b.", "bzw.", "nr.", "ca.",
    };

    private static readonly HashSet<string> LabelWords = new(StringComparer.OrdinalIgnoreCase)
    {
        "plan", "option", "section", "answer", "part", "group", "type", "class", "appendix", "figure", "table",
        "step", "grade", "exhibit", "vitamin", "hepatitis", "point", "item", "level", "team", "phase", "room",
    };

    private static readonly HashSet<string> NameIntroducers = new(StringComparer.OrdinalIgnoreCase) { "by", "with" };

    private static readonly char[] ClosingPunctuation = ['"', '\'', '”', '’', '»', '」', '』', '）', ')', ']'];
    private static readonly char[] OpeningPunctuation = ['"', '\'', '“', '‘', '«', '「', '『', '（', '(', '['];

    // A boundary follows a sentence terminator plus any closing quote or bracket, then whitespace and the
    // start of the next sentence. Caseless scripts (Hangul, Arabic, Hebrew, Devanagari) have no uppercase
    // letters, so any letter of those scripts may start a sentence. CJK terminators need no whitespace, but
    // a closing quote or bracket after them stays with the sentence it closes. ASCII quotes do not show
    // whether they open or close, so ReattachClosingQuotes decides those.
    [GeneratedRegex(
        @"(?<=[.!?…؟।][""'”’»)\]]*)\s+(?=[\p{Lu}\p{Lo}""'“‘«¿¡(\d])|(?<=[。！？][”’」』）)]*)(?![”’」』）)])",
        RegexOptions.CultureInvariant)]
    private static partial Regex Boundary();

    internal static IReadOnlyList<string> Split(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return [];
        }

        var pieces = new List<string>();
        var current = string.Empty;
        foreach (string raw in ReattachClosingQuotes(Boundary().Split(text.Trim())))
        {
            string part = raw.Trim();
            if (part.Length == 0)
            {
                continue;
            }

            current = current.Length == 0 ? part : current + Separator(current, part) + part;
            if (!EndsWithAbbreviation(current) && current.Length >= MinLength(current))
            {
                pieces.Add(current);
                current = string.Empty;
            }
        }

        if (current.Length > 0)
        {
            if (pieces.Count > 0)
            {
                pieces[^1] = pieces[^1] + Separator(pieces[^1], current) + current;
            }
            else
            {
                pieces.Add(current);
            }
        }

        return pieces;
    }

    internal static string Join(IReadOnlyList<string> translatedPieces, string targetLanguageTag)
    {
        string separator = IsUnspacedTarget(targetLanguageTag) ? string.Empty : " ";
        return string.Join(separator, translatedPieces.Where(static piece => !string.IsNullOrWhiteSpace(piece)));
    }

    internal static bool IsUnspacedTarget(string targetLanguageTag) =>
        LanguageCode(targetLanguageTag) is "zh" or "ja";

    // Targets whose text is naturally much shorter than the English source, so a short output is not a sign
    // of dropped sentences. Korean is space-separated, so it is compact but not unspaced.
    internal static bool IsCompactTarget(string targetLanguageTag) =>
        LanguageCode(targetLanguageTag) is "zh" or "ja" or "ko" or "th";

    // Tags look like "<2es>" or "<2zh_Hant>"; the code is the part before any region or script suffix.
    private static string LanguageCode(string targetLanguageTag)
    {
        string code = targetLanguageTag.Trim().TrimStart('<').TrimEnd('>');
        if (code.StartsWith('2'))
        {
            code = code[1..];
        }

        int end = code.IndexOfAny(['_', '-']);
        return (end < 0 ? code : code[..end]).ToLowerInvariant();
    }

    private static int MinLength(string piece) => ContainsCompactScript(piece) ? MinCompactPieceLength : MinPieceLength;

    private static bool ContainsCompactScript(string value) =>
        value.Any(static c => c is (>= '\u3040' and <= '\u9fff') or (>= '\uac00' and <= '\ud7af'));

    private static string[] ReattachClosingQuotes(string[] parts)
    {
        for (int i = 1; i < parts.Length; i++)
        {
            while (parts[i].Length > 0 && ClosesPrevious(parts[i - 1], parts[i][0]))
            {
                parts[i - 1] += parts[i][0];
                parts[i] = parts[i][1..];
            }
        }

        return parts;
    }

    private static bool ClosesPrevious(string previous, char next) => next switch
    {
        '"' or '\'' => previous.TrimEnd(ClosingPunctuation) is [.., '。' or '！' or '？']
            && previous.Count(c => c == next) % 2 == 1,
        '”' or '’' or '」' or '』' or '）' or ')' => true,
        _ => false,
    };

    private static string Separator(string left, string right)
    {
        string before = left.TrimEnd(ClosingPunctuation);
        string after = right.TrimStart(OpeningPunctuation);
        return before.Length > 0 && after.Length > 0 && IsUnspacedChar(before[^1]) && IsUnspacedChar(after[0])
            ? string.Empty
            : " ";
    }

    private static bool IsUnspacedChar(char c) => c is (>= '\u3000' and <= '\u9fff') or (>= '\uff00' and <= '\uffef');

    private static bool EndsWithAbbreviation(string value)
    {
        string[] words = value.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        string last = words[^1].TrimStart(OpeningPunctuation);

        // "M." is the French title, which follows ordinary lowercase words.
        return NonTerminalAbbreviations.Contains(last)
            || last == "M."
            || (IsSingleLetter(last) && words.Length > 1 && IsNameContext(words[^2].TrimStart(OpeningPunctuation)));
    }

    private static bool IsSingleLetter(string word) => word.Length == 2 && char.IsUpper(word[0]) && word[1] == '.';

    // A single letter is an initial after part of a name ("John F.", "J. K.", "by J."), and otherwise a label
    // that can end a sentence ("the answer is A.", "Plan B.").
    private static bool IsNameContext(string previousWord) =>
        IsSingleLetter(previousWord)
        || NameIntroducers.Contains(previousWord)
        || (char.IsUpper(previousWord.FirstOrDefault())
            && char.IsLetter(previousWord[^1])
            && !LabelWords.Contains(previousWord));
}
