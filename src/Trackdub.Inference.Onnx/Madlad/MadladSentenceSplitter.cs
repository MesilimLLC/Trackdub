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

    // A boundary follows a sentence terminator plus any closing quote or bracket, then whitespace and the
    // start of the next sentence. Caseless scripts (Hangul, Arabic, Hebrew, Devanagari) have no uppercase
    // letters, so any letter of those scripts may start a sentence. CJK terminators need no whitespace, but
    // a closing quote or bracket after them stays with the sentence it closes.
    [GeneratedRegex(
        @"(?<=[.!?…؟।][""'”’»)\]]*)\s+(?=[\p{Lu}\p{Lo}""'“‘«¿¡(\d])|(?<=[。！？][""'”’」』）)]*)(?![""'”’」』）)])",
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
        foreach (string raw in Boundary().Split(text.Trim()))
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

    private static string Separator(string left, string right) =>
        IsUnspacedChar(left[^1]) && IsUnspacedChar(right[0]) ? string.Empty : " ";

    private static bool IsUnspacedChar(char c) => c is (>= '\u3000' and <= '\u9fff') or (>= '\uff00' and <= '\uffef');

    private static bool EndsWithAbbreviation(string value)
    {
        int space = value.LastIndexOf(' ');
        string last = (space < 0 ? value : value[(space + 1)..]).TrimStart('"', '\'', '“', '‘', '«', '(', '[');
        return NonTerminalAbbreviations.Contains(last)
            || (last.Length == 2 && char.IsUpper(last[0]) && last[1] == '.');
    }
}
