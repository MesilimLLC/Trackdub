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

    // Function words that open a sentence but are not surnames. They are a closed class, unlike the nouns that
    // can carry a letter label; a word missing here only leaves two sentences in one piece.
    private static readonly HashSet<string> SentenceOpeners = new(StringComparer.OrdinalIgnoreCase)
    {
        "a", "an", "the", "this", "that", "these", "those", "there", "here", "it", "its", "i", "we", "you", "he", "she",
        "they", "my", "our", "your", "his", "her", "their", "now", "then", "so", "and", "but", "or", "if", "when", "while",
        "because", "after", "before", "as", "at", "in", "on", "for", "from", "with", "to", "by", "of", "what", "why",
        "how", "who", "where", "which", "is", "are", "was", "were", "do", "does", "did", "can", "could", "would", "should",
        "let's", "it's", "that's", "we're", "i'm", "you're", "they're", "there's", "what's", "yes", "no", "not", "also", "however", "next",
        "el", "la", "los", "las", "un", "una", "y", "pero", "ahora", "entonces", "es", "si", "en", "por", "para", "esto", "eso",
        "le", "les", "une", "et", "mais", "il", "elle", "nous", "vous", "ils", "elles", "ce", "maintenant", "puis", "je",
    };

    // Lowercase words that commonly come right before a person's name.
    private static readonly HashSet<string> NameIntroducers = new(StringComparer.Ordinal)
    {
        "by", "with", "from", "to", "for", "and", "of", "said", "says", "asked", "thanks", "thank", "met", "called", "named",
        "avec", "par", "de", "et", "pour", "que", "chez", "selon", "dit", "con", "por", "para", "y", "dijo",
    };

    private static readonly HashSet<string> LabelWords = new(StringComparer.OrdinalIgnoreCase)
    {
        "plan", "option", "choice", "section", "answer", "part", "group", "type", "class", "appendix", "figure", "table",
        "step", "grade", "exhibit", "vitamin", "hepatitis", "point", "item", "level", "team", "phase", "room", "question",
    };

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
        string[] parts = [.. ReattachClosingQuotes(Boundary().Split(text.Trim()))
            .Select(static raw => raw.Trim())
            .Where(static raw => raw.Length > 0)];
        for (int i = 0; i < parts.Length; i++)
        {
            string part = parts[i];
            string next = i + 1 < parts.Length ? parts[i + 1] : string.Empty;
            current = current.Length == 0 ? part : current + Separator(current, part) + part;
            if (!EndsWithAbbreviation(current, next) && current.Length >= MinLength(current))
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
            while (parts[i].Length > 0 && ClosesPrevious(string.Concat(parts[..i]), parts[i][0]))
            {
                parts[i - 1] += parts[i][0];
                parts[i] = parts[i][1..];
            }
        }

        return parts;
    }

    // A quotation can span several sentences, so "preceding" is all the text before the quote.
    private static bool ClosesPrevious(string preceding, char next) => next switch
    {
        '"' or '\'' => preceding.TrimEnd(ClosingPunctuation) is [.., '。' or '！' or '？']
            && CountQuotes(preceding, next) % 2 == 1,
        '”' or '’' or '」' or '』' or '）' or ')' => true,
        _ => false,
    };

    private static int CountQuotes(string value, char quote)
    {
        int count = 0;
        for (int i = 0; i < value.Length; i++)
        {
            bool apostrophe = quote == '\'' && i > 0 && i + 1 < value.Length
                && char.IsAsciiLetter(value[i - 1]) && char.IsAsciiLetter(value[i + 1]);
            if (value[i] == quote && !apostrophe)
            {
                count++;
            }
        }

        return count;
    }

    private static string Separator(string left, string right)
    {
        string before = left.TrimEnd(ClosingPunctuation);
        string after = right.TrimStart(OpeningPunctuation);
        return before.Length > 0 && after.Length > 0 && IsUnspacedChar(before[^1]) && IsUnspacedChar(after[0])
            ? string.Empty
            : " ";
    }

    private static bool IsUnspacedChar(char c) => c is (>= '\u3000' and <= '\u9fff') or (>= '\uff00' and <= '\uffef');

    private static bool EndsWithAbbreviation(string value, string next)
    {
        if (next.Length == 0)
        {
            return false;
        }

        string[] words = value.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        string last = words[^1].TrimStart(OpeningPunctuation);
        string previous = words.Length > 1 ? words[^2].TrimStart(OpeningPunctuation) : string.Empty;
        return NonTerminalAbbreviations.Contains(last)
            || (IsSingleLetter(last) && IntroducesName(previous) && !OpensSentence(next));
    }

    private static bool IsSingleLetter(string word) => word.Length == 2 && char.IsUpper(word[0]) && word[1] == '.';

    // With OpensSentence, tells an initial or the French title "M." ("John F. Kennedy", "avec M. Dupont") from a
    // label that ends a sentence ("the answer is A. Yesterday...", "Plan B. Then...").
    private static bool IntroducesName(string previous) =>
        previous.Length == 0
        || IsSingleLetter(previous)
        || NameIntroducers.Contains(previous)
        || (char.IsUpper(previous[0]) && char.IsLetter(previous[^1]) && !LabelWords.Contains(previous));

    private static bool OpensSentence(string next)
    {
        string first = next.Split(' ', 2)[0].TrimStart(OpeningPunctuation).TrimEnd(',', ':').Replace('’', '\'');
        return SentenceOpeners.Contains(first);
    }
}
