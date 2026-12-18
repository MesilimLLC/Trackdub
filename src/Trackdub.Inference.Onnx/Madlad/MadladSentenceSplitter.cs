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

    private static readonly HashSet<string> NonTerminalAbbreviations = new(StringComparer.OrdinalIgnoreCase)
    {
        "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "vs.", "etc.", "e.g.", "i.e.", "no.", "u.s.",
    };

    [GeneratedRegex(@"(?<=[.!?…])\s+(?=[\p{Lu}""'¿¡(\d])|(?<=[。！？])", RegexOptions.CultureInvariant)]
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

            current = current.Length == 0 ? part : $"{current} {part}";
            if (!EndsWithAbbreviation(current) && current.Length >= MinPieceLength)
            {
                pieces.Add(current);
                current = string.Empty;
            }
        }

        if (current.Length > 0)
        {
            if (pieces.Count > 0)
            {
                pieces[^1] = $"{pieces[^1]} {current}";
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

    private static bool EndsWithAbbreviation(string value)
    {
        int space = value.LastIndexOf(' ');
        string last = space < 0 ? value : value[(space + 1)..];
        return NonTerminalAbbreviations.Contains(last);
    }

    internal static bool IsUnspacedTarget(string targetLanguageTag) =>
        targetLanguageTag.Contains("zh", StringComparison.OrdinalIgnoreCase)
        || targetLanguageTag.Contains("ja", StringComparison.OrdinalIgnoreCase);
}
