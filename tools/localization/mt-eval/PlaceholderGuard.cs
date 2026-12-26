using System.Text.RegularExpressions;

namespace Trackdub.LocalizationEval;

// A translation whose .NET format placeholders differ from the source throws in string.Format or
// silently drops a value, and no prompt or sampling setting made the models keep them every time.
internal static partial class PlaceholderGuard
{
    [GeneratedRegex(@"\{\d+(?:,-?\d+)?(?::[^{}]*)?\}")]
    private static partial Regex Placeholder();

    [GeneratedRegex(@"<x(\d+)\s*/>")]
    private static partial Regex Mask();

    public static bool HasTranslatableText(string source) => Placeholder().Replace(source, string.Empty).Any(char.IsLetter);

    public static bool IsIntact(string source, string translation) =>
        Placeholders(source).SequenceEqual(Placeholders(translation), StringComparer.Ordinal) &&
        StrayBraces(source) == StrayBraces(translation);

    public static string Hide(string source)
    {
        int next = 0;
        return Placeholder().Replace(source, _ => $"<x{next++}/>");
    }

    // A mask the model invented or renumbered is left in place, so IsIntact rejects the result.
    public static string Restore(string source, string translation)
    {
        MatchCollection originals = Placeholder().Matches(source);
        var used = new HashSet<int>();
        string restored = Mask().Replace(translation, match =>
            int.TryParse(match.Groups[1].Value, out int index) && index < originals.Count && used.Add(index)
                ? originals[index].Value
                : match.Value);
        return Mask().IsMatch(restored) ? translation : restored;
    }

    private static IEnumerable<string> Placeholders(string text) =>
        Placeholder().Matches(text).Select(m => m.Value).Order(StringComparer.Ordinal);

    private static (int Open, int Close) StrayBraces(string text)
    {
        string rest = Placeholder().Replace(text, string.Empty);
        return (rest.Count(c => c == '{'), rest.Count(c => c == '}'));
    }
}
