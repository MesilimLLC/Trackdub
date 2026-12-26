namespace Trackdub.Inference.Pipelines.TextRefinement;

public interface ITextRefinementRoutingPolicy
{
    string DefaultEngineFamily { get; }

    bool MatchesAlias(string candidateEngineFamily, string normalizedPreferredAlias);
}

public sealed class DefaultTextRefinementRoutingPolicy : ITextRefinementRoutingPolicy
{
    private readonly string[] prefixMatchFamilies;

    public static DefaultTextRefinementRoutingPolicy Default { get; } =
        new("qwen-instruct", ["gemini"]);

    public DefaultTextRefinementRoutingPolicy(
        string defaultEngineFamily,
        IEnumerable<string>? prefixMatchFamilies = null)
    {
        if (string.IsNullOrWhiteSpace(defaultEngineFamily))
        {
            throw new ArgumentException("Default engine family must not be empty or whitespace.", nameof(defaultEngineFamily));
        }

        DefaultEngineFamily = defaultEngineFamily.Trim();
        this.prefixMatchFamilies = prefixMatchFamilies is null
            ? []
            : prefixMatchFamilies
                .Where(static prefix => !string.IsNullOrWhiteSpace(prefix))
                .Select(static prefix => prefix.Trim())
                .Distinct(StringComparer.OrdinalIgnoreCase)
                .ToArray();
    }

    public string DefaultEngineFamily { get; }

    public bool MatchesAlias(string candidateEngineFamily, string normalizedPreferredAlias)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(candidateEngineFamily);
        ArgumentException.ThrowIfNullOrWhiteSpace(normalizedPreferredAlias);

        if (string.Equals(candidateEngineFamily, normalizedPreferredAlias, StringComparison.OrdinalIgnoreCase))
        {
            return true;
        }

        foreach (string prefix in prefixMatchFamilies)
        {
            if (normalizedPreferredAlias.StartsWith(prefix, StringComparison.OrdinalIgnoreCase) &&
                candidateEngineFamily.StartsWith(prefix, StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }

        return false;
    }
}
