namespace Trackdub.Inference.Pipelines.TextRefinement;

/// <summary>
/// Composes backend-owned <see cref="ITextRefinementPolicyContributor"/> instances into a
/// single <see cref="ITextRefinementRoutingPolicy"/> in deterministic priority order.
/// </summary>
public sealed class CompositeTextRefinementRoutingPolicy : ITextRefinementRoutingPolicy
{
    private readonly ITextRefinementPolicyContributor[] contributors;
    private readonly string[] prefixMatchFamilies;

    public CompositeTextRefinementRoutingPolicy(IEnumerable<ITextRefinementPolicyContributor> contributors)
    {
        ArgumentNullException.ThrowIfNull(contributors);

        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var list = new List<ITextRefinementPolicyContributor>();
        foreach (ITextRefinementPolicyContributor contributor in contributors)
        {
            ArgumentNullException.ThrowIfNull(contributor);
            if (string.IsNullOrWhiteSpace(contributor.BackendId))
            {
                throw new ArgumentException("Text refinement policy contributor BackendId must not be empty or whitespace.", nameof(contributors));
            }

            if (!seen.Add(contributor.BackendId.Trim()))
            {
                throw new ArgumentException(
                    $"Duplicate text refinement policy contributor BackendId '{contributor.BackendId}'.",
                    nameof(contributors));
            }

            list.Add(contributor);
        }

        list.Sort(static (a, b) =>
        {
            int cmp = a.Priority.CompareTo(b.Priority);
            return cmp != 0 ? cmp : StringComparer.OrdinalIgnoreCase.Compare(a.BackendId, b.BackendId);
        });

        this.contributors = [.. list];
        DefaultEngineFamily = this.contributors
            .Select(static c => c.DefaultEngineFamily)
            .FirstOrDefault(static family => !string.IsNullOrWhiteSpace(family))
            ?.Trim()
            ?? DefaultTextRefinementRoutingPolicy.Default.DefaultEngineFamily;

        prefixMatchFamilies = this.contributors
            .SelectMany(static c => c.PrefixMatchFamilies)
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

        foreach (ITextRefinementPolicyContributor contributor in contributors)
        {
            if (contributor.MatchesAlias(candidateEngineFamily, normalizedPreferredAlias) is bool match)
            {
                return match;
            }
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
