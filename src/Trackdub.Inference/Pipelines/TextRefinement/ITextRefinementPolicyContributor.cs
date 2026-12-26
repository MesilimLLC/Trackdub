namespace Trackdub.Inference.Pipelines.TextRefinement;

/// <summary>
/// Backend-owned contributor to text-refinement engine routing policy. Contributors are
/// composed deterministically by <see cref="CompositeTextRefinementRoutingPolicy"/> in
/// ascending <see cref="Priority"/> order, breaking ties by <see cref="BackendId"/>.
/// </summary>
public interface ITextRefinementPolicyContributor
{
    string BackendId { get; }

    int Priority { get; }

    string? DefaultEngineFamily => null;

    IReadOnlyList<string> PrefixMatchFamilies => [];

    bool? MatchesAlias(string candidateEngineFamily, string normalizedPreferredAlias) => null;
}
