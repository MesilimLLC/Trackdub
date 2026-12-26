using Trackdub.Contracts.Pipeline;

namespace Trackdub.Inference.Pipelines.Translation;

/// <summary>
/// Composes backend-owned <see cref="ITranslationRouteContributor"/> instances in deterministic
/// priority order, preferring available routes over downloadable or unavailable ones.
/// </summary>
public sealed class CompositeTranslationLanguageRouter : ITranslationLanguageRouter
{
    private readonly ITranslationRouteContributor[] contributors;

    public CompositeTranslationLanguageRouter(IEnumerable<ITranslationRouteContributor> contributors)
    {
        ArgumentNullException.ThrowIfNull(contributors);

        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var list = new List<ITranslationRouteContributor>();
        foreach (ITranslationRouteContributor contributor in contributors)
        {
            ArgumentNullException.ThrowIfNull(contributor);
            if (string.IsNullOrWhiteSpace(contributor.BackendId))
            {
                throw new ArgumentException("Translation route contributor BackendId must not be empty or whitespace.", nameof(contributors));
            }

            if (!seen.Add(contributor.BackendId.Trim()))
            {
                throw new ArgumentException(
                    $"Duplicate translation route contributor BackendId '{contributor.BackendId}'.",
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
    }

    public async Task<IReadOnlyList<TranslationTargetLanguageOption>> GetSupportedTargetLanguagesAsync(
        string sourceLanguage,
        CancellationToken cancellationToken)
    {
        if (contributors.Length == 0)
        {
            return [];
        }

        if (contributors.Length == 1)
        {
            return await contributors[0]
                .GetSupportedTargetLanguagesAsync(sourceLanguage, cancellationToken)
                .ConfigureAwait(false);
        }

        var merged = new Dictionary<string, TranslationTargetLanguageOption>(StringComparer.OrdinalIgnoreCase);
        var order = new List<string>();

        foreach (ITranslationRouteContributor contributor in contributors)
        {
            IReadOnlyList<TranslationTargetLanguageOption> options = await contributor
                .GetSupportedTargetLanguagesAsync(sourceLanguage, cancellationToken)
                .ConfigureAwait(false);

            foreach (TranslationTargetLanguageOption option in options)
            {
                if (!merged.TryGetValue(option.LanguageCode, out TranslationTargetLanguageOption? existing))
                {
                    merged[option.LanguageCode] = option;
                    order.Add(option.LanguageCode);
                }
                else if (IsBetterOption(option, existing))
                {
                    merged[option.LanguageCode] = option;
                }
            }
        }

        return order.Select(code => merged[code]).ToArray();
    }

    public async Task<TranslationRouteSelection> ResolveRouteAsync(
        string sourceLanguage,
        string targetLanguage,
        CancellationToken cancellationToken,
        string? preferredModelAlias = null)
    {
        if (contributors.Length == 0)
        {
            return new TranslationRouteSelection(
                sourceLanguage,
                targetLanguage,
                TranslationRoutingKind.Unavailable,
                IsAvailable: false,
                ProviderName: "None",
                RouteDetail: "No translation route contributors are registered.",
                UnavailableReason: "No translation route contributors are registered.");
        }

        if (contributors.Length == 1)
        {
            return await contributors[0]
                .ResolveRouteAsync(sourceLanguage, targetLanguage, cancellationToken, preferredModelAlias)
                .ConfigureAwait(false);
        }

        TranslationRouteSelection? best = null;
        foreach (ITranslationRouteContributor contributor in contributors)
        {
            TranslationRouteSelection candidate = await contributor
                .ResolveRouteAsync(sourceLanguage, targetLanguage, cancellationToken, preferredModelAlias)
                .ConfigureAwait(false);

            if (candidate.IsAvailable)
            {
                return candidate;
            }

            if (best is null || (!best.IsSelectable && candidate.IsSelectable))
            {
                best = candidate;
            }
        }

        return best!;
    }

    private static bool IsBetterOption(
        TranslationTargetLanguageOption candidate,
        TranslationTargetLanguageOption existing)
    {
        if (candidate.IsAvailable != existing.IsAvailable)
        {
            return candidate.IsAvailable;
        }

        if (candidate.IsSelectable != existing.IsSelectable)
        {
            return candidate.IsSelectable;
        }

        return false;
    }
}
