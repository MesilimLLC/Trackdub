using Trackdub.Contracts.Pipeline;

namespace Trackdub.Inference.Pipelines.Translation;

/// <summary>
/// Backend-owned contributor to translation language routing. Contributors are composed
/// deterministically by <see cref="CompositeTranslationLanguageRouter"/> in ascending
/// <see cref="Priority"/> order, breaking ties by <see cref="BackendId"/>.
/// </summary>
public interface ITranslationRouteContributor : ITranslationLanguageRouter
{
    string BackendId { get; }

    int Priority { get; }
}
