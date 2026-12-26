using Trackdub.Contracts.Pipeline;

namespace Trackdub.Inference.Pipelines.TextRefinement;

public sealed class RoutedTextRefinementEngine(
    IEnumerable<ITextRefinementEngine> engines,
    ITextRefinementRoutingPolicy? routingPolicy = null)
    : ITextRefinementEngine, ITextCondensationEngine, IStageRuntimeExecutionReporter
{
    private readonly IReadOnlyList<ITextRefinementEngine> engines =
        (engines ?? throw new ArgumentNullException(nameof(engines))).ToArray();
    private readonly ITextRefinementRoutingPolicy routingPolicy =
        routingPolicy ?? DefaultTextRefinementRoutingPolicy.Default;

    public StageRuntimeExecutionSummary? LastExecutionSummary { get; private set; }

    public string EngineFamily => engines.Count > 0 ? SelectEngine().EngineFamily : string.Empty;

    public async Task<IReadOnlyList<RefinedTextSegment>> RefineAsync(
        TextRefinementRequest request,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ITextRefinementEngine selectedEngine = SelectEngine(request.PreferredModelAlias);
        IReadOnlyList<RefinedTextSegment> refinedSegments = await selectedEngine
            .RefineAsync(request, cancellationToken)
            .ConfigureAwait(false);

        LastExecutionSummary = selectedEngine is IStageRuntimeExecutionReporter reporter
            ? reporter.LastExecutionSummary
            : null;
        return refinedSegments;
    }

    public async Task<IReadOnlyList<CondensedTextSegment>> CondenseAsync(
        CondensationRequest request,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ITextRefinementEngine selectedEngine = SelectEngine(request.PreferredModelAlias);
        if (selectedEngine is not ITextCondensationEngine condensationEngine)
        {
            throw new NotSupportedException(
                $"Text refinement engine '{selectedEngine.EngineFamily}' does not support condensation.");
        }

        IReadOnlyList<CondensedTextSegment> condensedSegments = await condensationEngine
            .CondenseAsync(request, cancellationToken)
            .ConfigureAwait(false);

        LastExecutionSummary = selectedEngine is IStageRuntimeExecutionReporter reporter
            ? reporter.LastExecutionSummary
            : null;
        return condensedSegments;
    }

    private ITextRefinementEngine SelectEngine(string? preferredModelAlias = null)
    {
        if (engines.Count == 0)
        {
            throw new InvalidOperationException("No text refinement inference engines are registered.");
        }

        if (!string.IsNullOrWhiteSpace(preferredModelAlias))
        {
            string normalizedAlias = preferredModelAlias.Trim();
            ITextRefinementEngine? aliasMatch = engines.FirstOrDefault(candidate =>
                routingPolicy.MatchesAlias(candidate.EngineFamily, normalizedAlias));
            if (aliasMatch is not null)
            {
                return aliasMatch;
            }
        }

        ITextRefinementEngine? defaultEngine = engines.FirstOrDefault(candidate =>
            string.Equals(candidate.EngineFamily, routingPolicy.DefaultEngineFamily, StringComparison.OrdinalIgnoreCase));
        return defaultEngine ?? engines[0];
    }
}
