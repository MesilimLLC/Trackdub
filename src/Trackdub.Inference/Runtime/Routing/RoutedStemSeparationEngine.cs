using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Runtime.Routing;

public sealed class RoutedStemSeparationEngine(IRuntimePlanner runtimePlanner,
    IEnumerable<IStemSeparationEngineAdapter> adapters,
    IRuntimePlanningPreferences? runtimePlanningPreferences = null)
    : IStemSeparationEngine, IStageRuntimeExecutionReporter
{
    private readonly IRuntimePlanner runtimePlanner = runtimePlanner ?? throw new ArgumentNullException(nameof(runtimePlanner));
    private readonly IReadOnlyList<IStemSeparationEngineAdapter> adapters = (adapters ?? throw new ArgumentNullException(nameof(adapters))).ToArray();

    public StageRuntimeExecutionSummary? LastExecutionSummary { get; private set; }

    public async Task<StemSeparationResult> SeparateAsync(
        StemSeparationRequest request,
        IProgress<StemSeparationProgress>? progress,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        (IStemSeparationEngineAdapter adapter, StageRuntimePlan plan) = await SelectAdapterAsync(
            request,
            cancellationToken).ConfigureAwait(false);

        if (request.RequireVerifiedModelIntegrity &&
            (plan.ModelIntegrityStatus != RuntimeModelIntegrityStatus.Verified ||
             plan.ModelRevisionHash is not { Length: 64 } digest || !digest.All(char.IsAsciiHexDigit)))
            throw new InvalidOperationException("The requested separation model must have verified model integrity.");

        StemSeparationResult result = await adapter.SeparateAsync(request, plan, progress, cancellationToken).ConfigureAwait(false);
        LastExecutionSummary = adapter is IStageRuntimeExecutionReporter reporter
            ? reporter.LastExecutionSummary
            : null;
        if (!request.RequireVerifiedModelIntegrity) return result;
        var metadata = new Dictionary<string, string>(result.Metadata ?? new Dictionary<string, string>(), StringComparer.Ordinal)
        {
            ["model_sha256"] = plan.ModelRevisionHash!,
            ["model_integrity"] = plan.ModelIntegrityStatus.ToString(),
        };
        return result with { Metadata = metadata };
    }

    private async Task<(IStemSeparationEngineAdapter Adapter, StageRuntimePlan Plan)> SelectAdapterAsync(
        StemSeparationRequest request,
        CancellationToken cancellationToken)
    {
        StageRuntimePlanningRequest planningRequest = await StageRuntimePlanningRequestFactory.ApplyPreferredModelTierAsync(
            new StageRuntimePlanningRequest(
                RuntimeStage.Separation,
                request.PreferredModelAlias,
                RequirePreferredModelAlias: IsSmallTvSelection(request.PreferredModelAlias) || request.Prompt?.Temporal is not null,
                PreferredExecutionProvider: ExecutionProviderRequest.ParsePreferredExecutionProvider(
                    request.PreferredExecutionProvider,
                    request.RequirePreferredExecutionProvider),
                RequirePreferredExecutionProvider: request.RequirePreferredExecutionProvider,
                PreferredModelVariantAlias: request.PreferredModelVariantAlias),
            runtimePlanningPreferences,
            cancellationToken).ConfigureAwait(false);

        StageRuntimePlan plan = await runtimePlanner.PlanAsync(planningRequest, cancellationToken).ConfigureAwait(false);
        if (request.Prompt is not null && plan.IsRunnable() && !IsSmallTvSelection(plan.ModelId ?? plan.ModelAlias) &&
            !(request.Prompt.Temporal is not null && request.Prompt.Video is null &&
                request.Prompt.Text is (null or "speech") && IsSmallOnnxSelection(plan.ModelId ?? plan.ModelAlias)))
        {
            throw new InvalidOperationException("The selected separation model does not support custom prompts. Select SAM-Audio Small TV.");
        }

        IStemSeparationEngineAdapter adapter = InferenceEngineAdapterSelector.SelectForPlan(RuntimeStage.Separation, plan, adapters);
        return (adapter, plan);
    }

    private static bool IsSmallOnnxSelection(string? selection) =>
        string.Equals(selection?.Trim(), "sam-audio-small-onnx", StringComparison.OrdinalIgnoreCase) ||
        string.Equals(selection?.Trim(), "tonythethompson/sam-audio-small-onnx", StringComparison.OrdinalIgnoreCase);

    private static bool IsSmallTvSelection(string? selection)
    {
        string? normalized = selection?.Trim();
        return string.Equals(normalized, "sam-audio-small-tv-onnx", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(normalized, "tonythethompson/sam-audio-small-tv-onnx", StringComparison.OrdinalIgnoreCase);
    }
}
