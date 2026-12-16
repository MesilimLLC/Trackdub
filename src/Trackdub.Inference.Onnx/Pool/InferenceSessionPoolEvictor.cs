using Trackdub.Contracts.ApplicationContracts;

namespace Trackdub.Inference.Onnx.Pool;

public sealed class InferenceSessionPoolEvictor : IInferenceSessionPoolEvictor
{
    public Task EvictAllIdleAsync(CancellationToken cancellationToken = default)
        => InferenceSessionPool.Shared.EvictAllIdleAsync(cancellationToken);

    public Task EvictIdleExceptAsync(
        StageModelResidency? retainedModel,
        CancellationToken cancellationToken = default)
        => InferenceSessionPool.Shared.EvictIdleExceptAsync(retainedModel, cancellationToken);

    public Task<int> TrimToVramBudgetAsync(long targetVramMb, CancellationToken cancellationToken = default)
        => InferenceSessionPool.Shared.TrimToVramBudgetAsync(targetVramMb, cancellationToken);

    public Task<int> EvictIdleExternalResidentsAsync(CancellationToken cancellationToken = default)
        => EvictIdleExternalResidentsExceptAsync(retainedModel: null, cancellationToken);

    public Task<int> EvictIdleExternalResidentsExceptAsync(
        StageModelResidency? retainedModel,
        CancellationToken cancellationToken = default)
    {
        try
        {
            return Task.FromResult(
                InferenceSessionPool.Shared.EvictIdleExternalReservationsExcept(retainedModel, cancellationToken));
        }
        catch (Exception exception)
        {
            return Task.FromException<int>(exception);
        }
    }
}
