namespace Trackdub.Contracts.ApplicationContracts;

/// <summary>
/// Evicts idle ONNX inference sessions from the shared pool (for example after hardware policy changes).
/// </summary>
public interface IInferenceSessionPoolEvictor
{
    Task EvictAllIdleAsync(CancellationToken cancellationToken = default);

    /// <summary>
    /// Evicts idle ONNX sessions except those matching <paramref name="retainedModel"/>.
    /// When null, all idle sessions are eligible.
    /// </summary>
    Task EvictIdleExceptAsync(
        StageModelResidency? retainedModel,
        CancellationToken cancellationToken = default) =>
        retainedModel is null ? EvictAllIdleAsync(cancellationToken) : Task.CompletedTask;

    /// <summary>
    /// Evicts least-recently-used idle sessions until the pool's estimated resident VRAM for
    /// idle sessions is at or below <paramref name="targetVramMb"/>. Returns the number of
    /// sessions evicted. Leased sessions are never evicted.
    /// </summary>
    Task<int> TrimToVramBudgetAsync(long targetVramMb, CancellationToken cancellationToken = default);

    /// <summary>
    /// Releases idle external residents (for example cached GenAI models) whose owners can free
    /// them now. Residents in use are kept. Returns the number released.
    /// </summary>
    Task<int> EvictIdleExternalResidentsAsync(CancellationToken cancellationToken = default);

    /// <summary>
    /// Releases idle external residents except the one matching <paramref name="retainedModel"/>.
    /// When null, all idle external residents are eligible.
    /// </summary>
    Task<int> EvictIdleExternalResidentsExceptAsync(
        StageModelResidency? retainedModel,
        CancellationToken cancellationToken = default) =>
        retainedModel is null
            ? EvictIdleExternalResidentsAsync(cancellationToken)
            : Task.FromResult(0);
}
