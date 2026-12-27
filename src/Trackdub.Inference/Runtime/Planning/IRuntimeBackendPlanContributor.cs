namespace Trackdub.Inference.Runtime.Planning;

/// <summary>
/// A backend-owned planning route. Return null only when the request is not owned by this
/// contributor. A non-null plan, including Blocked or DownloadRequired, is terminal: a
/// claimed model must not silently fall through to another backend.
/// </summary>
public interface IRuntimeBackendPlanContributor
{
    string BackendId { get; }
    int Priority { get; }

    Task<StageRuntimePlan?> TryPlanAsync(
        StageRuntimePlanningRequest request,
        CancellationToken cancellationToken = default);

    /// <summary>Invalidates only this contributor's cached readiness and plans.</summary>
    void InvalidatePlanCache() { }
}

/// <summary>
/// Dispatches backend-owned requests in ascending priority, then backend ID order.
/// Requests not claimed by a contributor retain the existing manifest planner behavior.
/// </summary>
public sealed class CompositeRuntimePlanner : IRuntimePlanner
{
    private readonly IRuntimePlanner fallback;
    private readonly IReadOnlyList<IRuntimeBackendPlanContributor> contributors;

    public CompositeRuntimePlanner(
        IRuntimePlanner fallback,
        IEnumerable<IRuntimeBackendPlanContributor> contributors)
    {
        this.fallback = fallback ?? throw new ArgumentNullException(nameof(fallback));
        ArgumentNullException.ThrowIfNull(contributors);

        var ids = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var ordered = new List<IRuntimeBackendPlanContributor>();
        foreach (IRuntimeBackendPlanContributor contributor in contributors)
        {
            ArgumentNullException.ThrowIfNull(contributor);
            string id = contributor.BackendId;
            if (string.IsNullOrWhiteSpace(id) || id != id.Trim())
            {
                throw new ArgumentException("Backend contributor ID must be nonempty and trimmed.", nameof(contributors));
            }

            if (!ids.Add(id))
            {
                throw new ArgumentException($"Duplicate runtime plan contributor BackendId '{id}'.", nameof(contributors));
            }

            ordered.Add(contributor);
        }

        this.contributors = ordered
            .OrderBy(static contributor => contributor.Priority)
            .ThenBy(static contributor => contributor.BackendId, StringComparer.OrdinalIgnoreCase)
            .ToArray();
    }

    public async Task<StageRuntimePlan> PlanAsync(
        StageRuntimePlanningRequest request,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        foreach (IRuntimeBackendPlanContributor contributor in contributors)
        {
            cancellationToken.ThrowIfCancellationRequested();
            StageRuntimePlan? plan = await contributor.TryPlanAsync(request, cancellationToken).ConfigureAwait(false);
            if (plan is null)
            {
                continue;
            }

            if (plan.Stage != request.Stage ||
                !string.Equals(plan.BackendId, contributor.BackendId, StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidOperationException(
                    $"Runtime plan contributor '{contributor.BackendId}' returned a plan for a different backend or stage.");
            }

            return plan;
        }

        cancellationToken.ThrowIfCancellationRequested();
        return await fallback.PlanAsync(request, cancellationToken).ConfigureAwait(false);
    }

    public void InvalidatePlanCache()
    {
        foreach (IRuntimeBackendPlanContributor contributor in contributors)
        {
            contributor.InvalidatePlanCache();
        }

        fallback.InvalidatePlanCache();
    }
}
