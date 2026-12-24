using Microsoft.Extensions.Logging;

namespace Trackdub.Inference.Runtime.Planning;

/// <summary>
/// Manages the per-pipeline-run <see cref="DeviceExclusionSet"/> lifecycle.
/// Creates a fresh exclusion set at the start of each pipeline run and clears
/// exclusions when the run completes (success or failure).
/// Thread-safe for concurrent access from multiple stage handlers.
/// </summary>
public sealed class PipelineDeviceExclusionProvider(ILogger<PipelineDeviceExclusionProvider>? logger = null)
    : IPipelineDeviceExclusionProvider, Trackdub.Contracts.Pipeline.IPipelineRunLifecycle
{
    private readonly AsyncLocal<RunScope?> _currentScope = new();

    /// <inheritdoc />
    public DeviceExclusionSet? CurrentExclusions
    {
        get => _currentScope.Value?.Exclusions;
    }

    /// <inheritdoc />
    public DeviceExclusionSet BeginRun()
    {
        var scope = new RunScope(new DeviceExclusionSet(), _currentScope.Value);
        _currentScope.Value = scope;
        logger?.LogDebug("Pipeline run started. Device exclusion set created.");
        return scope.Exclusions;
    }

    /// <inheritdoc />
    public void EndRun()
    {
        RunScope? scope = _currentScope.Value;
        if (scope is null)
            return;

        scope.Exclusions.ClearRunExclusions();
        _currentScope.Value = scope.Parent;
        logger?.LogDebug("Pipeline run ended. Device exclusions cleared.");
    }

    void Trackdub.Contracts.Pipeline.IPipelineRunLifecycle.BeginRun() => BeginRun();

    private sealed record RunScope(DeviceExclusionSet Exclusions, RunScope? Parent);
}
