namespace Trackdub.Domain;

public enum ModelProviderStatus
{
    Passed,
    Partial,
    Failed,

    /// <summary>The planner does not allow this provider for the model, whatever the hardware.</summary>
    Blocked
}

public sealed record ModelProviderEvidence(
    ExecutionProviderKind Provider,
    ModelProviderStatus Status,
    string Detail,
    string? Source,
    string? Hardware);

/// <summary>One benchmark run. <paramref name="Source"/> is the repository path of the report it came from.</summary>
public sealed record ModelBenchmarkRun(
    string Clip,
    string Language,
    double AudioSeconds,
    ExecutionProviderKind Provider,
    string Hardware,
    string? DecodingProfile,
    bool IsCurrentDecoding,
    double? WordErrorRate,
    double? CharacterErrorRate,
    double ColdMilliseconds,
    double? WarmMedianMilliseconds,
    int WarmRunCount,
    double? WarmMinMilliseconds,
    double? WarmMaxMilliseconds,
    long PeakWorkingSetBytes,
    string Source);

/// <summary>What has been measured for a model. Anything absent from these lists has not been measured.</summary>
public sealed record ModelEvidence(
    IReadOnlyList<ModelBenchmarkRun> Runs,
    IReadOnlyList<ModelProviderEvidence> Providers);
