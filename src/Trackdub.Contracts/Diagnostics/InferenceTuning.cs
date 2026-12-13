using System.Globalization;

namespace Trackdub.Contracts.Diagnostics;

/// <summary>
/// Resolved inference tuning preferences from <see cref="StudioSettings"/>. A null member means
/// "no saved preference": the consumer keeps its environment variable or built-in default.
/// A saved value always wins over the environment variable.
/// </summary>
public sealed record InferenceTuningValues(
    bool? WarmEnginesAfterModelInstall = null,
    bool? UseEcoQos = null,
    int? CpuInferenceMaxConcurrency = null,
    bool? EnableCpuMemoryArena = null,
    bool? EnableTensorRtRtxCudaGraphs = null)
{
    public static InferenceTuningValues From(StudioSettings settings)
    {
        ArgumentNullException.ThrowIfNull(settings);
        return new InferenceTuningValues(
            settings.WarmEnginesAfterModelInstall,
            settings.UseEcoQos,
            settings.CpuInferenceMaxConcurrency,
            settings.EnableCpuMemoryArena,
            settings.EnableTensorRtRtxCudaGraphs);
    }

    /// <summary>
    /// Environment entries that carry the saved preferences into a child process (the inference
    /// worker only reads environment variables). Only non-null preferences are emitted, so a null
    /// preference leaves the inherited value alone.
    /// </summary>
    public IReadOnlyDictionary<string, string> ToWorkerEnvironment()
    {
        var environment = new Dictionary<string, string>(StringComparer.Ordinal);
        if (UseEcoQos is bool ecoQos)
        {
            environment[TrackdubEnvironmentVariables.EcoQos] = ecoQos ? "1" : "0";
        }

        if (CpuInferenceMaxConcurrency is int concurrency)
        {
            environment[TrackdubEnvironmentVariables.CpuInferenceMaxConcurrency] =
                concurrency.ToString(CultureInfo.InvariantCulture);
        }

        if (EnableCpuMemoryArena is bool arena)
        {
            environment[TrackdubEnvironmentVariables.DisableCpuMemoryArena] = arena ? "0" : "1";
        }

        if (EnableTensorRtRtxCudaGraphs is bool graphs)
        {
            environment[TrackdubEnvironmentVariables.TensorRtRtxCudaGraphs] = graphs ? "on" : "off";
        }

        return environment;
    }
}

/// <summary>
/// Process-wide snapshot of the saved inference tuning preferences. The settings service publishes
/// it whenever settings are loaded or saved; runtime consumers read it where they previously read
/// only environment variables. Consumers that capture a value once (the shared CPU admission gate)
/// see the preference only if settings loaded before first use.
/// </summary>
public static class InferenceTuning
{
    private static InferenceTuningValues current = new();

    public static InferenceTuningValues Current => Volatile.Read(ref current);

    public static void Apply(StudioSettings settings) =>
        Volatile.Write(ref current, InferenceTuningValues.From(settings));

    public static void Reset() => Volatile.Write(ref current, new InferenceTuningValues());
}
