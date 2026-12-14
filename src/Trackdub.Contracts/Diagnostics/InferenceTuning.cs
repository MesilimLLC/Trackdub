using System.Globalization;

namespace Trackdub.Contracts.Diagnostics;

/// <summary>
/// Saved inference preferences. A null value leaves that setting's environment override or
/// runtime default in effect.
/// </summary>
public sealed record InferenceTuningValues
{
    public bool? WarmEnginesAfterModelInstall { get; init; }
    public bool? UseEcoQos { get; init; }
    public int? CpuInferenceMaxConcurrency { get; init; }
    public bool? EnableCpuMemoryArena { get; init; }
    public bool? EnableTensorRtRtxCudaGraphs { get; init; }

    public static InferenceTuningValues From(StudioSettings settings)
    {
        ArgumentNullException.ThrowIfNull(settings);
        return new InferenceTuningValues
        {
            WarmEnginesAfterModelInstall = settings.WarmEnginesAfterModelInstall,
            UseEcoQos = settings.UseEcoQos,
            CpuInferenceMaxConcurrency = settings.CpuInferenceMaxConcurrency,
            EnableCpuMemoryArena = settings.EnableCpuMemoryArena,
            EnableTensorRtRtxCudaGraphs = settings.EnableTensorRtRtxCudaGraphs,
        };
    }

    /// <summary>
    /// Carries saved preferences to the inference worker, which reads these settings from its
    /// process environment. Null preferences leave inherited environment values unchanged.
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
/// Process-wide snapshot of preferences loaded or saved by the settings service. Inference
/// consumers use it alongside their environment overrides.
/// </summary>
public static class InferenceTuning
{
    private static InferenceTuningValues current = new();

    public static InferenceTuningValues Current => Volatile.Read(ref current);

    public static void Apply(StudioSettings settings) =>
        Volatile.Write(ref current, InferenceTuningValues.From(settings));

    public static void Reset() => Volatile.Write(ref current, new InferenceTuningValues());
}
