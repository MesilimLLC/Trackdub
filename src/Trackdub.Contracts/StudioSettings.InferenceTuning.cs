namespace Trackdub.Contracts;

public sealed partial record StudioSettings
{
    /// <summary>
    /// Warm pipeline engines after a model install. Persisted preference for TRACKDUB_ENGINE_AUTOWARM.
    /// A saved value takes precedence over the environment variable. Null keeps the environment
    /// value or the built-in default (on).
    /// </summary>
    public bool? WarmEnginesAfterModelInstall { get; init; }

    /// <summary>
    /// Opt the inference worker into Windows EcoQoS power throttling. Persisted
    /// preference for TRACKDUB_ECOQOS.
    /// A saved value takes precedence over the environment variable. Null keeps the environment
    /// value or the built-in default (off).
    /// </summary>
    public bool? UseEcoQos { get; init; }

    /// <summary>
    /// Maximum number of concurrent CPU inference sessions. Persisted
    /// preference for TRACKDUB_CPU_INFERENCE_MAX_CONCURRENCY.
    /// A saved value (1-1024) takes precedence over the environment variable and is read when the
    /// shared gate is first created, so it applies from the next launch. Null keeps the environment
    /// value or the runtime default (1). Not exposed in the Settings UI; settings.json and the
    /// CLI/SDK can set it.
    /// </summary>
    public int? CpuInferenceMaxConcurrency { get; init; }

    /// <summary>
    /// Keep the ONNX Runtime CPU memory arena enabled. Persisted
    /// preference for TRACKDUB_DISABLE_CPU_MEM_ARENA.
    /// A saved value takes precedence over the environment variable. Null keeps the environment
    /// value or the built-in default (arena on).
    /// </summary>
    public bool? EnableCpuMemoryArena { get; init; }

    /// <summary>
    /// Force TensorRT-RTX CUDA graph capture on or off. Persisted
    /// preference for TRACKDUB_TRT_RTX_CUDA_GRAPHS.
    /// A saved value takes precedence over the environment variable. Null keeps the environment
    /// value or the per-call-site default.
    /// </summary>
    public bool? EnableTensorRtRtxCudaGraphs { get; init; }
}
