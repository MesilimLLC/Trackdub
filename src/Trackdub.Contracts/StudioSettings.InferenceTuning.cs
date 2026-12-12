namespace Trackdub.Contracts;

public sealed partial record StudioSettings
{
    /// <summary>
    /// Warm pipeline engines after a model install. Overrides TRACKDUB_ENGINE_AUTOWARM.
    /// Null keeps the environment value or the built-in default (on).
    /// </summary>
    public bool? WarmEnginesAfterModelInstall { get; init; }

    /// <summary>
    /// Opt the inference worker into Windows EcoQoS power throttling. Overrides
    /// TRACKDUB_ECOQOS. Null keeps the environment value or the built-in default (off).
    /// </summary>
    public bool? UseEcoQos { get; init; }

    /// <summary>
    /// Maximum number of concurrent CPU inference sessions. Overrides
    /// TRACKDUB_CPU_INFERENCE_MAX_CONCURRENCY. Null keeps the environment value or the
    /// runtime default (1).
    /// </summary>
    public int? CpuInferenceMaxConcurrency { get; init; }

    /// <summary>
    /// Keep the ONNX Runtime CPU memory arena enabled. Overrides
    /// TRACKDUB_DISABLE_CPU_MEM_ARENA. Null keeps the environment value or the built-in
    /// default (arena on).
    /// </summary>
    public bool? EnableCpuMemoryArena { get; init; }

    /// <summary>
    /// Force TensorRT-RTX CUDA graph capture on or off. Overrides
    /// TRACKDUB_TRT_RTX_CUDA_GRAPHS. Null keeps the environment value or the per-call-site
    /// default.
    /// </summary>
    public bool? EnableTensorRtRtxCudaGraphs { get; init; }
}
