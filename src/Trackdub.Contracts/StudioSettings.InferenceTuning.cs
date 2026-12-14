namespace Trackdub.Contracts;

public sealed partial record StudioSettings
{
    /// <summary>
    /// Warm pipeline engines after a model install. A saved value overrides
    /// TRACKDUB_ENGINE_AUTOWARM. Null keeps the environment value or built-in default (on).
    /// </summary>
    public bool? WarmEnginesAfterModelInstall { get; init; }

    /// <summary>
    /// Opt the inference worker into Windows EcoQoS power throttling. A saved value overrides
    /// TRACKDUB_ECOQOS. Null keeps the environment value or built-in default (off).
    /// </summary>
    public bool? UseEcoQos { get; init; }

    /// <summary>
    /// Maximum number of concurrent CPU inference sessions. A saved value from 1 through 1024
    /// overrides TRACKDUB_CPU_INFERENCE_MAX_CONCURRENCY and is read when the shared gate is first
    /// created. Null keeps the environment value or runtime default (1).
    /// </summary>
    public int? CpuInferenceMaxConcurrency { get; init; }

    /// <summary>
    /// Keep the ONNX Runtime CPU memory arena enabled. A saved value overrides
    /// TRACKDUB_DISABLE_CPU_MEM_ARENA. Null keeps the environment value or built-in default (on).
    /// </summary>
    public bool? EnableCpuMemoryArena { get; init; }

    /// <summary>
    /// Force TensorRT-RTX CUDA graph capture on or off. A saved value overrides
    /// TRACKDUB_TRT_RTX_CUDA_GRAPHS. Null keeps the environment value or per-call-site default.
    /// </summary>
    public bool? EnableTensorRtRtxCudaGraphs { get; init; }
}
