namespace Trackdub.Inference.Onnx;

internal static partial class OnnxExecutionSessionFactory
{
    internal const string CudaEpCudaGraphsOverrideEnvironmentVariable = "TRACKDUB_CUDA_EP_CUDA_GRAPHS";

    /// <summary>
    /// Builds ONNX Runtime native CUDA execution provider options.
    /// Arena growth, cuDNN heuristic conv search, max workspace, and default-stream copy ordering
    /// are enabled for all CUDA sessions; CUDA graph capture defaults to off because built-in
    /// CUDA EP requires static shapes and fixed <see cref="Microsoft.ML.OnnxRuntime.OrtIoBinding"/>
    /// addresses across runs, which the plain dynamic-shape <c>Run</c> path cannot guarantee.
    /// </summary>
    /// <remarks>
    /// <c>enable_cuda_graph</c> is deliberately not inherited from <paramref name="additionalOptions"/>:
    /// those are TensorRT-RTX profile keys, and a TRT profile's graph setting says nothing about
    /// whether the native CUDA fallback session satisfies the fixed-shape/fixed-address contract.
    /// Native CUDA graph capture is an experiment opted into per process through
    /// <see cref="CudaEpCudaGraphsOverrideEnvironmentVariable"/> (or the explicit
    /// <paramref name="cudaGraphOverride"/> argument in tests). The override applies to
    /// every native CUDA session this factory creates, so workloads that load models with
    /// control-flow ops (If/Loop/Scan) — which CUDA graph capture cannot represent — must
    /// leave the variable unset or those sessions fail during creation. Sessions that
    /// append CUDA directly without this factory — the benchmark's native-CUDA fallback
    /// and the EP probe runner — do not read the variable.
    /// </remarks>
    internal static IReadOnlyDictionary<string, string> BuildCudaOptions(
        IReadOnlyDictionary<string, string>? additionalOptions,
        string? cudaGraphOverride = null)
    {
        var cudaOptions = new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["device_id"] = "0",
            ["arena_extend_strategy"] = "kNextPowerOfTwo",
            ["cudnn_conv_algo_search"] = "HEURISTIC",
            ["cudnn_conv_use_max_workspace"] = "1",
            ["do_copy_in_default_stream"] = "1",
            ["enable_cuda_graph"] = "0",
        };

        if (additionalOptions is not null)
        {
            foreach ((string key, string value) in additionalOptions)
            {
                if (key.StartsWith("trt_", StringComparison.Ordinal) ||
                    key.StartsWith("nv_", StringComparison.Ordinal) ||
                    key.Equals("enable_cuda_graph", StringComparison.Ordinal))
                {
                    continue;
                }

                cudaOptions[key] = value;
            }
        }

        string? resolvedOverride = cudaGraphOverride
            ?? Environment.GetEnvironmentVariable(CudaEpCudaGraphsOverrideEnvironmentVariable);
        string? flag = ParseCudaGraphOverride(resolvedOverride);
        if (flag is not null)
        {
            cudaOptions["enable_cuda_graph"] = flag;
        }

        return cudaOptions;
    }
}
