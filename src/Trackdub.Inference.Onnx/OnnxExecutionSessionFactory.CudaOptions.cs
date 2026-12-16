namespace Trackdub.Inference.Onnx;

internal static partial class OnnxExecutionSessionFactory
{
    internal const string CudaEpCudaGraphsOverrideEnvironmentVariable = "TRACKDUB_CUDA_EP_CUDA_GRAPHS";

    /// <summary>
    /// Builds ONNX Runtime native CUDA execution provider options.
    /// Arena growth, cuDNN heuristic conv search, max workspace, and default-stream copy ordering
    /// are enabled for all CUDA sessions; CUDA graph capture defaults to off because built-in
    /// CUDA EP requires static shapes and fixed <see cref="Microsoft.ML.OnnxRuntime.OrtIoBinding"/>
    /// addresses, whereas fixed-shape callers can opt in via <c>enable_cuda_graph = "1"</c> or
    /// <see cref="CudaEpCudaGraphsOverrideEnvironmentVariable"/>.
    /// </summary>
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
                    key.StartsWith("nv_", StringComparison.Ordinal))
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
