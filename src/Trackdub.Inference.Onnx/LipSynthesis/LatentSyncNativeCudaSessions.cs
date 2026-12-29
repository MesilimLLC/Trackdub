using System.Globalization;
using Microsoft.ML.OnnxRuntime;

namespace Trackdub.Inference.Onnx.LipSynthesis;

/// <summary>
/// Native stock-ORT CUDA phase sessions. This factory is intended for the isolated
/// worker only, not the Windows ML application process. The caller must first check
/// model governance, version-specific artifact identity and adapter admission.
/// It intentionally does not pool or fall back to CPU.
/// </summary>
internal static class LatentSyncNativeCudaSessions
{
    internal const long VaeArenaBytes = 4L * 1024 * 1024 * 1024;
    internal const long UnetArenaBytes = 8L * 1024 * 1024 * 1024;

    internal static InferenceSession Open(string graphPath, LatentSyncTemporalTurnRunner.Phase phase,
        int deviceIndex, string? profilePrefix = null)
    {
        if (deviceIndex < 0)
            throw new ArgumentOutOfRangeException(nameof(deviceIndex));
        if (!OrtEnv.Instance().GetAvailableProviders().Contains("CUDAExecutionProvider", StringComparer.Ordinal))
            throw new InvalidOperationException("The native CUDA execution provider is not available.");
        using var options = new SessionOptions
        {
            IntraOpNumThreads = 2,
            InterOpNumThreads = 1,
            GraphOptimizationLevel = GraphOptimizationLevel.ORT_ENABLE_ALL
        };
        // Refuse a registered-but-unused CUDA EP. If a graph needs CPU nodes, it must
        // be separately qualified with an explicit mixed-execution policy.
        options.AddSessionConfigEntry("session.disable_cpu_ep_fallback", "1");
        if (profilePrefix is not null)
        {
            options.EnableProfiling = true;
            options.ProfileOutputPathPrefix = profilePrefix;
        }
        using var cuda = new OrtCUDAProviderOptions();
        long cap = phase switch
        {
            LatentSyncTemporalTurnRunner.Phase.Encoder or LatentSyncTemporalTurnRunner.Phase.Decoder => VaeArenaBytes,
            LatentSyncTemporalTurnRunner.Phase.Denoiser => UnetArenaBytes,
            _ => throw new ArgumentOutOfRangeException(nameof(phase)),
        };
        cuda.UpdateOptions(new Dictionary<string, string>
        {
            ["device_id"] = deviceIndex.ToString(CultureInfo.InvariantCulture),
            ["gpu_mem_limit"] = cap.ToString(CultureInfo.InvariantCulture),
            ["arena_extend_strategy"] = "kSameAsRequested",
            ["cudnn_conv_algo_search"] = "HEURISTIC",
            ["do_copy_in_default_stream"] = "1",
            ["enable_cuda_graph"] = "0"
        });
        options.AppendExecutionProvider_CUDA(cuda);
        return new InferenceSession(graphPath, options);
    }
}
