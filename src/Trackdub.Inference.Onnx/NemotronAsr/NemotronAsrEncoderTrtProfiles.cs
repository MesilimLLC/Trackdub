using System.Collections.Concurrent;
using Microsoft.ML.OnnxRuntime;

namespace Trackdub.Inference.Onnx.NemotronAsr;

internal static class NemotronAsrEncoderTrtProfiles
{
    // Shapes must match the bundled encoder.onnx inputs: processed_signal is mel-major
    // [B,128,T=65] and caches are layers-first ([24,1,56,1024] / [24,1,1024,8]).
    private const string ProfileWithoutPromptIndex =
        "processed_signal:1x128x65,processed_signal_length:1,cache_last_channel:24x1x56x1024,cache_last_time:24x1x1024x8,cache_last_channel_len:1";

    private const string PromptIndexSuffix = ",prompt_index:1";

    private static readonly ConcurrentDictionary<string, bool> PromptInputCache =
        new(StringComparer.OrdinalIgnoreCase);

    private static readonly ConcurrentDictionary<string, IReadOnlyDictionary<string, string>> DecoderProfileCache =
        new(StringComparer.OrdinalIgnoreCase);

    internal static IReadOnlyDictionary<string, string> BuildOptions(string encoderModelPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(encoderModelPath);
        return BuildOptions(EncoderHasPromptInput(encoderModelPath));
    }

    internal static IReadOnlyDictionary<string, string> BuildOptions(bool hasPromptInput)
    {
        string shapes = hasPromptInput
            ? ProfileWithoutPromptIndex + PromptIndexSuffix
            : ProfileWithoutPromptIndex;

        return new Dictionary<string, string>
        {
            // Bundled Nemotron export expects mel-major [B,mel,T]; TRT profiles must match encoder inputs.
            ["trt_profile_min_shapes"] = shapes,
            ["trt_profile_max_shapes"] = shapes,
            ["trt_profile_opt_shapes"] = shapes,
        };
    }

    internal static IReadOnlyDictionary<string, string> BuildDecoderOptions(string decoderModelPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(decoderModelPath);
        string fullPath = Path.GetFullPath(decoderModelPath);
        string cacheKey = string.Concat(fullPath, "\n", Pool.SessionPoolKey.HashModelContent(fullPath) ?? "path-identity");
        return DecoderProfileCache.GetOrAdd(cacheKey, static key =>
        {
            string path = key.Split('\n', 2)[0];
            using var options = new Microsoft.ML.OnnxRuntime.SessionOptions
            {
                GraphOptimizationLevel = GraphOptimizationLevel.ORT_DISABLE_ALL,
            };
            using InferenceSession session = new(path, options);
            IReadOnlyDictionary<string, NodeMetadata> meta = session.InputMetadata;
            int encoderHidden = meta.TryGetValue("encoder_outputs", out NodeMetadata? encMeta)
                && encMeta.Dimensions.Length >= 2 && encMeta.Dimensions[1] > 0
                ? encMeta.Dimensions[1]
                : 1024;
            int stateLayers = meta.TryGetValue("input_states_1", out NodeMetadata? stateMeta)
                && stateMeta.Dimensions.Length >= 1 && stateMeta.Dimensions[0] > 0
                ? stateMeta.Dimensions[0]
                : 2;
            int stateHidden = meta.TryGetValue("input_states_1", out NodeMetadata? stateMeta2)
                && stateMeta2.Dimensions.Length >= 3 && stateMeta2.Dimensions[2] > 0
                ? stateMeta2.Dimensions[2]
                : 640;
            return BuildDecoderOptions(encoderHidden, stateLayers, stateHidden);
        });
    }

    internal static IReadOnlyDictionary<string, string> BuildDecoderOptions(
        int encoderHidden = 1024,
        int stateLayers = 2,
        int stateHidden = 640)
    {
        string shapes =
            $"encoder_outputs:1x{encoderHidden}x1,"
            + "targets:1x1,"
            + "target_length:1,"
            + $"input_states_1:{stateLayers}x1x{stateHidden},"
            + $"input_states_2:{stateLayers}x1x{stateHidden}";
        return new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["trt_profile_min_shapes"] = shapes,
            ["trt_profile_opt_shapes"] = shapes,
            ["trt_profile_max_shapes"] = shapes,
        };
    }

    internal static IReadOnlyDictionary<string, string> BuildRuntimeDecoderOptions(string decoderModelPath)
    {
        var decoder = new Dictionary<string, string>(BuildDecoderOptions(decoderModelPath), StringComparer.Ordinal)
        {
            ["enable_cuda_graph"] = "0",
        };
        return decoder;
    }

    // BuildOptions stays free of enable_cuda_graph so EpContextTrtProfiles and explicit benchmark
    // harnesses control capture mode. BuildRuntimeOptions opts both encoder and decoder out of
    // TRT-RTX CUDA graph capture ("enable_cuda_graph" = "0"): compute-sanitizer --tool memcheck
    // --track-stream-ordered-races all on RTX 5070 / TRT-RTX 1.7 caught a use-before-alloc
    // stream-ordered allocation race in cuGraphLaunch and a 0xC0000005 crash inside
    // NemotronAsrGreedyDecoder.Decode -> RunWithBinding with capture enabled, whereas
    // enable_cuda_graph = "0" passes both memcheck and initcheck with 0 errors.

    internal static SessionOptions BuildRuntimeOptions(string encoderModelPath, string? decoderModelPath = null)
    {
        IReadOnlyDictionary<string, string> decoderProfile = !string.IsNullOrWhiteSpace(decoderModelPath)
            && File.Exists(decoderModelPath)
            ? BuildDecoderOptions(decoderModelPath)
            : BuildDecoderOptions();
        return BuildRuntimeOptions(EncoderHasPromptInput(encoderModelPath), decoderProfile);
    }

    internal static SessionOptions BuildRuntimeOptions(
        bool hasPromptInput,
        IReadOnlyDictionary<string, string>? decoderProfile = null)
    {
        var encoder = new Dictionary<string, string>(BuildOptions(hasPromptInput), StringComparer.Ordinal)
        {
            ["enable_cuda_graph"] = "0",
        };
        var decoder = new Dictionary<string, string>(
            decoderProfile ?? BuildDecoderOptions(),
            StringComparer.Ordinal)
        {
            ["enable_cuda_graph"] = "0",
        };
        return new SessionOptions(encoder, decoder);
    }

    internal sealed record SessionOptions(
        IReadOnlyDictionary<string, string> Encoder,
        IReadOnlyDictionary<string, string> Decoder);

    // Opt-in validation harnesses select their capture mode explicitly.
    internal static readonly IReadOnlyDictionary<string, string> DecoderJointCudaGraphOptions =
        new Dictionary<string, string>(StringComparer.Ordinal)
        {
            ["enable_cuda_graph"] = "1",
        };

    internal static bool EncoderHasPromptInput(string encoderModelPath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(encoderModelPath);
        return PromptInputCache.GetOrAdd(encoderModelPath, static path =>
        {
            using InferenceSession session = new(path);
            return session.InputMetadata.ContainsKey("prompt_index");
        });
    }
}
