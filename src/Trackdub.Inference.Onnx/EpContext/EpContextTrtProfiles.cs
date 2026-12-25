using System.Text.Json;
using Microsoft.ML.OnnxRuntime;
using Trackdub.Inference.Onnx.DeepFilterNet;
using Trackdub.Inference.Onnx.Whisper;
using Trackdub.Inference.Onnx.Madlad;
using Trackdub.Inference.Onnx.NemotronAsr;
using Trackdub.Inference.Onnx.ParakeetTdt;
using Trackdub.Inference.Onnx.Qwen3Asr;
using Trackdub.Inference.Onnx.SortFormer;
using Trackdub.Inference.Onnx.SepFormer;

namespace Trackdub.Inference.Onnx.EpContext;

/// <summary>
/// Resolves the TensorRT optimization profile a production session passes for a given graph, so
/// EP-context AOT builds the same engine. Without it TRT-RTX assumes a fully dynamic range, which
/// some graphs (SortFormer streaming) cannot satisfy, and CompileModel() emits no engine.
/// </summary>
internal static class EpContextTrtProfiles
{
    private const string MelBinsSidecarName = "preprocessor_config.json";

    public static IReadOnlyDictionary<string, string>? Resolve(string sourceModelPath) =>
        Resolve(sourceModelPath, out _);

    /// <summary>
    /// Resolves the production profile for <paramref name="sourceModelPath"/>. A non-null
    /// <paramref name="failureReason"/> means the graph is a Whisper encoder whose mel-bin
    /// sidecar could not be read; callers must surface that as a failed item instead of
    /// treating the null profile as "this graph has no profile".
    /// </summary>
    internal static IReadOnlyDictionary<string, string>? Resolve(
        string sourceModelPath,
        out string? failureReason)
    {
        failureReason = null;
        if (Chatterbox.ChatterboxTrtProfiles.Resolve(sourceModelPath) is { } chatterboxProfile)
        {
            return chatterboxProfile;
        }

        if (MadladTrtProfiles.Resolve(sourceModelPath) is { } madladProfile)
        {
            return madladProfile;
        }

        if (Qwen3AsrTrtProfiles.Resolve(sourceModelPath) is { } qwen3Profile)
        {
            return qwen3Profile;
        }

        IReadOnlyCollection<string> inputNames;
        try
        {
            // Metadata only: a CPU session never touches the TRT plugin. Disable graph rewrites
            // so FP16 exports don't fail Windows ML CPU session initialization.
            using var optionsForMetadata = new SessionOptions
            {
                GraphOptimizationLevel = GraphOptimizationLevel.ORT_DISABLE_ALL,
            };
            using InferenceSession session = new(sourceModelPath, optionsForMetadata);
            inputNames = session.InputMetadata.Keys.ToArray();
            if (string.Equals(Path.GetFileName(sourceModelPath), "sepformer.onnx", StringComparison.OrdinalIgnoreCase)
                && inputNames.Count == 1 && inputNames.Contains("mix", StringComparer.Ordinal))
            {
                return SepFormerOnnxSeparator.SeparatorTrtOptions;
            }

            // No-past whisper decoder: the hidden width comes from the declared dims, so the
            // profile needs the opened session, not just names.
            if (session.InputMetadata.ContainsKey("input_ids")
                && session.InputMetadata.ContainsKey("encoder_hidden_states"))
            {
                return WhisperOnnxAudioTranscriptionEngine.BuildTrtDecoderOptions(sourceModelPath);
            }

            if (IsParakeetDecoderJoint(sourceModelPath, session.InputMetadata.Keys))
            {
                return ParakeetTdtOnnxAudioTranscriptionEngine.BuildTrtDecoderOptions(sourceModelPath);
            }

            if (IsNemotronDecoderJoint(sourceModelPath, session.InputMetadata.Keys))
            {
                return NemotronAsr.NemotronAsrEncoderTrtProfiles.BuildRuntimeDecoderOptions(sourceModelPath);
            }

            // Match only the production Whisper encoder layout. LatentSync exports a unary
            // whisper_encoder.onnx directly under its bundle root, and production creates that
            // session without caller TRT options, so stamping it here would invalidate reuse.
            if (IsWhisperEncoderLayout(sourceModelPath)
                && session.InputMetadata.Count == 1
                && session.InputMetadata.TryGetValue("input_features", out NodeMetadata? featuresMeta))
            {
                if (!TryResolveWhisperMelBins(sourceModelPath, featuresMeta, out int melBins, out failureReason))
                {
                    return null;
                }

                return WhisperOnnxAudioTranscriptionEngine.BuildTrtEncoderOptions(melBins);
            }
        }
        catch (Exception)
        {
            // Warm/benchmark profile lookup must never abort on one unreadable model:
            // BuildTrtDecoderOptions and InferenceSession can surface non-ORT failures
            // (missing file, native load, IO) in addition to OnnxRuntimeException.
            return null;
        }

        return Resolve(inputNames);
    }

    /// <summary>
    /// Parakeet-TDT and Nemotron decoder_joint share the same five input names, so names alone
    /// cannot distinguish them. Production file names can: Parakeet ships
    /// <c>decoder_joint-model.onnx</c>, Nemotron ships <c>decoder_joint.onnx</c> (whose production
    /// decoder TRT options are empty). Only the Parakeet file gets Parakeet profile stamps.
    /// </summary>
    internal static bool IsParakeetDecoderJoint(string sourceModelPath, IEnumerable<string> inputNames)
    {
        if (!string.Equals(
                Path.GetFileName(sourceModelPath),
                "decoder_joint-model.onnx",
                StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        var names = new HashSet<string>(inputNames, StringComparer.Ordinal);
        return names.Contains("encoder_outputs")
            && names.Contains("targets")
            && names.Contains("target_length")
            && names.Contains("input_states_1")
            && names.Contains("input_states_2");
    }

    internal static bool IsNemotronDecoderJoint(string sourceModelPath, IEnumerable<string> inputNames)
    {
        if (!string.Equals(
                Path.GetFileName(sourceModelPath),
                "decoder_joint.onnx",
                StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        var names = new HashSet<string>(inputNames, StringComparer.Ordinal);
        return names.Contains("encoder_outputs")
            && names.Contains("targets")
            && names.Contains("target_length")
            && names.Contains("input_states_1")
            && names.Contains("input_states_2");
    }

    private static bool IsWhisperEncoderLayout(string sourceModelPath)
    {
        string modelDirectory = Path.GetDirectoryName(Path.GetFullPath(sourceModelPath)) ?? string.Empty;
        string modelFileName = Path.GetFileName(sourceModelPath);
        bool isWhisperEncoderName = modelFileName.Contains("encoder_model", StringComparison.OrdinalIgnoreCase)
            || string.Equals(modelFileName, "whisper_encoder.onnx", StringComparison.OrdinalIgnoreCase);
        if (!isWhisperEncoderName)
        {
            return false;
        }

        // LatentSync's Whisper encoder sits beside unet.onnx in its bundle root and production
        // creates it without caller TRT options, so it must keep the default dynamic profile.
        // Standalone exports outside an onnx/ directory (benchmark profile mode) still resolve.
        string? bundleRoot = string.Equals(Path.GetFileName(modelDirectory), "onnx", StringComparison.OrdinalIgnoreCase)
            ? Path.GetDirectoryName(modelDirectory)
            : modelDirectory;
        return bundleRoot is null || !File.Exists(Path.Join(bundleRoot, "unet.onnx"));
    }

    private static bool TryResolveWhisperMelBins(
        string sourceModelPath,
        NodeMetadata featuresMeta,
        out int melBins,
        out string? failureReason)
    {
        failureReason = null;
        string? modelDir = Path.GetDirectoryName(Path.GetFullPath(sourceModelPath));
        if (string.IsNullOrEmpty(modelDir))
        {
            melBins = 0;
            failureReason =
                $"Cannot resolve the Whisper model root for '{sourceModelPath}', so '{MelBinsSidecarName}' cannot be read.";
            return false;
        }

        string candidateRoot = string.Equals(Path.GetFileName(modelDir), "onnx", StringComparison.OrdinalIgnoreCase)
            ? Path.GetDirectoryName(modelDir) ?? modelDir
            : modelDir;
        string configPath = Path.Join(candidateRoot, MelBinsSidecarName);
        try
        {
            melBins = WhisperOnnxAudioTranscriptionEngine.ReadMelBins(candidateRoot);
            if (!File.Exists(configPath)
                && featuresMeta.Dimensions.Length >= 2
                && featuresMeta.Dimensions[1] > 0
                && featuresMeta.Dimensions[1] != melBins)
            {
                failureReason =
                    $"Cannot resolve Whisper mel-bin sidecar '{configPath}': it is missing, but the model graph declares {featuresMeta.Dimensions[1]} mel bins while production uses the default {melBins}.";
                melBins = 0;
                return false;
            }

            return true;
        }
        catch (Exception ex) when (ex is JsonException or IOException or UnauthorizedAccessException)
        {
            melBins = 0;
            failureReason = $"Cannot read Whisper mel-bin sidecar '{configPath}': {ex.Message}";
            return false;
        }
    }

    internal static IReadOnlyDictionary<string, string>? Resolve(IReadOnlyCollection<string> inputNames)
    {
        var names = new HashSet<string>(inputNames, StringComparer.Ordinal);
        if (SortFormerDiarizationEngine.IsStreamingExportInputSet(names))
        {
            return SortFormerDiarizationEngine.TrtOptions;
        }

        if (SortFormerRtxSplit.IsTailInputSet(names))
        {
            return SortFormerDiarizationEngine.SplitTailTrtOptions;
        }

        if (names.Contains("processed_signal") && names.Contains("cache_last_channel"))
        {
            return NemotronAsrEncoderTrtProfiles.BuildOptions(hasPromptInput: names.Contains("prompt_index"));
        }

        if (names.Count == 2 && names.Contains("audio_signal") && names.Contains("length"))
        {
            return ParakeetTdtOnnxAudioTranscriptionEngine.TrtEncoderOptions;
        }

        if (DeepFilterNetTrtProfiles.ForInputNames(names) is { } dfnProfile)
        {
            return dfnProfile;
        }

        return null;
    }

    /// <summary>
    /// Parses the registered opt profile ("name:1x2x3,...") into per-input shapes, so benchmark
    /// input generation can match the engine's baked optimization point.
    /// </summary>
    internal static IReadOnlyDictionary<string, int[]>? ResolveOptShapes(string sourceModelPath)
    {
        if (Resolve(sourceModelPath) is not { } options
            || !options.TryGetValue("trt_profile_opt_shapes", out string? spec))
        {
            return null;
        }

        var shapes = new Dictionary<string, int[]>(StringComparer.Ordinal);
        foreach (string entry in spec.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
        {
            var colon = entry.IndexOf(':');
            if (colon <= 0)
            {
                continue;
            }

            var dims = entry[(colon + 1)..]
                .Split('x', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                .Select(part => int.TryParse(part, out int value) ? value : -1)
                .ToArray();
            if (dims.Length == 0 || dims.Any(d => d < 0))
            {
                continue;
            }

            shapes[entry[..colon]] = dims;
        }

        return shapes.Count == 0 ? null : shapes;
    }
}
