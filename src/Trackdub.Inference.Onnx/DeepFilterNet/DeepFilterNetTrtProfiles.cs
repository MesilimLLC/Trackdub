namespace Trackdub.Inference.Onnx.DeepFilterNet;

/// <summary>
/// Bounded TensorRT optimization profiles for the three stateful DeepFilterNet3 graphs emitted by
/// <see cref="DeepFilterNetOnnxGraphTransform"/>. Keeping min/opt/max aligned with
/// <see cref="DeepFilterNetStreamingEnhancer.DefaultWindowFrames"/> avoids TRT-RTX's implicit
/// <c>[0, 1, 32767]</c> dynamic profile and lets <c>cache warm</c> build matching EP-context engines.
/// </summary>
internal static class DeepFilterNetTrtProfiles
{
    private const int MinRunFrames = 1;
    private const int OptRunFrames = DeepFilterNetStreamingEnhancer.DefaultWindowFrames;
    private const int MaxRunFrames = DeepFilterNetStreamingEnhancer.DefaultWindowFrames * 2;

    internal static readonly IReadOnlyDictionary<string, string> Enc = BuildEnc();
    internal static readonly IReadOnlyDictionary<string, string> ErbDec = BuildErbDec();
    internal static readonly IReadOnlyDictionary<string, string> DfDec = BuildDfDec();

    internal static IReadOnlyDictionary<string, string>? ForPrefix(string prefix) =>
        prefix switch
        {
            "enc" => Enc,
            "erb" => ErbDec,
            "df" => DfDec,
            _ => null,
        };

    internal static IReadOnlyDictionary<string, string>? ForInputNames(IReadOnlySet<string> inputNames)
    {
        if (inputNames.Contains("feat_erb") && inputNames.Contains("feat_spec") && inputNames.Contains("state_in_enc_0"))
        {
            return Enc;
        }

        if (inputNames.Contains("emb") && inputNames.Contains("e0") && inputNames.Contains("state_in_erb_0"))
        {
            return ErbDec;
        }

        if (inputNames.Contains("emb") && inputNames.Contains("c0") && inputNames.Contains("state_in_df_0"))
        {
            return DfDec;
        }

        return null;
    }

    private static IReadOnlyDictionary<string, string> BuildEnc() => new Dictionary<string, string>(StringComparer.Ordinal)
    {
        ["trt_profile_min_shapes"] = EncShapes(MinRunFrames + DeepFilterNetOnnxInference.EncoderLookbackRows),
        ["trt_profile_opt_shapes"] = EncShapes(OptRunFrames + DeepFilterNetOnnxInference.EncoderLookbackRows),
        ["trt_profile_max_shapes"] = EncShapes(MaxRunFrames + DeepFilterNetOnnxInference.EncoderLookbackRows),
    };

    private static IReadOnlyDictionary<string, string> BuildErbDec() => new Dictionary<string, string>(StringComparer.Ordinal)
    {
        ["trt_profile_min_shapes"] = ErbDecShapes(MinRunFrames),
        ["trt_profile_opt_shapes"] = ErbDecShapes(OptRunFrames),
        ["trt_profile_max_shapes"] = ErbDecShapes(MaxRunFrames),
    };

    private static IReadOnlyDictionary<string, string> BuildDfDec() => new Dictionary<string, string>(StringComparer.Ordinal)
    {
        ["trt_profile_min_shapes"] = DfDecShapes(MinRunFrames),
        ["trt_profile_opt_shapes"] = DfDecShapes(OptRunFrames),
        ["trt_profile_max_shapes"] = DfDecShapes(MaxRunFrames),
    };

    private static string EncShapes(int feedFrames) =>
        $"feat_erb:1x1x{feedFrames}x{DeepFilterNetSignalProcessor.ErbBands},"
        + $"feat_spec:1x2x{feedFrames}x{DeepFilterNetSignalProcessor.NbDf},"
        + $"state_in_enc_0:1x1x{DeepFilterNetOnnxGraphTransform.GruHiddenSize}";

    private static string ErbDecShapes(int runFrames) =>
        $"emb:1x{runFrames}x512,"
        + $"e3:1x64x{runFrames}x8,"
        + $"e2:1x64x{runFrames}x8,"
        + $"e1:1x64x{runFrames}x16,"
        + $"e0:1x64x{runFrames}x{DeepFilterNetSignalProcessor.ErbBands},"
        + $"state_in_erb_0:1x1x{DeepFilterNetOnnxGraphTransform.GruHiddenSize},"
        + $"state_in_erb_1:1x1x{DeepFilterNetOnnxGraphTransform.GruHiddenSize}";

    private static string DfDecShapes(int runFrames) =>
        $"emb:1x{runFrames}x512,"
        + $"c0:1x64x{runFrames + DeepFilterNetOnnxInference.DfC0LookbackRows}x{DeepFilterNetSignalProcessor.NbDf},"
        + $"state_in_df_0:1x1x{DeepFilterNetOnnxGraphTransform.GruHiddenSize},"
        + $"state_in_df_1:1x1x{DeepFilterNetOnnxGraphTransform.GruHiddenSize}";
}
