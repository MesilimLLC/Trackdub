using Microsoft.ML.OnnxRuntime;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Chatterbox;
using Trackdub.Inference.Onnx.EpContext;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class ChatterboxTrtProfilesTests
{
    [Theory]
    [InlineData("conditional_decoder.onnx", 1)]
    [InlineData("speech_encoder.onnx", -1)]
    public void SessionOverrideOnlySpecializesTheDecoderBatch(string fileName, int expectedBatch) =>
        AssertBatchDimension(
            fileName,
            expectedBatch,
            modelPath =>
            {
                var options = new SessionOptions();
                ChatterboxTrtProfiles.ApplySessionOptions(options, modelPath);
                return options;
            });

    [Theory]
    [InlineData(ExecutionProviderKind.TensorRTRtx, 1)]
    [InlineData(ExecutionProviderKind.Cpu, -1)]
    public void ProviderSessionOptionsSpecializeTheDecoderBatchForTensorRtRtxOnly(
        ExecutionProviderKind provider,
        int expectedBatch) =>
        AssertBatchDimension(
            "conditional_decoder.onnx",
            expectedBatch,
            modelPath => OnnxExecutionSessionFactory.CreateSessionOptionsForTesting(provider, modelPath));

    private static void AssertBatchDimension(
        string fileName,
        int expectedBatch,
        Func<string, SessionOptions> createOptions)
    {
        byte[] model = Convert.FromBase64String(
            "CAk6YAoQCgF4EgF5IghJZGVudGl0eRIOYmF0Y2gtaWRlbnRpdHlaHQoBeBIYChYIARISCgwSCmJhdGNoX3NpemUKAggCYh0KAXkSGAoWCAESEgoMEgpiYXRjaF9zaXplCgIIAkIECgAQDQ==");
        string directory = Path.Join(Path.GetTempPath(), $"chatterbox-profile-{Guid.NewGuid():N}");
        string modelPath = Path.Join(directory, fileName);
        try
        {
            Directory.CreateDirectory(directory);
            File.WriteAllBytes(modelPath, model);
            using SessionOptions options = createOptions(modelPath);
            using var session = new InferenceSession(modelPath, options);
            Assert.Equal(expectedBatch, session.InputMetadata["x"].Dimensions[0]);
        }
        finally
        {
            File.Delete(modelPath);
            if (Directory.Exists(directory))
            {
                Directory.Delete(directory);
            }
        }
    }

    [Theory]
    [InlineData("conditional_decoder.onnx")]
    [InlineData("conditional_decoder_fp16.onnx")]
    [InlineData("conditional_decoder_quantized.onnx")]
    [InlineData("conditional_decoder_q4.onnx")]
    [InlineData("conditional_decoder_q4f16.onnx")]
    public void DecoderProfilesUseValidTokenLengthsAndMatchAot(string modelPath)
    {
        IReadOnlyDictionary<string, string>? profile = ChatterboxTrtProfiles.Resolve(modelPath);
        Assert.NotNull(profile);
        Assert.Equal("speech_tokens:1x2,speaker_embeddings:1x192,speaker_features:1x1x80", profile["trt_profile_min_shapes"]);
        Assert.Equal("speech_tokens:1x350,speaker_embeddings:1x192,speaker_features:1x500x80", profile["trt_profile_opt_shapes"]);
        Assert.Equal("speech_tokens:1x1277,speaker_embeddings:1x192,speaker_features:1x1024x80", profile["trt_profile_max_shapes"]);
        Assert.Equal(profile, EpContextTrtProfiles.Resolve(modelPath));
    }

    [Theory]
    [InlineData("language_model.onnx")]
    [InlineData("speech_encoder.onnx")]
    [InlineData("other_conditional_decoder.onnx")]
    public void UnrelatedGraphsKeepTheirOptions(string modelPath)
    {
        var caller = new Dictionary<string, string> { ["enable_cuda_graph"] = "0" };
        Assert.Null(ChatterboxTrtProfiles.Resolve(modelPath));
        Assert.Same(caller, ChatterboxTrtProfiles.WithDefaults(modelPath, caller));
    }

    [Fact]
    public void DefaultsPreserveExplicitCallerProfilesWithoutMutatingThem()
    {
        var caller = new Dictionary<string, string>
        {
            ["trt_profile_max_shapes"] = "speech_tokens:1x2048,speaker_embeddings:1x192,speaker_features:1x2048x80",
            ["enable_cuda_graph"] = "0"
        };
        IReadOnlyDictionary<string, string>? merged =
            ChatterboxTrtProfiles.WithDefaults("conditional_decoder.onnx", caller);
        Assert.NotNull(merged);
        Assert.Equal(caller["trt_profile_max_shapes"], merged["trt_profile_max_shapes"]);
        Assert.Equal("0", merged["enable_cuda_graph"]);
        Assert.True(merged.ContainsKey("trt_profile_min_shapes"));
        Assert.Equal(2, caller.Count);
    }

    [Fact]
    public void CompileIdentityIncludesTheStaticBatchSpecialization()
    {
        var options = new Dictionary<string, string>();
        string decoderIdentity = EpContextLoadPathResolver.BuildCompileOptionsIdentity("conditional_decoder.onnx", options);
        string unrelatedIdentity = EpContextLoadPathResolver.BuildCompileOptionsIdentity("speech_encoder.onnx", options);
        Assert.Contains(ChatterboxTrtProfiles.SessionIdentity, decoderIdentity, StringComparison.Ordinal);
        Assert.DoesNotContain(ChatterboxTrtProfiles.SessionIdentity, unrelatedIdentity, StringComparison.Ordinal);
    }

    [Fact]
    public void DefaultProfilesChangeThePoolFingerprint()
    {
        string defaultFingerprint = OnnxExecutionSessionFactory.BuildSessionOptionsFingerprintForTuning(
            ExecutionProviderKind.TensorRTRtx,
            WindowsMlExecutionDevicePolicy.Explicit,
            additionalTrtOptions: null);
        string decoderFingerprint = OnnxExecutionSessionFactory.BuildSessionOptionsFingerprintForTuning(
            ExecutionProviderKind.TensorRTRtx,
            WindowsMlExecutionDevicePolicy.Explicit,
            ChatterboxTrtProfiles.WithDefaults("conditional_decoder.onnx", null));
        Assert.NotEqual(defaultFingerprint, decoderFingerprint);
    }
}
