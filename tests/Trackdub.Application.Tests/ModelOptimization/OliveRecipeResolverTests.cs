using Trackdub.Application.ModelOptimization;
using Trackdub.Contracts.ModelOptimization;
using Trackdub.Domain;

namespace Trackdub.Application.Tests.ModelOptimization;

public sealed class OliveRecipeResolverTests : IDisposable
{
    private readonly string _recipesRoot;
    private readonly OliveRecipeResolver _resolver = new();

    public OliveRecipeResolverTests()
    {
        _recipesRoot = Path.Join(Path.GetTempPath(), "Trackdub.OliveRecipeResolver.Tests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_recipesRoot);
    }

    [Fact]
    public void Resolve_uses_explicit_override_when_file_exists()
    {
        string overridePath = WriteRecipe("override.json", "{}");

        OliveRecipeResolution resolution = _resolver.Resolve(
            "openai/whisper-tiny",
            "whisper-genai",
            [],
            OliveExecutionProvider.Dml,
            "int8",
            _recipesRoot,
            overridePath);

        Assert.True(resolution.UseRecipe);
        Assert.Equal(overridePath, resolution.RecipeConfigPath);
        Assert.Equal("modellab-override", resolution.Source);
        Assert.False(resolution.IsHardFailure);
    }

    [Fact]
    public void Resolve_fails_hard_when_override_missing()
    {
        OliveRecipeResolution resolution = _resolver.Resolve(
            "openai/whisper-tiny",
            "whisper-genai",
            [],
            OliveExecutionProvider.Dml,
            "int8",
            _recipesRoot,
            explicitRecipeConfigPath: Path.Join(_recipesRoot, "missing.json"));

        Assert.False(resolution.UseRecipe);
        Assert.True(resolution.IsHardFailure);
    }

    [Fact]
    public void Resolve_matches_manifest_binding_for_pilot_family()
    {
        string configPath = WriteRecipe("openai-whisper-tiny/cpu/whisper-tiny_cpu_int8.json", "{}");
        var bindings = new[]
        {
            new ModelOptimizationRecipeBinding("openai-whisper-tiny/cpu/whisper-tiny_cpu_int8.json", "dml", "int8")
        };

        OliveRecipeResolution resolution = _resolver.Resolve(
            "openai/whisper-tiny",
            "whisper-genai",
            bindings,
            OliveExecutionProvider.Dml,
            "int8",
            _recipesRoot);

        Assert.True(resolution.UseRecipe);
        Assert.Equal(configPath, resolution.RecipeConfigPath);
        Assert.Equal("manifest-binding", resolution.Source);
    }

    [Fact]
    public void Resolve_falls_back_to_auto_opt_when_recipes_root_missing()
    {
        var bindings = new[]
        {
            new ModelOptimizationRecipeBinding("openai-whisper-tiny/cpu/whisper-tiny_cpu_int8.json", "dml", "int8")
        };

        OliveRecipeResolution resolution = _resolver.Resolve(
            "openai/whisper-tiny",
            "whisper-genai",
            bindings,
            OliveExecutionProvider.Dml,
            "int8",
            recipesRoot: null);

        Assert.False(resolution.UseRecipe);
        Assert.Contains("not configured", resolution.FallbackReason, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void Resolve_fails_when_binding_missing_and_policy_is_not_auto_opt()
    {
        var bindings = new[]
        {
            new ModelOptimizationRecipeBinding(
                "openai-whisper-tiny/dml/missing_recipe.json",
                "dml",
                "int8",
                FallbackPolicy: ModelOptimizationFallbackPolicy.BaseVariantAllowed)
        };

        OliveRecipeResolution resolution = _resolver.Resolve(
            "openai/whisper-tiny",
            "whisper-genai",
            bindings,
            OliveExecutionProvider.Dml,
            "int8",
            _recipesRoot,
            profileFallbackPolicy: ModelOptimizationFallbackPolicy.AutoOptAllowed);

        Assert.False(resolution.UseRecipe);
        Assert.True(resolution.IsHardFailure);
        Assert.Contains("Recipe config missing", resolution.FallbackReason, StringComparison.OrdinalIgnoreCase);
    }

    // An unmatched binding and a profile with no bindings both defer to the declared policy.
    [Theory]
    [InlineData(ModelOptimizationFallbackPolicy.AutoOptAllowed, false, false)]
    [InlineData(ModelOptimizationFallbackPolicy.None, false, true)]
    [InlineData(ModelOptimizationFallbackPolicy.AutoOptAllowed, true, false)]
    [InlineData(ModelOptimizationFallbackPolicy.None, true, true)]
    public void Resolve_without_a_matching_binding_follows_declared_fallback_policy(
        ModelOptimizationFallbackPolicy policy,
        bool hasNonMatchingBinding,
        bool expectHardFailure)
    {
        ModelOptimizationRecipeBinding[] bindings = hasNonMatchingBinding
            ? [new("sortformer/NvTensorRtRtx/encoder_trtrtx_fp16.json", "trt-rtx", "fp16", Component: "onnx/model.onnx")]
            : [];

        OliveRecipeResolution resolution = _resolver.Resolve(
            "example/sortformer",
            "sortformer",
            bindings,
            OliveExecutionProvider.Cpu,
            "fp32",
            _recipesRoot,
            profileFallbackPolicy: policy,
            component: "onnx/model.onnx");

        Assert.False(resolution.UseRecipe);
        Assert.Equal(expectHardFailure, resolution.IsHardFailure);
        Assert.Contains(
            hasNonMatchingBinding ? "No manifest recipe binding matched" : "No manifest recipe bindings",
            resolution.FallbackReason,
            StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void Resolve_fails_when_matched_binding_recipe_is_missing_and_policy_is_none()
    {
        var bindings = new[]
        {
            new ModelOptimizationRecipeBinding(
                "sortformer/NvTensorRtRtx/missing_fp16.json", "trt-rtx", "fp16", Component: "onnx/model.onnx")
        };

        OliveRecipeResolution resolution = _resolver.Resolve(
            "example/sortformer",
            "sortformer",
            bindings,
            OliveExecutionProvider.TensorRtRtx,
            "fp16",
            _recipesRoot,
            profileFallbackPolicy: ModelOptimizationFallbackPolicy.None,
            component: "onnx/model.onnx");

        Assert.False(resolution.UseRecipe);
        Assert.True(resolution.IsHardFailure);
        Assert.Contains("Recipe config missing", resolution.FallbackReason, StringComparison.OrdinalIgnoreCase);
    }

    [Theory]
    [InlineData("scrfd", OliveExecutionProvider.Qnn, "qnn", "scrfd/QNN/scrfd_500m_qnn_int8.json")]
    [InlineData("silero-vad", OliveExecutionProvider.OpenVino, "openvino", "silero-vad/OpenVINO/model_openvino_int8.json")]
    [InlineData("sortformer", OliveExecutionProvider.VitisAi, "vitisai", "sortformer/VitisAI/model_vitisai_int8.json")]
    public void Resolve_maps_provider_keys_for_non_generative_families_synthetic_bindings(
        string engineFamily,
        OliveExecutionProvider provider,
        string providerKey,
        string relativePath)
    {
        const string precision = "int8";
        string configPath = WriteRecipe(relativePath, "{}");
        var bindings = new[]
        {
            new ModelOptimizationRecipeBinding(relativePath, providerKey, precision)
        };

        OliveRecipeResolution resolution = _resolver.Resolve(
            $"example/{engineFamily}",
            engineFamily,
            bindings,
            provider,
            precision,
            _recipesRoot);

        Assert.True(resolution.UseRecipe);
        Assert.Equal(configPath, resolution.RecipeConfigPath);
        Assert.Equal("manifest-binding", resolution.Source);
    }

    [Fact]
    public void Resolve_disambiguates_same_provider_and_precision_bindings_by_component()
    {
        string encoderPath = WriteRecipe("nemotron/NvTensorRtRtx/encoder_trtrtx_fp16.json", "{}");
        string decoderJointPath = WriteRecipe("nemotron/NvTensorRtRtx/decoder_joint_trtrtx_fp16.json", "{}");
        var bindings = new[]
        {
            new ModelOptimizationRecipeBinding(
                "nemotron/NvTensorRtRtx/encoder_trtrtx_fp16.json", "trt-rtx", "fp16", Component: "encoder.onnx"),
            new ModelOptimizationRecipeBinding(
                "nemotron/NvTensorRtRtx/decoder_joint_trtrtx_fp16.json", "trt-rtx", "fp16", Component: "decoder_joint.onnx"),
        };

        OliveRecipeResolution encoderResolution = _resolver.Resolve(
            "example/two-component-model",
            "nemotron-asr",
            bindings,
            OliveExecutionProvider.TensorRtRtx,
            "fp16",
            _recipesRoot,
            component: "encoder.onnx");
        Assert.True(encoderResolution.UseRecipe);
        Assert.Equal(encoderPath, encoderResolution.RecipeConfigPath);

        OliveRecipeResolution decoderJointResolution = _resolver.Resolve(
            "example/two-component-model",
            "nemotron-asr",
            bindings,
            OliveExecutionProvider.TensorRtRtx,
            "fp16",
            _recipesRoot,
            component: "decoder_joint.onnx");
        Assert.True(decoderJointResolution.UseRecipe);
        Assert.Equal(decoderJointPath, decoderJointResolution.RecipeConfigPath);

        // Distinct components must not collide under FirstOrDefault: each call above must
        // resolve to its own component's config, not silently return the encoder's for both.
        Assert.NotEqual(encoderResolution.RecipeConfigPath, decoderJointResolution.RecipeConfigPath);
    }

    private string WriteRecipe(string relativePath, string contents)
    {
        string fullPath = Path.Join(_recipesRoot, relativePath.Replace('/', Path.DirectorySeparatorChar));
        Directory.CreateDirectory(Path.GetDirectoryName(fullPath)!);
        File.WriteAllText(fullPath, contents);
        return fullPath;
    }

    public void Dispose()
    {
        if (Directory.Exists(_recipesRoot))
        {
            Directory.Delete(_recipesRoot, recursive: true);
        }
    }
}
