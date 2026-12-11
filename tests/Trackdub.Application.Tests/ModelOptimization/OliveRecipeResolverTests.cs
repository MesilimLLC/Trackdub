using System.Text.Json;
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

    [Fact]
    public void Resolve_falls_back_to_auto_opt_when_no_recipe_bindings_declared_and_policy_allows()
    {
        OliveRecipeResolution resolution = _resolver.Resolve(
            "example/kokoro",
            "kokoro",
            [],
            OliveExecutionProvider.Cpu,
            "fp32",
            _recipesRoot,
            profileFallbackPolicy: ModelOptimizationFallbackPolicy.AutoOptAllowed);

        Assert.False(resolution.UseRecipe);
        Assert.False(resolution.IsHardFailure);
        Assert.Contains("No manifest recipe bindings", resolution.FallbackReason, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void Resolve_fails_when_no_recipe_bindings_declared_and_policy_is_none()
    {
        OliveRecipeResolution resolution = _resolver.Resolve(
            "example/kokoro",
            "kokoro",
            [],
            OliveExecutionProvider.Cpu,
            "fp32",
            _recipesRoot,
            profileFallbackPolicy: ModelOptimizationFallbackPolicy.None);

        Assert.False(resolution.UseRecipe);
        Assert.True(resolution.IsHardFailure);
        Assert.Contains("No manifest recipe bindings", resolution.FallbackReason, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void Resolve_falls_back_to_auto_opt_when_partial_bindings_do_not_cover_provider()
    {
        // sortformer declares cpu/dml/cuda/tensorrt support but binds only trt-rtx/fp16
        // with no fallback_policy (None). Non-matching providers must not hard-fail now
        // that the pilot allowlist is gone; they preserve the old AutoOpt behavior.
        var bindings = new[]
        {
            new ModelOptimizationRecipeBinding(
                "sortformer/NvTensorRtRtx/encoder_trtrtx_fp16.json", "trt-rtx", "fp16", Component: "onnx/model.onnx")
        };

        OliveRecipeResolution resolution = _resolver.Resolve(
            "example/sortformer",
            "sortformer",
            bindings,
            OliveExecutionProvider.Cpu,
            "fp32",
            _recipesRoot,
            profileFallbackPolicy: ModelOptimizationFallbackPolicy.None,
            component: "onnx/model.onnx");

        Assert.False(resolution.UseRecipe);
        Assert.False(resolution.IsHardFailure);
        Assert.Contains("No manifest recipe binding matched", resolution.FallbackReason, StringComparison.OrdinalIgnoreCase);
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

    [Fact]
    public void BundledManifest_sortformer_binds_only_trt_rtx_fp16_and_partial_miss_auto_opts()
    {
        // Real-manifest regression for the provider-mismatch finding: sortformer declares
        // cpu/dml/cuda/tensorrt support but its only recipe binding is trt-rtx/fp16 with
        // no fallback_policy. A non-matching provider must AutoOpt, not hard-fail.
        JsonElement sortformer = LoadBundledManifestModel("cgus/diar_streaming_sortformer_4spk-v2.1-onnx");
        var bindings = ReadRecipeBindings(sortformer);
        Assert.Single(bindings);
        Assert.Equal("trt-rtx", bindings[0].Provider);
        Assert.Equal("fp16", bindings[0].Precision);

        string repoRoot = FindRepoRoot();
        string recipesRoot = Path.Join(repoRoot, "resources", "olive-recipes");
        string engineFamily = sortformer.GetProperty("engine_family").GetString()!;

        OliveRecipeResolution miss = _resolver.Resolve(
            "cgus/diar_streaming_sortformer_4spk-v2.1-onnx",
            engineFamily,
            bindings,
            OliveExecutionProvider.Cpu,
            "fp32",
            recipesRoot,
            profileFallbackPolicy: ModelOptimizationFallbackPolicy.None,
            component: "onnx/model.onnx");
        Assert.False(miss.UseRecipe);
        Assert.False(miss.IsHardFailure);
        Assert.Contains("No manifest recipe binding matched", miss.FallbackReason, StringComparison.OrdinalIgnoreCase);

        OliveRecipeResolution hit = _resolver.Resolve(
            "cgus/diar_streaming_sortformer_4spk-v2.1-onnx",
            engineFamily,
            bindings,
            OliveExecutionProvider.TensorRtRtx,
            "fp16",
            recipesRoot,
            profileFallbackPolicy: ModelOptimizationFallbackPolicy.None,
            component: "onnx/model.onnx");
        Assert.True(hit.UseRecipe);
        Assert.Equal("manifest-binding", hit.Source);
        Assert.True(File.Exists(hit.RecipeConfigPath));
    }

    [Fact]
    public void BundledManifest_scrfd_and_silero_declare_no_recipe_bindings()
    {
        // The synthetic provider-mapping theory above must not be mistaken for manifest
        // coverage: neither model declares recipe_bindings today, so with an
        // AutoOptAllowed profile they AutoOpt, and with None they fail closed.
        foreach (string modelId in new[] { "InsightFace/scrfd-500m", "onnx-community/silero-vad" })
        {
            JsonElement entry = LoadBundledManifestModel(modelId);
            Assert.Empty(ReadRecipeBindings(entry));
            string engineFamily = entry.GetProperty("engine_family").GetString()!;

            OliveRecipeResolution allowed = _resolver.Resolve(
                modelId, engineFamily, [], OliveExecutionProvider.Qnn, "int8", _recipesRoot,
                profileFallbackPolicy: ModelOptimizationFallbackPolicy.AutoOptAllowed);
            Assert.False(allowed.UseRecipe);
            Assert.False(allowed.IsHardFailure);

            OliveRecipeResolution blocked = _resolver.Resolve(
                modelId, engineFamily, [], OliveExecutionProvider.Qnn, "int8", _recipesRoot,
                profileFallbackPolicy: ModelOptimizationFallbackPolicy.None);
            Assert.False(blocked.UseRecipe);
            Assert.True(blocked.IsHardFailure);
        }
    }

    private static JsonElement LoadBundledManifestModel(string modelId)
    {
        string manifestPath = Path.Join(
            FindRepoRoot(), "src", "Trackdub.Inference", "Runtime", "ModelManifest", "bundled-models.manifest.json");
        using JsonDocument document = JsonDocument.Parse(File.ReadAllText(manifestPath));
        foreach (JsonElement model in document.RootElement.GetProperty("models").EnumerateArray())
        {
            if (string.Equals(model.GetProperty("model_id").GetString(), modelId, StringComparison.OrdinalIgnoreCase))
            {
                return model.Clone();
            }
        }

        throw new InvalidOperationException($"Model '{modelId}' not found in bundled manifest.");
    }

    private static IReadOnlyList<ModelOptimizationRecipeBinding> ReadRecipeBindings(JsonElement model)
    {
        var bindings = new List<ModelOptimizationRecipeBinding>();
        if (!model.TryGetProperty("optimization", out JsonElement optimization) ||
            !optimization.TryGetProperty("olive", out JsonElement olive) ||
            !olive.TryGetProperty("recipe_bindings", out JsonElement recipeBindings))
        {
            return bindings;
        }

        foreach (JsonElement binding in recipeBindings.EnumerateArray())
        {
            bindings.Add(new ModelOptimizationRecipeBinding(
                binding.GetProperty("config_relative_path").GetString()!,
                binding.TryGetProperty("provider", out JsonElement provider) ? provider.GetString() : null,
                binding.TryGetProperty("precision", out JsonElement precision) ? precision.GetString() : null,
                Component: binding.TryGetProperty("component", out JsonElement component) ? component.GetString() : null));
        }

        return bindings;
    }

    private static string FindRepoRoot()
    {
        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        while (directory is not null)
        {
            string candidate = Path.Join(
                directory.FullName,
                "src",
                "Trackdub.Inference",
                "Runtime",
                "ModelManifest",
                "bundled-models.manifest.json");
            if (File.Exists(candidate))
            {
                return directory.FullName;
            }

            directory = directory.Parent;
        }

        throw new FileNotFoundException("Could not locate bundled-models.manifest.json from the test output directory.");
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
