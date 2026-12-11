using System.Text.Json;
using Trackdub.Application.ModelOptimization;
using Trackdub.Contracts.ModelOptimization;
using Trackdub.Domain;

namespace Trackdub.Application.Tests.ModelOptimization;

// Resolves the real bundled manifest entries, so the declared fallback policies and bindings
// stay in step with the resolver.
public sealed class OliveRecipeResolverBundledManifestTests : IDisposable
{
    private readonly string _recipesRoot;
    private readonly OliveRecipeResolver _resolver = new();

    public OliveRecipeResolverBundledManifestTests()
    {
        _recipesRoot = Path.Join(Path.GetTempPath(), "Trackdub.OliveRecipeResolver.BundledTests", Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(_recipesRoot);
    }

    [Fact]
    public void BundledManifest_sortformer_binds_only_trt_rtx_fp16_and_partial_miss_auto_opts()
    {
        JsonElement sortformer = LoadBundledManifestModel("cgus/diar_streaming_sortformer_4spk-v2.1-onnx");
        var bindings = ReadRecipeBindings(sortformer);
        Assert.Single(bindings);
        Assert.Equal("trt-rtx", bindings[0].Provider);
        Assert.Equal("fp16", bindings[0].Precision);
        ModelOptimizationFallbackPolicy policy = ReadProfileFallbackPolicy(sortformer);
        Assert.Equal(ModelOptimizationFallbackPolicy.AutoOptAllowed, policy);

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
            profileFallbackPolicy: policy,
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
            profileFallbackPolicy: policy,
            component: "onnx/model.onnx");
        Assert.True(hit.UseRecipe);
        Assert.Equal("manifest-binding", hit.Source);
        Assert.True(File.Exists(hit.RecipeConfigPath));
    }

    // Former non-pilot families always auto-optimized and now declare auto_opt_allowed;
    // pilot profiles that never declared a policy keep failing closed on a binding miss.
    [Theory]
    [InlineData("csukuangfj/sherpa-onnx-spleeter-2stems", false)]
    [InlineData("tonythethompson/qwen3-asr-0.6b-onnx", false)]
    [InlineData("tonythethompson/qwen3-asr-1.7b-onnx", false)]
    [InlineData("tonythethompson/nemotron-3.5-asr-streaming-0.6b-onnx", false)]
    [InlineData("tonythethompson/parakeet-tdt-0.6b-v3-onnx", false)]
    [InlineData("google/madlad400-3b-mt", false)]
    [InlineData("onnx-community/whisper-base", true)]
    public void BundledManifest_profile_policy_decides_cpu_fallback(string modelId, bool expectHardFailure)
    {
        JsonElement entry = LoadBundledManifestModel(modelId);

        OliveRecipeResolution resolution = _resolver.Resolve(
            modelId,
            entry.GetProperty("engine_family").GetString()!,
            ReadRecipeBindings(entry),
            OliveExecutionProvider.Cpu,
            "fp32",
            _recipesRoot,
            profileFallbackPolicy: ReadProfileFallbackPolicy(entry));

        Assert.False(resolution.UseRecipe);
        Assert.Equal(expectHardFailure, resolution.IsHardFailure);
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

    private static ModelOptimizationFallbackPolicy ReadProfileFallbackPolicy(JsonElement model) =>
        model.GetProperty("optimization").GetProperty("olive").TryGetProperty("fallback_policy", out JsonElement policy)
            ? policy.GetString() switch
            {
                "auto_opt_allowed" => ModelOptimizationFallbackPolicy.AutoOptAllowed,
                "none" => ModelOptimizationFallbackPolicy.None,
                string other => throw new InvalidOperationException($"Unexpected fallback_policy '{other}' in bundled manifest."),
                null => ModelOptimizationFallbackPolicy.None
            }
            : ModelOptimizationFallbackPolicy.None;

    private static IReadOnlyList<ModelOptimizationRecipeBinding> ReadRecipeBindings(JsonElement model)
    {
        var bindings = new List<ModelOptimizationRecipeBinding>();
        JsonElement recipeBindings = model;
        foreach (string name in new[] { "optimization", "olive", "recipe_bindings" })
        {
            if (!recipeBindings.TryGetProperty(name, out recipeBindings))
            {
                return bindings;
            }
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

    public void Dispose()
    {
        if (Directory.Exists(_recipesRoot))
        {
            Directory.Delete(_recipesRoot, recursive: true);
        }
    }
}
