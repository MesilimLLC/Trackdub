using Trackdub.Domain;

namespace Trackdub.Application.ModelOptimization;

public sealed class OliveRecipeResolver
{
    public OliveRecipeResolution Resolve(
        string modelId,
        string engineFamily,
        IReadOnlyList<ModelOptimizationRecipeBinding> recipeBindings,
        OliveExecutionProvider executionProvider,
        string precision,
        string? recipesRoot,
        string? explicitRecipeConfigPath = null,
        ModelOptimizationFallbackPolicy profileFallbackPolicy = ModelOptimizationFallbackPolicy.None,
        string? component = null)
    {
        if (!string.IsNullOrWhiteSpace(explicitRecipeConfigPath))
        {
            string overridePath = Path.GetFullPath(explicitRecipeConfigPath);
            if (!File.Exists(overridePath))
            {
                return OliveRecipeResolution.Fail($"Olive recipe override not found: '{overridePath}'.");
            }

            return OliveRecipeResolution.Recipe(overridePath, source: "modellab-override");
        }

        if (string.IsNullOrWhiteSpace(recipesRoot) || !Directory.Exists(recipesRoot))
        {
            return OliveRecipeResolution.AutoOpt("olive-recipes root is not configured.");
        }

        if (recipeBindings.Count == 0)
        {
            // No declared bindings is not an implicit AutoOpt grant: a profile whose
            // fallback policy is None must fail closed here, exactly as a matched-but-
            // missing recipe does below. Only an explicit AutoOptAllowed profile (or a
            // caller that never declared a policy for a binding-less model) falls back.
            return FallbackOrFail(
                profileFallbackPolicy,
                $"No manifest recipe bindings declared for engine family '{engineFamily}'.");
        }

        string? providerKey = MapProviderKey(executionProvider);
        string normalizedPrecision = NormalizePrecision(precision);

        ModelOptimizationRecipeBinding? binding = recipeBindings
            .Where(candidate => candidate.Provider is null ||
                                candidate.Provider.Equals(providerKey, StringComparison.OrdinalIgnoreCase))
            .Where(candidate => candidate.Precision is null ||
                                candidate.Precision.Equals(normalizedPrecision, StringComparison.OrdinalIgnoreCase))
            // A binding with a Component only matches a caller that asked for that same
            // component; a binding with no Component matches any caller. Without this, a
            // model with multiple components (e.g. Nemotron's encoder + decoder_joint) would
            // have every component's binding tie on provider+precision and silently collide
            // under FirstOrDefault.
            .Where(candidate => candidate.Component is null ||
                                (component is not null && candidate.Component.Equals(component, StringComparison.OrdinalIgnoreCase)))
            .OrderByDescending(candidate => candidate.Provider is not null)
            .ThenByDescending(candidate => candidate.Precision is not null)
            .ThenByDescending(candidate => candidate.Component is not null)
            .FirstOrDefault();

        ModelOptimizationFallbackPolicy effectivePolicy = binding?.FallbackPolicy ?? profileFallbackPolicy;

        if (binding is null || string.IsNullOrWhiteSpace(binding.ConfigRelativePath))
        {
            // Partial bindings (e.g. sortformer declares cpu/dml/cuda/tensorrt support but
            // binds only trt-rtx/fp16) must not hard-fail every non-matching provider the
            // moment the family allowlist is gone: before this change those providers took
            // the outside-pilot AutoOpt path. A binding-miss therefore falls back to AutoOpt
            // (see OliveRecipeResolutionBindingMissPolicy); a matched-but-missing recipe
            // below still fails closed under None.
            return FallbackOrFail(
                OliveRecipeResolutionBindingMissPolicy(),
                "No manifest recipe binding matched provider and precision.");
        }

        string relativeConfigPath = binding.ConfigRelativePath
            .Replace('\\', Path.DirectorySeparatorChar)
            .Replace('/', Path.DirectorySeparatorChar);
        if (Path.IsPathRooted(relativeConfigPath))
        {
            return FallbackOrFail(effectivePolicy, $"Recipe binding config path is rooted ('{relativeConfigPath}'); expected a relative path.");
        }

        string configPath = Path.GetFullPath(Path.Join(recipesRoot, relativeConfigPath));
        if (!IsStrictSubpathOrEqual(configPath, Path.GetFullPath(recipesRoot)))
        {
            return FallbackOrFail(effectivePolicy, $"Recipe config path escapes recipes root: '{relativeConfigPath}'.");
        }
        if (!File.Exists(configPath))
        {
            return FallbackOrFail(effectivePolicy, $"Recipe config missing at '{configPath}'.");
        }

        return OliveRecipeResolution.Recipe(configPath, source: "manifest-binding", selectedBinding: binding);
    }

    // A binding-miss means "no recipe covers this provider/precision", not "this model
    // must never auto-optimize": preserve the pre-allowlist AutoOpt behavior for uncovered
    // providers. Matched-but-missing/escaping recipes keep their declared policy above
    // and still fail closed under None.
    private static ModelOptimizationFallbackPolicy OliveRecipeResolutionBindingMissPolicy() =>
        ModelOptimizationFallbackPolicy.AutoOptAllowed;

    private static OliveRecipeResolution FallbackOrFail(ModelOptimizationFallbackPolicy policy, string reason) =>
        policy switch
        {
            ModelOptimizationFallbackPolicy.AutoOptAllowed => OliveRecipeResolution.AutoOpt(reason, source: policy.ToString()),
            _ => OliveRecipeResolution.Fail(reason)
        };

    public static string MapProviderKey(OliveExecutionProvider provider) =>
        provider switch
        {
            OliveExecutionProvider.Dml => "dml",
            OliveExecutionProvider.Cuda => "cuda",
            OliveExecutionProvider.TensorRt => "tensorrt",
            OliveExecutionProvider.TensorRtRtx => "trt-rtx",
            OliveExecutionProvider.Migraphx => "migraphx",
            OliveExecutionProvider.Rocm => "rocm",
            OliveExecutionProvider.VitisAi => "vitisai",
            OliveExecutionProvider.Qnn => "qnn",
            OliveExecutionProvider.OpenVino => "openvino",
            _ => "cpu"
        };

    public static string NormalizePrecision(string precision) =>
        string.IsNullOrWhiteSpace(precision)
            ? "fp32"
            : precision.Trim().ToLowerInvariant();

    public static string ToRecipeFolderId(string modelId) =>
        modelId.Replace("/", "-", StringComparison.Ordinal);

    private static bool IsStrictSubpathOrEqual(string path, string ancestor)
    {
        string ancestorFull = Path.GetFullPath(ancestor);
        string pathFull = Path.GetFullPath(path);
        string prefix = AppendDirectorySeparator(ancestorFull);
        return pathFull.Equals(Path.TrimEndingDirectorySeparator(ancestorFull), StringComparison.OrdinalIgnoreCase)
            || pathFull.StartsWith(prefix, StringComparison.OrdinalIgnoreCase);
    }

    private static string AppendDirectorySeparator(string path)
    {
        string full = Path.GetFullPath(path);
        char sep = Path.DirectorySeparatorChar;
        return full.EndsWith(sep) ? full : full + sep;
    }
}

public sealed record OliveRecipeResolution(
    bool UseRecipe,
    string? RecipeConfigPath,
    string? Source,
    string? FallbackReason,
    ModelOptimizationRecipeBinding? SelectedBinding = null,
    bool IsHardFailure = false)
{
    public static OliveRecipeResolution Recipe(
        string configPath,
        string source,
        ModelOptimizationRecipeBinding? selectedBinding = null) =>
        new(true, configPath, source, null, selectedBinding);

    public static OliveRecipeResolution AutoOpt(string? reason = null, string? source = null) =>
        new(false, null, source, reason);

    public static OliveRecipeResolution Fail(string reason) =>
        new(false, null, null, reason, IsHardFailure: true);
}
