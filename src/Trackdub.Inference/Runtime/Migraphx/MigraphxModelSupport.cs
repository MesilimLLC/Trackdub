using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Runtime.Migraphx;

/// <summary>
/// Windows ML MIGraphX EP does not support GenAI scenarios; keep ONNX Runtime models only.
/// </summary>
public static class MigraphxModelSupport
{
    private static readonly HashSet<string> UnsupportedEngineFamilies = new(StringComparer.OrdinalIgnoreCase)
    {
        "whisper-genai",
        "phi-genai",
        "qwen-genai",
        "gemma-genai",
        "qwen-instruct"
    };

    private static readonly string[] UnsupportedModelAliasFragments =
    [
        "genai",
        "ort-genai",
        "phi-",
        "whisper-tiny-genai"
    ];

    public static bool SupportsModel(string? modelAlias, string? engineFamily)
    {
        if (!string.IsNullOrWhiteSpace(engineFamily) &&
            UnsupportedEngineFamilies.Contains(engineFamily.Trim()))
        {
            return false;
        }

        if (ContainsUnsupportedFragment(modelAlias) || ContainsUnsupportedFragment(engineFamily))
        {
            return false;
        }

        return true;
    }

    public static bool SupportsEntry(BundledModelManifestEntry entry)
    {
        ArgumentNullException.ThrowIfNull(entry);
        if (!SupportsModel(entry.ModelId, entry.EngineFamily))
        {
            return false;
        }

        if (IsGenAiConfigPath(entry.DefaultBenchmarkEntryPath))
        {
            return false;
        }

        foreach (BundledModelManifestVariant variant in entry.Variants)
        {
            if (IsGenAiConfigPath(variant.EntryPath))
            {
                return false;
            }
        }

        foreach (string alias in entry.Aliases)
        {
            if (!SupportsModel(alias, entry.EngineFamily))
            {
                return false;
            }
        }

        return true;
    }

    private static bool ContainsUnsupportedFragment(string? value)
    {
        if (string.IsNullOrWhiteSpace(value))
        {
            return false;
        }

        string normalized = value.Trim();
        foreach (string fragment in UnsupportedModelAliasFragments)
        {
            if (normalized.Contains(fragment, StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }

        return false;
    }

    private static bool IsGenAiConfigPath(string? entryPath) =>
        !string.IsNullOrEmpty(entryPath) &&
        entryPath.EndsWith("genai_config.json", StringComparison.OrdinalIgnoreCase);
}
