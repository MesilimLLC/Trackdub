using System.Text.Json.Nodes;
using Trackdub.Infrastructure.ModelOptimization;

namespace Trackdub.Infrastructure.Tests;

public sealed class OliveRecipeNpuTests
{
    private const string NpuRecipe = """
        {
          "input_model": { "type": "OnnxModel", "model_path": "${MODEL_ROOT}/scrfd_500m.onnx" },
          "systems": { "local_system": { "type": "LocalSystem", "accelerators": [{ "device": "npu", "execution_providers": ["QNNExecutionProvider"] }] } },
          "target": "local_system"
        }
        """;

    [Fact]
    public void NpuRecipe_declares_only_model_root_placeholder()
    {
        IReadOnlySet<string> placeholders = OliveRecipePreparation.FindPlaceholders(NpuRecipe);

        Assert.Equal([OliveRecipePreparation.ModelRootPlaceholder], placeholders);
        Assert.DoesNotContain(OliveRecipePreparation.TrtRtxEpPathPlaceholder, placeholders);
    }

    [Fact]
    public void NpuRecipe_resolves_with_model_root_alone()
    {
        string modelRoot = Path.Join(Path.GetTempPath(), "scrfd");

        string resolved = OliveRecipePreparation.ResolvePlaceholders(
            NpuRecipe,
            new Dictionary<string, string> { [OliveRecipePreparation.ModelRootPlaceholder] = modelRoot });

        string modelPath = JsonNode.Parse(resolved)!["input_model"]!["model_path"]!.GetValue<string>();
        Assert.Equal($"{modelRoot.Replace('\\', '/')}/scrfd_500m.onnx", modelPath);
    }
}
