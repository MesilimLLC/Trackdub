using Trackdub.Inference.Pipelines.TextRefinement;

namespace Trackdub.Inference.Onnx.QwenTextRefinement;

public sealed class OnnxTextRefinementPolicyContributor : ITextRefinementPolicyContributor
{
    public string BackendId => "onnx";

    public int Priority => 100;

    public string? DefaultEngineFamily => QwenTextRefinementEngine.EngineFamilyName;

    public IReadOnlyList<string> PrefixMatchFamilies { get; } = ["gemini"];
}
