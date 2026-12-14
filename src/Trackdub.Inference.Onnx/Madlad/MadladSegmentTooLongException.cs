namespace Trackdub.Inference.Onnx.Madlad;

/// <summary>
/// The segment needs more source or generated tokens than the TensorRT RTX optimization profiles cover,
/// so it cannot run on that provider but can still run on CPU.
/// </summary>
internal sealed class MadladSegmentTooLongException(int sourceLength, int generationLength, int maximum)
    : InvalidOperationException(
        $"MADLAD TensorRT RTX supports at most {maximum} source and generated tokens per segment "
        + $"(got {sourceLength} source, {generationLength} generation). "
        + "Split the segment or select a CPU-compatible MADLAD variant.")
{
    public int SourceLength { get; } = sourceLength;

    public int GenerationLength { get; } = generationLength;

    public int Maximum { get; } = maximum;
}
