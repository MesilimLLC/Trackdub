namespace Trackdub.Inference.Onnx;

/// <summary>
/// Thrown when a Core ML plan for the OPUS encoder/decoder pair did not place both graphs on Core ML.
/// The session factory does not pick a CPU route itself; the runtime planner replans an explicit CPU
/// plan after this failure.
/// </summary>
public sealed class OpusCoreMlPlacementException(string? message) : InvalidOperationException(message)
{
}
