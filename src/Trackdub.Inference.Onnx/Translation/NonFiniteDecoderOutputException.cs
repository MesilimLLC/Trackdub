namespace Trackdub.Inference.Onnx.Translation;

/// <summary>
/// No decoder logit was finite, so greedy decoding has no token to pick: the model overflowed on this
/// input (fp16 graphs can on GPU) rather than chose to stop.
/// </summary>
internal sealed class NonFiniteDecoderOutputException(int step)
    : InvalidOperationException($"Decoder logits at step {step} are not finite; the model overflowed on this input.")
{
    public int Step { get; } = step;
}
