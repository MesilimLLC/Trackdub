using Microsoft.ML.OnnxRuntime;
using Trackdub.Domain;

namespace Trackdub.Inference.Onnx.Whisper;

/// <summary>
/// The Whisper decoder session as driven through managed (unbound) Run, with the pad token its
/// input_ids need, if any. Also owns the right-padded layout the fixed-address bound path shares.
/// </summary>
internal sealed record WhisperManagedDecoder(InferenceSession Session, long? PadToken)
{
    internal static WhisperManagedDecoder Create(
        OnnxExecutionSessionFactory.WhisperSessionLease lease,
        WhisperTokenizerDecoder tokenizer) =>
        new(
            lease.DecoderSession,
            RequiresPaddedInput(lease.SelectedProvider, lease.DecoderSession.InputMetadata.Keys)
                ? tokenizer.EndOfTranscriptToken
                : null);

    /// <summary>
    /// True when a managed run must feed the full context width. TensorRT RTX returned wrong
    /// logits for the unpadded variable-length no-past decoder (seen at 16 tokens on TensorRT RTX
    /// 1.7.1); fed the padded width, it picks the token CPU also picks there.
    /// </summary>
    internal static bool RequiresPaddedInput(
        string selectedProvider,
        IEnumerable<string> decoderInputNames) =>
        string.Equals(
            selectedProvider,
            ProviderNames.FormatProviderLabel(ExecutionProviderKind.TensorRTRtx),
            StringComparison.Ordinal)
        && WhisperOnnxAudioTranscriptionEngine.HasFixedAddressDecoderInputs(decoderInputNames);

    /// <summary>
    /// The decoder input_ids for one managed run: the generated prefix, right-padded to the full
    /// context when <paramref name="padToken"/> is given. Logits are read at prefix length - 1.
    /// </summary>
    internal static long[] BuildTokens(IReadOnlyList<long> generatedTokens, long? padToken)
    {
        if (padToken is not { } pad)
        {
            return generatedTokens.ToArray();
        }

        long[] padded = new long[WhisperOnnxAudioTranscriptionEngine.MaxDecoderContextTokens];
        WritePaddedTokens(generatedTokens, pad, padded);
        return padded;
    }

    /// <summary>Writes the prefix left-aligned and fills the rest of the destination.</summary>
    internal static void WritePaddedTokens(
        IReadOnlyList<long> tokens,
        long padToken,
        Span<long> destination)
    {
        if (tokens.Count > destination.Length)
        {
            throw new ArgumentException(
                $"Token count {tokens.Count} exceeds destination length {destination.Length}.",
                nameof(tokens));
        }

        for (int index = 0; index < tokens.Count; index++)
        {
            destination[index] = tokens[index];
        }

        destination[tokens.Count..].Fill(padToken);
    }
}
