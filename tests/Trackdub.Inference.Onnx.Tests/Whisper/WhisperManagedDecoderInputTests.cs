using Trackdub.Domain;
using Trackdub.Inference.Onnx.Whisper;

namespace Trackdub.Inference.Onnx.Tests.Whisper;

public sealed class WhisperManagedDecoderInputTests
{
    private static readonly string[] NoPastDecoderInputs = ["input_ids", "encoder_hidden_states"];

    [Fact]
    public void TensorRtRtxNoPastExport_RequiresPaddedDecoderInput()
    {
        Assert.True(WhisperManagedDecoder.RequiresPaddedInput(
            ProviderNames.FormatProviderLabel(ExecutionProviderKind.TensorRTRtx),
            NoPastDecoderInputs));
    }

    [Theory]
    [InlineData(ExecutionProviderKind.Cpu)]
    [InlineData(ExecutionProviderKind.DirectMl)]
    [InlineData(ExecutionProviderKind.Cuda)]
    public void OtherProviders_DoNotPadDecoderInput(ExecutionProviderKind provider)
    {
        Assert.False(WhisperManagedDecoder.RequiresPaddedInput(
            ProviderNames.FormatProviderLabel(provider),
            NoPastDecoderInputs));
    }

    [Fact]
    public void TensorRtRtxExportWithAdditionalInput_DoesNotPadDecoderInput()
    {
        Assert.False(WhisperManagedDecoder.RequiresPaddedInput(
            ProviderNames.FormatProviderLabel(ExecutionProviderKind.TensorRTRtx),
            ["input_ids", "encoder_hidden_states", "attention_mask"]));
    }

    [Fact]
    public void PaddedDecoderTokens_KeepPrefixAndFillTheFullContext()
    {
        long[] tokens = WhisperManagedDecoder.BuildTokens([11, 22, 33], padToken: 99);

        Assert.Equal(448, tokens.Length);
        Assert.Equal([11L, 22L, 33L], tokens[..3]);
        Assert.All(tokens[3..], static token => Assert.Equal(99L, token));
    }

    [Fact]
    public void PaddedDecoderTokens_AcceptAPrefixTheSizeOfTheContext()
    {
        long[] prefix = Enumerable.Range(0, 448).Select(static index => (long)index).ToArray();

        long[] tokens = WhisperManagedDecoder.BuildTokens(prefix, padToken: 99);

        Assert.Equal(prefix, tokens);
    }

    [Fact]
    public void PaddedDecoderTokens_RejectAPrefixLongerThanTheContext()
    {
        Assert.Throws<ArgumentException>(
            () => WhisperManagedDecoder.BuildTokens(new long[449], padToken: 99));
    }

    [Fact]
    public void UnpaddedDecoderTokens_AreTheGeneratedPrefix()
    {
        long[] tokens = WhisperManagedDecoder.BuildTokens([11, 22, 33], padToken: null);

        Assert.Equal([11L, 22L, 33L], tokens);
    }
}
