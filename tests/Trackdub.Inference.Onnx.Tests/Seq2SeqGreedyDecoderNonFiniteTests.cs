using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Inference.Onnx.Translation;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class Seq2SeqGreedyDecoderNonFiniteTests
{
    [Fact]
    public void All_NaN_logits_throw_instead_of_ending_the_output()
    {
        // An fp16 overflow on GPU leaves every logit NaN; treating that as end-of-sentence used to
        // return an empty or silently truncated translation.
        var logits = new DenseTensor<float>(Enumerable.Repeat(float.NaN, 4).ToArray(), [1, 1, 4]);

        NonFiniteDecoderOutputException ex = Assert.Throws<NonFiniteDecoderOutputException>(
            () => Seq2SeqGreedyDecoder.SelectNextToken(logits, 0, padTokenId: 0, bannedTokens: null, step: 3));

        Assert.Equal(3, ex.Step);
    }

    [Fact]
    public void All_negative_infinity_logits_throw()
    {
        var logits = new DenseTensor<float>(Enumerable.Repeat(float.NegativeInfinity, 4).ToArray(), [1, 1, 4]);

        Assert.Throws<NonFiniteDecoderOutputException>(
            () => Seq2SeqGreedyDecoder.SelectNextToken(logits, 0, padTokenId: 0, bannedTokens: null, step: 0));
    }

    [Fact]
    public void A_single_finite_logit_is_still_selected()
    {
        var logits = new DenseTensor<float>(new[] { float.NaN, float.NaN, 2f, float.NaN }, [1, 1, 4]);

        Assert.Equal(2, Seq2SeqGreedyDecoder.SelectNextToken(logits, 0, padTokenId: 0, bannedTokens: null, step: 0));
    }

    [Fact]
    public void Positive_infinity_is_not_selected_over_a_finite_token()
    {
        var logits = new DenseTensor<float>(new[] { 9f, float.PositiveInfinity, 5f, 3f }, [1, 1, 4]);

        Assert.Equal(2, Seq2SeqGreedyDecoder.SelectNextToken(logits, 0, padTokenId: 0, bannedTokens: null, step: 0));
    }

    [Fact]
    public void A_row_without_any_finite_eligible_logit_throws()
    {
        var logits = new DenseTensor<float>(new[] { 9f, float.PositiveInfinity, float.NaN, float.NegativeInfinity }, [1, 1, 4]);

        Assert.Throws<NonFiniteDecoderOutputException>(
            () => Seq2SeqGreedyDecoder.SelectNextToken(logits, 0, padTokenId: 0, bannedTokens: null, step: 0));
    }

    [Fact]
    public void Highest_non_padding_logit_wins_even_when_padding_scores_higher()
    {
        var logits = new DenseTensor<float>(new[] { 9f, 1f, 5f, 3f }, [1, 1, 4]);

        Assert.Equal(2, Seq2SeqGreedyDecoder.SelectNextToken(logits, 0, padTokenId: 0, bannedTokens: null, step: 0));
    }
}
