using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Inference.Onnx.Translation;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class TranslationLengthBudgetTests
{
    [Fact]
    public void Budget_scales_with_the_segment_window_at_the_measured_spanish_rate()
    {
        Assert.Equal(113, TranslationLengthBudget.MaxCharacters(10d, "es"));
        Assert.Equal(1, TranslationLengthBudget.MaxCharacters(0.01d, "es"));
    }

    [Fact]
    public void Languages_without_a_measured_rate_get_no_budget()
    {
        Assert.Null(TranslationLengthBudget.MaxCharacters(10d, "zh"));
    }

    [Theory]
    [InlineData(0d)]
    [InlineData(-2d)]
    [InlineData(double.NaN)]
    public void Empty_or_invalid_windows_get_no_budget(double seconds)
    {
        Assert.Null(TranslationLengthBudget.MaxCharacters(seconds, "es"));
    }

    [Fact]
    public void End_of_sentence_boost_can_make_a_natural_stop_win_over_a_close_continuation()
    {
        // Token 0 is padding, token 1 is end-of-sentence (logit 4) and token 2 continues the sentence (logit 5).
        var logits = new DenseTensor<float>(new float[] { 9f, 4f, 5f }, [1, 1, 3]);

        int unboosted = Seq2SeqGreedyDecoder.ArgMaxAtPosition(logits, 0, padTokenId: 0);
        int boosted = Seq2SeqGreedyDecoder.ArgMaxAtPosition(
            logits, 0, padTokenId: 0, boostedToken: 1, boost: TranslationLengthBudget.EndOfSentenceBoost);

        Assert.Equal(2, unboosted);
        Assert.Equal(1, boosted);
    }

    [Fact]
    public void End_of_sentence_boost_does_not_override_a_clearly_better_continuation()
    {
        var logits = new DenseTensor<float>(new float[] { 9f, 1f, 9f }, [1, 1, 3]);

        int boosted = Seq2SeqGreedyDecoder.ArgMaxAtPosition(
            logits, 0, padTokenId: 0, boostedToken: 1, boost: TranslationLengthBudget.EndOfSentenceBoost);

        Assert.Equal(2, boosted);
    }
}
