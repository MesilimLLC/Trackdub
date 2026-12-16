using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Onnx.QwenTextRefinement;

namespace Trackdub.Inference.Tests;

public sealed class QwenRefinementOutputGuardTests
{
    [Theory]
    [InlineData("hello world", "Hello world.")]
    [InlineData("hi", "Hi.")]
    [InlineData("i", "I.")]
    [InlineData("hello world. this is a test", "Hello world. This is a test.")]
    [InlineData("directora del programa.", "Directora del programa.")]
    [InlineData("Directora del programa.", "directora del programa.")]
    [InlineData("él vino con María", "Él vino con María.")]
    [InlineData("i met john at 5", "I met John at 5.")]
    public void Evaluate_accepts_capitalization_without_treating_it_as_a_name_change(string original, string polished)
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.Evaluate(original, polished);

        Assert.True(result.Accepted);
        Assert.Equal(polished, result.DisplayedText);
    }

    [Theory]
    [InlineData("I met John at the office yesterday.", "I met James at the office yesterday.")]
    [InlineData("I met María at the office yesterday.", "I met Marta at the office yesterday.")]
    [InlineData("I met John at the office yesterday.", "I met John John at the office yesterday.")]
    [InlineData("John met Mary at the office yesterday.", "Mary met John at the office yesterday.")]
    public void Evaluate_rejects_changed_or_duplicated_names(string original, string polished)
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.Evaluate(original, polished);

        Assert.False(result.Accepted);
        Assert.Equal(original, result.DisplayedText);
        Assert.Contains(TextRefinementCorrectionCodes.NameNumberGuardTriggered, result.AppliedCorrections);
    }

    [Fact]
    public void Evaluate_rejects_substantial_short_segment_rewrites()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.Evaluate("go now", "be sad");

        Assert.False(result.Accepted);
        Assert.Equal("go now", result.DisplayedText);
        Assert.Contains(TextRefinementCorrectionCodes.LengthGuardTriggered, result.AppliedCorrections);
    }

    [Fact]
    public void Evaluate_accepts_clean_polish_that_differs_from_input()
    {
        const string original =
            "The quick brown fox jumps over the lazy dog in the meadow today.";
        const string polished =
            "The quick brown fox jumps over the lazy dog in the meadow today!";

        QwenRefinementGuardResult result = QwenRefinementOutputGuard.Evaluate(original, polished);

        Assert.True(result.Accepted);
        Assert.Equal(TextRefinementGuardStatus.Accepted, result.GuardStatus);
        Assert.Equal(polished, result.DisplayedText);
        Assert.Contains(TextRefinementCorrectionCodes.ModelPolishApplied, result.AppliedCorrections);
    }

    [Fact]
    public void Evaluate_falls_back_when_output_matches_input()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.Evaluate(
            "Hello world.",
            "Hello world.");

        Assert.False(result.Accepted);
        Assert.Equal(TextRefinementGuardStatus.Unchanged, result.GuardStatus);
        Assert.Equal("Hello world.", result.DisplayedText);
        Assert.Contains(TextRefinementCorrectionCodes.FallbackUnchanged, result.AppliedCorrections);
    }

    [Fact]
    public void Evaluate_rejects_explanation_output()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.Evaluate(
            "hello world",
            "Here is the polished text: Hello world.");

        Assert.False(result.Accepted);
        Assert.Equal(TextRefinementGuardStatus.Rejected, result.GuardStatus);
        Assert.Equal("hello world", result.DisplayedText);
        Assert.Contains(TextRefinementCorrectionCodes.FallbackUnchanged, result.AppliedCorrections);
        Assert.Contains(TextRefinementCorrectionCodes.ExplanationOutputRejected, result.AppliedCorrections);
    }

    [Fact]
    public void Evaluate_rejects_speaker_label_formatting()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.Evaluate(
            "hello world",
            "Speaker 1: Hello world.");

        Assert.False(result.Accepted);
        Assert.Contains(TextRefinementCorrectionCodes.FormatGuardTriggered, result.AppliedCorrections);
    }

    [Fact]
    public void Evaluate_rejects_numeric_token_changes()
    {
        const string original =
            "Order item 42 was delivered on Tuesday morning to the office downtown.";
        const string polished =
            "Order item 43 was delivered on Tuesday morning to the office downtown.";

        QwenRefinementGuardResult result = QwenRefinementOutputGuard.Evaluate(original, polished);

        Assert.False(result.Accepted);
        Assert.Contains(TextRefinementCorrectionCodes.FallbackUnchanged, result.AppliedCorrections);
        Assert.Contains(TextRefinementCorrectionCodes.NameNumberGuardTriggered, result.AppliedCorrections);
    }
    [Fact]
    public void Evaluate_throws_for_null_inputs()
    {
        Assert.Throws<ArgumentNullException>(() => QwenRefinementOutputGuard.Evaluate(null!, "polished"));
        Assert.Throws<ArgumentNullException>(() => QwenRefinementOutputGuard.Evaluate("original", null!));
    }

    [Fact]
    public void Evaluate_falls_back_when_output_is_empty()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.Evaluate("Hello world.", "   ");

        Assert.False(result.Accepted);
        Assert.Equal(TextRefinementGuardStatus.Rejected, result.GuardStatus);
        Assert.Equal("Hello world.", result.DisplayedText);
        Assert.Contains(TextRefinementCorrectionCodes.ExplanationOutputRejected, result.AppliedCorrections);
    }

    [Fact]
    public void Evaluate_accepts_dropping_a_sentence_initial_article()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.Evaluate(
            "The total cost is high.", "Total cost is high.");

        Assert.True(result.Accepted);
        Assert.Equal("Total cost is high.", result.DisplayedText);
    }

    [Fact]
    public void EvaluateForCondensation_accepts_a_valid_shortening()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(
            "The total cost is high.", "Total cost is high.");

        Assert.True(result.Accepted);
        Assert.Equal("Total cost is high.", result.DisplayedText);
    }

    [Fact]
    public void EvaluateForCondensation_tolerates_synonym_substitution()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(
            "The quick brown fox jumps over the lazy dog",
            "Quick brown fox leaps over lazy dog");

        Assert.True(result.Accepted);
    }

    [Fact]
    public void EvaluateForCondensation_rejects_output_in_another_language()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(
            "hola Maria como estas hoy", "hello Maria");

        Assert.False(result.Accepted);
        Assert.Equal("hola Maria como estas hoy", result.DisplayedText);
        Assert.Contains(TextRefinementCorrectionCodes.LexicalDriftGuardTriggered, result.AppliedCorrections);
    }

    [Fact]
    public void EvaluateForCondensation_rejects_a_script_switch()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(
            "the meeting is at noon tomorrow", "明日の正午に会議があります");

        Assert.False(result.Accepted);
        Assert.Equal("the meeting is at noon tomorrow", result.DisplayedText);
        Assert.Contains(TextRefinementCorrectionCodes.LexicalDriftGuardTriggered, result.AppliedCorrections);
    }

    [Fact]
    public void EvaluateForCondensation_rejects_dropped_names()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(
            "Maria bought three apples at the market", "bought apples at the market");

        Assert.False(result.Accepted);
        Assert.Contains(TextRefinementCorrectionCodes.NameNumberGuardTriggered, result.AppliedCorrections);
    }

    [Fact]
    public void EvaluateForCondensation_treats_accented_stopwords_as_stopwords()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(
            "además, también dijo que sí", "dijo que sí");

        Assert.True(result.Accepted);
    }

    [Fact]
    public void EvaluateForCondensation_rejects_cognate_heavy_language_switch()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(
            "el presidente visita el hospital central", "the president visits the central hospital");

        Assert.False(result.Accepted);
        Assert.Equal("el presidente visita el hospital central", result.DisplayedText);
        Assert.Contains(TextRefinementCorrectionCodes.LexicalDriftGuardTriggered, result.AppliedCorrections);
    }

    [Fact]
    public void EvaluateForCondensation_rejects_losing_the_only_script()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(
            "会议在中午举行", "noon");

        Assert.False(result.Accepted);
        Assert.Equal("会议在中午举行", result.DisplayedText);
        Assert.Contains(TextRefinementCorrectionCodes.LexicalDriftGuardTriggered, result.AppliedCorrections);
    }

    [Fact]
    public void EvaluateForCondensation_rejects_short_draft_with_zero_overlap()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation("big dog", "cat");

        Assert.False(result.Accepted);
        Assert.Contains(TextRefinementCorrectionCodes.LexicalDriftGuardTriggered, result.AppliedCorrections);
    }

    [Fact]
    public void EvaluateForCondensation_rejects_a_negation_flip_on_a_short_draft()
    {
        // "no"/"yes" are both stopwords, so content overlap sees only the shared name;
        // the polarity flip must be caught explicitly.
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation("no Maria", "yes Maria");

        Assert.False(result.Accepted);
        Assert.Contains(TextRefinementCorrectionCodes.LexicalDriftGuardTriggered, result.AppliedCorrections);
    }

    [Fact]
    public void EvaluateForCondensation_accepts_cjk_rewording_with_shared_characters()
    {
        // Unspaced CJK tokenizes as one run; per-character overlap still finds the
        // shared characters instead of comparing a single all-or-nothing token.
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(
            "会议在中午举行", "中午开会", "zh");

        Assert.True(result.Accepted);
        Assert.Equal("中午开会", result.DisplayedText);
    }

    [Fact]
    public void EvaluateForCondensation_scopes_stopwords_to_the_target_language()
    {
        // "car" is a French function word (because) but English content; unioning the
        // profiles would strip it and reject a valid condensation.
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(
            "the car is in the shop", "the car is in the store", "en");

        Assert.True(result.Accepted);
        Assert.Equal("the car is in the store", result.DisplayedText);
    }

    [Fact]
    public void EvaluateForCondensation_protects_names_from_other_language_stopwords()
    {
        // "Les" is a French function word but a plausible name in English text; the
        // unioned stopword set would strip it and let its deletion pass.
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(
            "Les arrived early today", "arrived early today", "en");

        Assert.False(result.Accepted);
        Assert.Contains(TextRefinementCorrectionCodes.NameNumberGuardTriggered, result.AppliedCorrections);
    }

    [Fact]
    public void EvaluateForCondensation_keeps_a_short_draft_anchor_word()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation("big dog", "dog");

        Assert.True(result.Accepted);
    }

    [Fact]
    public void EvaluateForTranslationRepair_accepts_a_source_backed_correction()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForTranslationRepair("no", "sí");

        Assert.True(result.Accepted);
        Assert.Equal("sí", result.DisplayedText);
    }

    [Fact]
    public void EvaluateForTranslationRepair_rejects_output_outside_the_target_language()
    {
        // The draft is Spanish but the target is Spanish: an English rewrite is drift.
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForTranslationRepair(
            "el costo total es alto", "the total cost is high", "es");

        Assert.False(result.Accepted);
        Assert.Equal("el costo total es alto", result.DisplayedText);
        Assert.Contains(TextRefinementCorrectionCodes.LexicalDriftGuardTriggered, result.AppliedCorrections);
    }

    [Fact]
    public void EvaluateForTranslationRepair_accepts_a_repair_into_the_target_language()
    {
        // A Spanish draft repaired into English is correct when the target is English:
        // the draft may itself be in the wrong language, so draft-vs-output comparison
        // must not veto it.
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForTranslationRepair(
            "el costo total es alto", "the total cost is high", "en");

        Assert.True(result.Accepted);
        Assert.Equal("the total cost is high", result.DisplayedText);
    }

    [Fact]
    public void EvaluateForTranslationRepair_rejects_output_missing_the_target_script()
    {
        // zh target requires CJK output; a Latin-script repair abstains on function words
        // but fails the script check.
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForTranslationRepair(
            "the meeting is at noon", "the meeting is at noon", "zh");

        Assert.False(result.Accepted);
        Assert.Contains(TextRefinementCorrectionCodes.LexicalDriftGuardTriggered, result.AppliedCorrections);
    }

    [Fact]
    public void EvaluateForTranslationRepair_accepts_output_in_the_target_script()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForTranslationRepair(
            "the meeting is at noon", "会议在中午举行", "zh");

        Assert.True(result.Accepted);
        Assert.Equal("会议在中午举行", result.DisplayedText);
    }

    [Fact]
    public void EvaluateForTranslationRepair_without_a_target_abstains_from_language_checks()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForTranslationRepair(
            "el costo total es alto", "the total cost is high");

        Assert.True(result.Accepted);
        Assert.Equal("the total cost is high", result.DisplayedText);
    }

    [Fact]
    public void EvaluateForTranslationRepair_still_rejects_format_violations()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForTranslationRepair("no", "Speaker 1: sí");

        Assert.False(result.Accepted);
        Assert.Contains(TextRefinementCorrectionCodes.FormatGuardTriggered, result.AppliedCorrections);
    }
}
