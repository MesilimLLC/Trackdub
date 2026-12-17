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
    public void EvaluateForCondensation_accepts_a_japanese_shortening_that_drops_kana()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(
            "会議は明日の正午", "会議、明日正午", "ja");

        Assert.True(result.Accepted);
    }

    [Fact]
    public void EvaluateForCondensation_rejects_a_japanese_to_latin_switch()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(
            "会議は明日の正午", "meeting tomorrow noon", "ja");

        Assert.False(result.Accepted);
    }

    [Fact]
    public void EvaluateForCondensation_rejects_a_negation_dropped_from_a_retained_clause()
    {
        // The first clause keeps its content but loses its negator; the second clause's
        // negation must not be read as covering it.
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(
            "do not open the door, do not close the window", "open the door, do not close the window", "en");

        Assert.False(result.Accepted);
    }

    [Fact]
    public void EvaluateForCondensation_keeps_coordinated_actions_under_the_negator()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(
            "do not open the door or touch the window", "touch the window", "en");

        Assert.False(result.Accepted);
    }

    [Fact]
    public void EvaluateForCondensation_does_not_extend_a_negation_into_an_independent_clause()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(
            "I do not smoke and I run.", "I run.", "en");

        Assert.True(result.Accepted);
    }

    [Fact]
    public void EvaluateForCondensation_keeps_a_name_that_is_also_an_ordinary_word()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(
            "Mark arrived early. I mark calendars.", "I mark calendars.", "en");

        Assert.False(result.Accepted);
        Assert.Contains(TextRefinementCorrectionCodes.NameNumberGuardTriggered, result.AppliedCorrections);
    }

    [Theory]
    [InlineData("Do not smoke, drink water daily.", "Do not drink water.")]
    [InlineData("Do not open the door, close the door, open the window.", "Open the door.")]
    [InlineData("Do not open the main door. The main door is open.", "Open the main door.")]
    public void EvaluateForCondensation_rejects_a_candidate_that_reintroduces_a_negated_action(string draft, string output)
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(draft, output, "en");

        Assert.False(result.Accepted);
    }

    [Theory]
    [InlineData("Do not open the door. The door is open.", "Do not open the door.")]
    [InlineData("Do not open the main door. The main door, however, is open.", "The main door is open.")]
    [InlineData("Do not open the door. The door is open.", "The door is open.")]
    public void EvaluateForCondensation_accepts_keeping_one_clause_of_a_negated_and_affirmative_pair(string draft, string output)
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(draft, output, "en");

        Assert.True(result.Accepted);
    }

    [Fact]
    public void EvaluateForCondensation_accepts_dropping_a_negated_clause()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(
            "Do not smoke, drink water daily.", "Drink water daily.", "en");

        Assert.True(result.Accepted);
    }

    [Fact]
    public void EvaluateForTranslationRepair_rejects_a_word_replaced_by_a_supplementary_plane_letter()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForTranslationRepair(
            "good day", "𠀀", "en", "Good day.", "en");

        Assert.False(result.Accepted);
    }

    [Fact]
    public void EvaluateForCondensation_accepts_a_restated_name_when_its_verb_is_dropped()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(
            "Mark arrived early. I mark calendars.", "Mark arrived early.", "en");

        Assert.True(result.Accepted);
    }

    [Theory]
    [InlineData("I do not smoke or you run.", "You run.", "en")]
    [InlineData("No fumo y yo corro.", "yo corro.", "es")]
    [InlineData("No fumo o tú corres.", "tú corres.", "es")]
    [InlineData("Je ne fume pas et tu cours.", "tu cours.", "fr")]
    [InlineData("Je ne fume pas ou tu cours.", "tu cours.", "fr")]
    [InlineData("Ich rauche nicht und wir laufen.", "wir laufen.", "de")]
    [InlineData("Ich rauche nicht oder wir laufen.", "wir laufen.", "de")]
    public void EvaluateForCondensation_splits_a_coordinator_before_a_subject_in_each_language(
        string draft, string output, string language)
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(draft, output, language);

        Assert.True(result.Accepted);
    }

    [Fact]
    public void EvaluateForCondensation_rejects_a_chinese_rewrite_of_a_japanese_draft()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(
            "会議は明日の正午", "会议明天中午开", "ja");

        Assert.False(result.Accepted);
    }

    [Fact]
    public void EvaluateForCondensation_accepts_a_sentence_initial_word_that_restates_the_draft()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(
            "Do not open the main door, open the side door.", "Open the side door.", "en");

        Assert.True(result.Accepted);
    }

    [Fact]
    public void EvaluateForTranslationRepair_protects_a_name_using_the_source_language()
    {
        // "Les" is an English capitalized word here, so dropping it is name drift.
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForTranslationRepair(
            "Les llegó temprano hoy", "llegó temprano hoy", "es", "Les arrived early today", "en");

        Assert.False(result.Accepted);
    }

    [Fact]
    public void EvaluateForTranslationRepair_accepts_a_number_only_correction()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForTranslationRepair(
            "42", "42.", "en", "42");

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

    [Fact]
    public void EvaluateForTranslationRepair_does_not_read_draft_function_words_as_names()
    {
        // The repair draft may be in any language; its capitalized function words ("El")
        // must not be protected as names merely because they are not English stopwords.
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForTranslationRepair(
            "El costo total es alto", "the total cost is high", "en");

        Assert.True(result.Accepted);
        Assert.Equal("the total cost is high", result.DisplayedText);
    }

    [Fact]
    public void EvaluateForCondensation_protects_names_when_the_target_language_is_unmapped()
    {
        // "it" maps to no function-word profile; the union fallback would read "Les" as the
        // French article and let its deletion pass. Unmapped targets keep capitalized
        // tokens name-protected unless they are closed in every profiled language.
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(
            "Les è arrivato oggi", "è arrivato oggi", "it");

        Assert.False(result.Accepted);
        Assert.Contains(TextRefinementCorrectionCodes.NameNumberGuardTriggered, result.AppliedCorrections);
    }

    [Fact]
    public void EvaluateForTranslationRepair_accepts_french_output_with_ambiguous_auxiliaries()
    {
        // "as" exists in English and French and "tu" in Spanish and French, so neither
        // can vote; the output abstains instead of being misread as English.
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForTranslationRepair(
            "Vous avez faim", "Tu as faim", "fr");

        Assert.True(result.Accepted);
        Assert.Equal("Tu as faim", result.DisplayedText);
    }

    [Fact]
    public void EvaluateForTranslationRepair_rejects_mixed_script_output_for_a_cjk_target()
    {
        // こんにちは is kana and 世界 is CJK; zh accepts CJK but not kana, so the mixed
        // mask fails the subset check rather than passing on the CJK bit alone.
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForTranslationRepair(
            "the meeting is at noon", "こんにちは世界", "zh");

        Assert.False(result.Accepted);
        Assert.Contains(TextRefinementCorrectionCodes.LexicalDriftGuardTriggered, result.AppliedCorrections);
    }

    [Fact]
    public void EvaluateForTranslationRepair_honors_a_latin_script_subtag()
    {
        // "sr-Latn" requires Latin output even though bare "sr" defaults to Cyrillic.
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForTranslationRepair(
            "dobar dan", "Dobar dan.", "sr-Latn");

        Assert.True(result.Accepted);
        Assert.Equal("Dobar dan.", result.DisplayedText);
    }

    [Fact]
    public void EvaluateForCondensation_rejects_a_negation_flip_with_a_curly_apostrophe()
    {
        // WordTokenRegex accepts the typographic apostrophe; the negation lookup must fold
        // it to the straight form stored in NegationWords or "don't" reads as no negation.
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation(
            "I don’t agree with the plan", "I agree with the plan", "en");

        Assert.False(result.Accepted);
        Assert.Contains(TextRefinementCorrectionCodes.LexicalDriftGuardTriggered, result.AppliedCorrections);
    }

    [Fact]
    public void EvaluateForCondensation_rejects_a_polarity_reversal_when_every_word_is_a_stopword()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForCondensation("No, no.", "Yes.", "en");

        Assert.False(result.Accepted);
        Assert.Contains(TextRefinementCorrectionCodes.LexicalDriftGuardTriggered, result.AppliedCorrections);
    }

    [Fact]
    public void EvaluateForTranslationRepair_rejects_non_latin_output_for_a_latin_script_target()
    {
        // Greek is not a tracked script, so only the Latin letter check catches this.
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForTranslationRepair(
            "dobar dan", "καλημέρα", "sr-Latn");

        Assert.False(result.Accepted);
    }

    [Fact]
    public void EvaluateForTranslationRepair_rejects_mixed_script_output_for_a_latin_target()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForTranslationRepair(
            "the meeting", "the καλημέρα", "en");

        Assert.False(result.Accepted);
    }

    [Fact]
    public void EvaluateForTranslationRepair_accepts_cyrillic_output_for_a_private_use_latin_subtag()
    {
        // "x-latn" is private-use data, not a script subtag: bare "sr" (Cyrillic) applies.
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.EvaluateForTranslationRepair(
            "добар дан", "добар дан.", "sr-x-latn");

        Assert.True(result.Accepted);
    }

    [Theory]
    [InlineData("The total cost is high.", "Total cost is high.", "en")]
    [InlineData("además, también dijo que sí", "dijo que sí", "es")]
    [InlineData("会议在中午举行", "中午开会", "zh")]
    [InlineData("The meeting is not in the hall, it is in the office.", "The meeting is in the office.", "en")]
    [InlineData("Sin incluir el vehículo, el precio es alto.", "El precio es alto.", "es")]
    [InlineData("Do not open the main door, close the side door.", "Close the side door.", "en")]
    [InlineData("Do not open the main door but close the side door.", "Close the side door.", "en")]
    [InlineData("Ich gehe heute nicht, ich gehe nach Hause.", "Ich gehe nach Hause.", "de")]
    [InlineData("Ich gehe heute nicht, ich bleibe zu Hause.", "Ich bleibe zu Hause.", "de")]
    public void EvaluateForCondensation_accepts_valid_shortenings(string draft, string output, string target)
    {
        Assert.True(QwenRefinementOutputGuard.EvaluateForCondensation(draft, output, target).Accepted);
    }

    [Theory]
    [InlineData("会议在中午举行", "noon", "en")]
    [InlineData("el presidente visita el hospital central", "the president visits the central hospital", "es")]
    [InlineData("Les è arrivato oggi", "è arrivato oggi", "it")]
    [InlineData("do not open the main door", "open the door", "en")]
    [InlineData("Do not open the main door.", "Open the door.", "en")]
    [InlineData("no es el tren de las seis", "es el tren de las seis", "es")]
    [InlineData("il ne vient pas demain", "il vient demain", "fr")]
    [InlineData("Do not under any circumstances open the door.", "Open the door.", "en")]
    [InlineData("no car", "car", "en")]
    [InlineData("I do not smoke or drink.", "Drink.", "en")]
    [InlineData("Do not open the main door, do not open the side door.", "open the door", "en")]
    [InlineData("il ne vient pas demain", "il vient demain", "en")]
    public void EvaluateForCondensation_rejects_drift_and_polarity_flips(string draft, string output, string target)
    {
        Assert.False(QwenRefinementOutputGuard.EvaluateForCondensation(draft, output, target).Accepted);
    }

    [Fact]
    public void EvaluateForTranslationRepair_accepts_correction_into_target_language()
    {
        Assert.True(QwenRefinementOutputGuard.EvaluateForTranslationRepair(
            "el costo total es alto", "the total cost is high", "en").Accepted);
    }

    [Fact]
    public void EvaluateForTranslationRepair_accepts_capitalized_spanish_draft()
    {
        Assert.True(QwenRefinementOutputGuard.EvaluateForTranslationRepair(
            "El costo total es alto", "the total cost is high", "en").Accepted);
    }

    [Fact]
    public void EvaluateForTranslationRepair_accepts_a_source_backed_number_correction()
    {
        Assert.True(QwenRefinementOutputGuard.EvaluateForTranslationRepair(
            "take 50 mg daily", "take 15 mg daily", "en", sourceText: "take 15 mg daily").Accepted);
    }

    [Fact]
    public void EvaluateForTranslationRepair_accepts_a_wrong_language_draft_repaired_to_target()
    {
        Assert.True(QwenRefinementOutputGuard.EvaluateForTranslationRepair(
            "el tipo de letra", "font", "en").Accepted);
        Assert.True(QwenRefinementOutputGuard.EvaluateForTranslationRepair(
            "you are hungry", "Tu as faim", "fr").Accepted);
    }

    [Theory]
    [InlineData("the meeting is at noon", "会议在中午举行", "en")]
    [InlineData("hello world", "こんにちは世界", "zh")]
    [InlineData("the meeting", "the καλημέρα", "en")]
    public void EvaluateForTranslationRepair_rejects_output_in_another_script(string draft, string output, string target)
    {
        Assert.False(QwenRefinementOutputGuard.EvaluateForTranslationRepair(draft, output, target).Accepted);
    }

    [Fact]
    public void EvaluateForTranslationRepair_accepts_latin_serbian_for_sr_latn()
    {
        Assert.True(QwenRefinementOutputGuard.EvaluateForTranslationRepair("Dobar dan", "Dobar dan.", "sr-Latn").Accepted);
    }

    [Fact]
    public void Evaluate_protects_a_name_when_the_source_language_is_known_and_target_is_null()
    {
        QwenRefinementGuardResult result = QwenRefinementOutputGuard.Evaluate(
            "Les arrived early today", "arrived early today", targetLanguage: null, textLanguage: "en");

        Assert.False(result.Accepted);
    }
}
