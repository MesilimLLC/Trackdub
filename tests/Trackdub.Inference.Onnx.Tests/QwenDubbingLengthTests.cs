using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Onnx.QwenTextRefinement;
using Trackdub.Domain;
using Xunit;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class QwenDubbingLengthTests
{
    private const string Draft = "El costo total de la misión, sin incluir el vehículo de lanzamiento, pero incluyendo los siete años de operaciones.";

    [Fact]
    public void Segment_that_fits_the_stretch_cap_needs_no_condensation()
    {
        DubbingLengthPlan plan = DubbingLengthPlanner.Plan(Draft, "es", allowedSeconds: 10, actualSeconds: 12);

        Assert.False(plan.NeedsCondensation);
        Assert.Equal(1.2, plan.StretchFactor);
        Assert.Null(plan.HardMax);
        Assert.Null(plan.TargetBudget);
    }

    [Fact]
    public void Segment_shorter_than_its_slot_is_not_stretched()
    {
        DubbingLengthPlan plan = DubbingLengthPlanner.Plan(Draft, "es", allowedSeconds: 10, actualSeconds: 8);

        Assert.False(plan.NeedsCondensation);
        Assert.Equal(1.0, plan.StretchFactor);
    }

    [Fact]
    public void Overrun_beyond_the_stretch_cap_sets_hard_max_and_target_from_the_effective_slot()
    {
        // Effective slot 10 * 1.25 = 12.5 s. 100 chars over 14 s of audio -> floor(100 * 12.5 / 14) = 89.
        DubbingLengthPlan plan = DubbingLengthPlanner.Plan(new string('a', 100), "es", allowedSeconds: 10, actualSeconds: 14);

        Assert.True(plan.NeedsCondensation);
        Assert.Equal(1.25, plan.StretchFactor);
        Assert.Equal(89, plan.HardMax);
        Assert.Equal(78, plan.TargetBudget);
    }

    [Fact]
    public void Mix_plan_ratio_of_1_33_needs_about_a_six_percent_cut()
    {
        DubbingLengthPlan plan = DubbingLengthPlanner.Plan(new string('a', 1000), "es", allowedSeconds: 10, actualSeconds: 13.3);

        Assert.True(plan.NeedsCondensation);
        Assert.InRange(plan.HardMax!.Value, 935, 945);
    }

    [Theory]
    [InlineData(0d, 10d)]
    [InlineData(10d, 0d)]
    [InlineData(10d, -1d)]
    public void Non_positive_durations_are_rejected(double allowed, double actual)
    {
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            DubbingLengthPlanner.Plan(Draft, "es", allowed, actual));
    }

    [Fact]
    public void Counts_characters_with_spaces_for_space_delimited_languages()
    {
        Assert.Equal(Draft.Length, DubbingLengthPlanner.CountUnits(Draft, "es"));
    }

    [Fact]
    public void Counts_only_spoken_characters_for_cjk()
    {
        Assert.Equal(4, DubbingLengthPlanner.CountUnits("你好，世界。", "zh"));
        Assert.Equal(7, DubbingLengthPlanner.CountUnits("こんにちは、世界！", "ja"));
    }

    [Fact]
    public void Measured_spanish_rate_is_used_and_unknown_languages_fall_back()
    {
        Assert.Equal(11.3, DubbingLengthPlanner.CharactersPerSecond("es"));
        Assert.Equal(11.3, DubbingLengthPlanner.CharactersPerSecond("es-MX"));
        Assert.Equal(13.5, DubbingLengthPlanner.CharactersPerSecond("xx"));
    }

    [Fact]
    public void Pass_1_prompt_names_the_language_and_forbids_length_instructions()
    {
        string prompt = QwenInstructPromptBuilder.BuildTranslationPolishPrompt(Draft, "es");

        Assert.Contains("polished es text", prompt, StringComparison.Ordinal);
        Assert.Contains("Preserve all facts, names, numbers", prompt, StringComparison.Ordinal);
        Assert.DoesNotContain("characters", prompt, StringComparison.Ordinal);
    }

    [Fact]
    public void Pass_2_prompt_carries_the_source_draft_and_both_limits()
    {
        string prompt = QwenInstructPromptBuilder.BuildCondensationPrompt(
            "The total cost of the mission.", Draft, "es", targetBudget: 78, hardMax: 89);

        Assert.Contains("Original: The total cost of the mission.", prompt, StringComparison.Ordinal);
        Assert.Contains($"Draft ({DubbingLengthPlanner.CountUnits(Draft, "es")} units):", prompt, StringComparison.Ordinal);
        Assert.Contains("around 78 (strict maximum: 89).", prompt, StringComparison.Ordinal);
    }

    [Fact]
    public void Pass_2_prompt_counts_cjk_units_not_characters()
    {
        string prompt = QwenInstructPromptBuilder.BuildCondensationPrompt(
            "源文本。", "你好，世界。", "zh", targetBudget: 8, hardMax: 10);

        // "你好，世界。" is 6 chars but only 4 spoken units; a raw-length regression would print 6.
        Assert.Contains("Draft (4 units):", prompt, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Condensation_with_no_segments_returns_empty_without_a_model()
    {
        var request = new CondensationRequest([], "es");

        IReadOnlyList<CondensedTextSegment> result = await QwenTextRefinementEngine.CondenseWithLeaseAsync(
            request,
            ExecutionProviderKind.Cpu,
            _ => throw new InvalidOperationException("no lease should be requested"),
            CancellationToken.None);

        Assert.Empty(result);
    }

    [Fact]
    public void Condensation_output_within_hard_max_is_accepted()
    {
        const string draft = "el costo total de la mision sin incluir el vehiculo de lanzamiento pero con siete anos de operaciones";
        var segment = new CondensationInputSegment(0, draft, "the total cost of the mission", HardMax: 60, TargetBudget: 50);
        var request = new CondensationRequest([segment], "es");

        CondensedTextSegment result = QwenTextRefinementEngine.EvaluateCondensation(
            request, segment, "costo total de la mision con siete anos");

        Assert.True(result.Accepted);
        Assert.Equal("costo total de la mision con siete anos", result.Text);
        Assert.Equal(TextRefinementGuardStatus.Accepted, result.GuardStatus);
    }

    [Fact]
    public void Condensation_output_that_keeps_the_unit_count_is_rejected()
    {
        const string draft = "costo total de la mision";
        var segment = new CondensationInputSegment(0, draft, "the total cost of the mission", HardMax: 100, TargetBudget: 50);
        var request = new CondensationRequest([segment], "es");

        CondensedTextSegment result = QwenTextRefinementEngine.EvaluateCondensation(
            request, segment, "costo total de la misión");

        Assert.False(result.Accepted);
    }

    [Fact]
    public void Condensation_output_that_drops_a_unit_within_the_hard_max_is_accepted()
    {
        const string draft = "costo total";
        var segment = new CondensationInputSegment(0, draft, "the total cost", HardMax: 6, TargetBudget: 5);
        var request = new CondensationRequest([segment], "es");

        CondensedTextSegment result = QwenTextRefinementEngine.EvaluateCondensation(
            request, segment, "costo");

        Assert.True(result.Accepted);
    }

    [Fact]
    public void Condensation_output_over_hard_max_falls_back_to_the_draft()
    {
        const string draft = "el costo total de la mision sin incluir el vehiculo de lanzamiento pero con siete anos de operaciones";
        var segment = new CondensationInputSegment(0, draft, "the total cost of the mission", HardMax: 50, TargetBudget: 40);
        var request = new CondensationRequest([segment], "es");

        CondensedTextSegment result = QwenTextRefinementEngine.EvaluateCondensation(
            request, segment, "costo total de la mision sin incluir el vehiculo de lanzamiento y siete anos de operaciones completas y verificadas");

        Assert.False(result.Accepted);
        Assert.Equal(draft, result.Text);
        Assert.Equal(TextRefinementGuardStatus.Rejected, result.GuardStatus);
        Assert.Contains(TextRefinementCorrectionCodes.FallbackUnchanged, result.AppliedCorrections);
        Assert.Contains(TextRefinementCorrectionCodes.LengthGuardTriggered, result.AppliedCorrections);
    }

    [Fact]
    public void Condensation_allows_aggressive_shortening_for_short_drafts()
    {
        const string draft = "hola como estas hoy amigo";
        var segment = new CondensationInputSegment(0, draft, "hello how are you today friend", HardMax: 30, TargetBudget: 25);
        var request = new CondensationRequest([segment], "es");

        CondensedTextSegment result = QwenTextRefinementEngine.EvaluateCondensation(
            request, segment, "hola amigo");

        Assert.True(result.Accepted);
        Assert.Equal("hola amigo", result.Text);
    }

    [Fact]
    public void Condensation_rejects_output_that_drifts_to_another_language()
    {
        const string draft = "hola Maria como estas hoy";
        var segment = new CondensationInputSegment(0, draft, "hello Maria how are you today", HardMax: 30, TargetBudget: 25);
        var request = new CondensationRequest([segment], "es");

        CondensedTextSegment result = QwenTextRefinementEngine.EvaluateCondensation(
            request, segment, "hello Maria");

        Assert.False(result.Accepted);
        Assert.Equal(draft, result.Text);
        Assert.Equal(TextRefinementGuardStatus.Rejected, result.GuardStatus);
        Assert.Contains(TextRefinementCorrectionCodes.LexicalDriftGuardTriggered, result.AppliedCorrections);
    }

    [Fact]
    public void Translation_reference_prompt_labels_the_source_with_its_language()
    {
        string prompt = QwenInstructPromptBuilder.BuildTranslationReferencePrompt(
            "Bonjour le monde.", "Hola mundo.", "es", sourceLanguage: "fr");

        Assert.Contains("Original (fr): Bonjour le monde.", prompt, StringComparison.Ordinal);
        Assert.DoesNotContain("Original (English)", prompt, StringComparison.Ordinal);
    }
}
