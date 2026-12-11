namespace Trackdub.Inference.Onnx.Translation;

/// <summary>
/// Longest translation a source segment can carry before its dubbed speech overruns the segment.
/// </summary>
/// <remarks>
/// Each language has a speaking rate measured on the dubbing voice from the benchmark takes. Languages
/// without a measured rate get no budget, so their output is unchanged.
/// </remarks>
internal static class TranslationLengthBudget
{
    // Median characters per second of the Spanish takes from the poc-server-es-qwen-v1 benchmark run.
    private static readonly IReadOnlyDictionary<string, double> CharactersPerSecond =
        new Dictionary<string, double>(StringComparer.OrdinalIgnoreCase)
        {
            ["es"] = 11.3d,
        };

    // Untuned: the amount added to the end-of-sentence logit once a translation is over budget.
    internal const float EndOfSentenceBoost = 3f;

    internal static int? MaxCharacters(double segmentSeconds, string targetLanguage)
    {
        if (!CharactersPerSecond.TryGetValue(targetLanguage, out double rate) ||
            !double.IsFinite(segmentSeconds) || segmentSeconds <= 0d)
        {
            return null;
        }

        return Math.Max(1, (int)Math.Floor(segmentSeconds * rate));
    }
}
