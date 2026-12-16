using Trackdub.Contracts.Pipeline;

namespace Trackdub.Inference.Onnx.QwenTextRefinement;

public static class QwenInstructPromptBuilder
{
    private const string AsrPolishSystemPrompt =
        """
        You polish automatic speech recognition transcript text.
        Fix punctuation, capitalization, and obvious grammar errors.
        Remove only obvious ASR artifacts such as duplicated phrase loops or impossible repeated fragments.
        When unsure, preserve the original wording.
        Do not remove natural speech filler unless it is an obvious duplicated loop.
        Do not add, remove, or change factual meaning. Preserve names and numbers exactly.
        Output only the polished transcript text — no explanation, labels, quotes, or speaker tags.
        """;

    public static string BuildAsrPolishPrompt(string segmentText, string? sourceLanguage = null, bool disableThinking = false)
    {
        ArgumentException.ThrowIfNullOrEmpty(segmentText);

        string languagePrefix = string.IsNullOrWhiteSpace(sourceLanguage)
            ? string.Empty
            : $"The transcript language is {sourceLanguage.Trim()}.\n";

        return
            $"<|im_start|>system\n{AsrPolishSystemPrompt}<|im_end|>\n" +
            $"<|im_start|>user\n{languagePrefix}{segmentText}<|im_end|>\n" +
            AssistantPrefix(disableThinking);
    }

    /// <summary>Pass 1: fidelity-first cleanup of a translated segment. Runs on every segment, never changes length on purpose.</summary>
    public static string BuildTranslationPolishPrompt(string segmentText, string? targetLanguage = null, bool disableThinking = false)
    {
        ArgumentException.ThrowIfNullOrEmpty(segmentText);

        string language = LanguageName(targetLanguage);
        string systemPrompt =
            $"""
            You clean up translated transcript text for fluency and readability.
            Output ONLY the polished {language} text — no explanations, labels, quotes, or speaker tags.

            Rules:
            1. Fix punctuation, capitalization, and obvious grammar or translation errors.
            2. Preserve all facts, names, numbers, and nuances exactly.
            3. When unsure, keep the original wording.
            """;

        return
            $"<|im_start|>system\n{systemPrompt}<|im_end|>\n" +
            $"<|im_start|>user\n{segmentText}<|im_end|>\n" +
            AssistantPrefix(disableThinking);
    }

    /// <summary>Pass 2: condense a cleaned translation that overruns its dubbing slot. Runs only on those segments.</summary>
    public static string BuildCondensationPrompt(
        string sourceText,
        string draftText,
        string? targetLanguage,
        int targetBudget,
        int hardMax,
        bool disableThinking = false)
    {
        ArgumentException.ThrowIfNullOrEmpty(draftText);

        string language = LanguageName(targetLanguage);
        string systemPrompt =
            $"""
            You adapt translated dialogue for dubbing so it sounds natural when spoken aloud and fits a strict time limit.
            Output ONLY the shortened {language} text — no explanations, labels, quotes, or speaker tags.

            Rules:
            1. Keep the core message, speaker intent, names, and numbers.
            2. Compress aggressively to fit the length limit: drop filler words, redundancies, and minor modifiers. Use shorter synonyms and contractions.
            3. Prioritize natural spoken rhythm over literal word-for-word translation.
            4. Target length: around {targetBudget} characters (strict maximum: {hardMax} characters).
            """;

        return
            $"<|im_start|>system\n{systemPrompt}<|im_end|>\n" +
            $"<|im_start|>user\nOriginal: {sourceText}\nDraft ({DubbingLengthPlanner.CountUnits(draftText, targetLanguage ?? string.Empty)} chars): {draftText}<|im_end|>\n" +
            AssistantPrefix(disableThinking);
    }

    /// <summary>Pass 1 with the original-language line as a read-only reference, so mistranslations can be spotted.</summary>
    public static string BuildTranslationReferencePrompt(string sourceText, string segmentText, string? targetLanguage, string? sourceLanguage = null, bool disableThinking = false)
    {
        ArgumentException.ThrowIfNullOrEmpty(segmentText);
        ArgumentException.ThrowIfNullOrEmpty(sourceText);

        string language = LanguageName(targetLanguage);
        string sourceLabel = string.IsNullOrWhiteSpace(sourceLanguage)
            ? "Original"
            : $"Original ({sourceLanguage.Trim()})";
        string systemPrompt =
            $"""
            You proofread and repair translated transcript text using the original source text as a reference.
            Output ONLY the final {language} text — no explanations, labels, quotes, or speaker tags.

            Rules:
            1. Compare the Draft against the Original source to catch and fix mistranslations, phonetic errors, and missing or wrong words.
            2. Fix punctuation, capitalization, and obvious grammar errors.
            3. Preserve all names, numbers, and factual details exactly.
            4. Do NOT paraphrase, shorten, or reword parts of the Draft that already accurately convey the Original.
            """;

        return
            $"<|im_start|>system\n{systemPrompt}<|im_end|>\n" +
            $"<|im_start|>user\n{sourceLabel}: {sourceText}\nDraft ({language}): {segmentText}<|im_end|>\n" +
            AssistantPrefix(disableThinking);
    }

    public static string BuildPrompt(
        TextRefinementScope scope,
        string segmentText,
        string? sourceLanguage,
        string? targetLanguage,
        bool disableThinking = false) =>
        scope switch
        {
            TextRefinementScope.Asr => BuildAsrPolishPrompt(segmentText, sourceLanguage, disableThinking),
            TextRefinementScope.Translation => BuildTranslationPolishPrompt(segmentText, targetLanguage, disableThinking),
            _ => throw new ArgumentOutOfRangeException(nameof(scope), scope, "Unsupported text refinement scope.")
        };

    // Qwen3-based models (S1-mini) open a reasoning block by default; an empty block turns it off.
    private static string AssistantPrefix(bool disableThinking) =>
        disableThinking
            ? "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            : "<|im_start|>assistant\n";

    private static string LanguageName(string? targetLanguage) =>
        string.IsNullOrWhiteSpace(targetLanguage) ? "target-language" : targetLanguage.Trim();
}
