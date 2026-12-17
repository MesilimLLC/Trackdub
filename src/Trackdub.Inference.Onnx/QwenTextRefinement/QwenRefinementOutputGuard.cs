using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;
using Trackdub.Contracts.Pipeline;

namespace Trackdub.Inference.Onnx.QwenTextRefinement;

public sealed record QwenRefinementGuardResult(
    string CleanedOutput,
    bool Accepted,
    TextRefinementGuardStatus GuardStatus,
    string DisplayedText,
    IReadOnlyList<string> AppliedCorrections);

public static partial class QwenRefinementOutputGuard
{
    private static readonly string[] ExplanationPatterns =
    [
        "here is",
        "here's",
        "the polished",
        "polished text",
        "polished transcript",
        "corrected text",
        "as an ai",
        "i have polished"
    ];

    private static readonly string[] SpecialTokenMarkers =
    [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|assistant|>",
        "<|system|>",
        "<|user|>"
    ];

    /// <param name="textLanguage">Language of <paramref name="originalText"/>. Used to pick the name-filter
    /// profile when no target language is given; unknown or unmapped languages fall back to the union.</param>
    public static QwenRefinementGuardResult Evaluate(
        string originalText,
        string modelOutput,
        string? targetLanguage = null,
        string? textLanguage = null) =>
        EvaluateCore(originalText, originalText, modelOutput, GuardPolicy.Polish, targetLanguage, textLanguage);

    /// <summary>
    /// Pass-2 condensation guard: keeps the format, length and name/number checks but replaces the
    /// polish edit-distance limit with a lexical-drift check, because aggressive shortening is the
    /// requested operation and must not be rejected for changing most of the draft's wording.
    /// </summary>
    public static QwenRefinementGuardResult EvaluateForCondensation(string draftText, string modelOutput, string? targetLanguage = null) =>
        EvaluateCore(draftText, draftText, modelOutput, GuardPolicy.Condensation, targetLanguage, textLanguage: null);

    /// <summary>
    /// Source-referenced translation repair guard: the source line can legitimately require wording
    /// that differs sharply from the draft (a wrong draft is the thing being repaired), so the
    /// polish edit-distance limit does not apply. Name/number checks still anchor on the draft,
    /// and the drift check verifies the output lands in the target language rather than comparing
    /// it to the draft, which may itself be in the wrong language.
    /// </summary>
    /// <param name="sourceText">When given, numbers and names are checked against the source rather than
    /// the draft: the draft is the text being repaired, so its numbers and names may be the wrong ones.</param>
    public static QwenRefinementGuardResult EvaluateForTranslationRepair(
        string draftText,
        string modelOutput,
        string? targetLanguage = null,
        string? sourceText = null,
        string? sourceLanguage = null) =>
        EvaluateCore(
            draftText,
            string.IsNullOrWhiteSpace(sourceText) ? draftText : sourceText,
            modelOutput,
            GuardPolicy.TranslationRepair,
            targetLanguage,
            textLanguage: sourceLanguage);

    private enum GuardPolicy
    {
        Polish,
        Condensation,
        TranslationRepair
    }

    private static QwenRefinementGuardResult EvaluateCore(
        string originalText,
        string referenceText,
        string modelOutput,
        GuardPolicy policy,
        string? targetLanguage,
        string? textLanguage)
    {
        ArgumentNullException.ThrowIfNull(originalText);
        ArgumentNullException.ThrowIfNull(modelOutput);

        int languageProfile = FunctionWordProfileIndex(targetLanguage);
        var corrections = new List<string>();
        string cleaned = CleanModelOutput(modelOutput, corrections);
        if (string.IsNullOrWhiteSpace(cleaned))
        {
            return Fallback(originalText, TextRefinementCorrectionCodes.ExplanationOutputRejected);
        }

        if (ContainsExplanationPattern(cleaned))
        {
            return Fallback(originalText, TextRefinementCorrectionCodes.ExplanationOutputRejected);
        }

        if (ContainsFormatViolation(cleaned))
        {
            return Fallback(originalText, TextRefinementCorrectionCodes.FormatGuardTriggered);
        }

        if (ContainsMultiSegmentLeakage(originalText, cleaned))
        {
            return Fallback(originalText, TextRefinementCorrectionCodes.FormatGuardTriggered);
        }

        if (TriggersLengthGuard(originalText, cleaned))
        {
            return Fallback(originalText, TextRefinementCorrectionCodes.LengthGuardTriggered);
        }

        if (policy == GuardPolicy.Polish && TriggersEditDistanceGuard(originalText, cleaned))
        {
            return Fallback(originalText, TextRefinementCorrectionCodes.LengthGuardTriggered);
        }

        // Name filtering needs a per-text profile: the repair draft may be in a different
        // language than the target, and an explicitly unmapped target must not borrow another
        // language's stopwords ("Les" is French, but a perfectly good name elsewhere). The
        // repair draft keeps the union fallback (-1) because its language is unknown; an
        // unmapped non-empty target gets the shared-only set (-2). A null target keeps the
        // union too: callers that never specified a language get the lenient historical
        // behavior rather than suddenly protecting every capitalized word.
        int textNameProfile = FunctionWordProfileIndex(textLanguage);
        int targetNameProfile = languageProfile >= 0
            ? languageProfile
            : string.IsNullOrWhiteSpace(targetLanguage)
                ? (textNameProfile >= 0 ? textNameProfile : UnmappedOrUnknownProfile(textLanguage))
                : UnmappedTargetProfile;
        int originalNameProfile = policy == GuardPolicy.TranslationRepair
            ? (textNameProfile >= 0 ? textNameProfile : UnmappedOrUnknownProfile(textLanguage))
            : targetNameProfile;
        if (TriggersNameNumberGuard(referenceText, cleaned, originalNameProfile, targetNameProfile))
        {
            return Fallback(originalText, TextRefinementCorrectionCodes.NameNumberGuardTriggered);
        }

        if (policy == GuardPolicy.Condensation && TriggersLexicalDriftGuard(originalText, cleaned, languageProfile))
        {
            return Fallback(originalText, TextRefinementCorrectionCodes.LexicalDriftGuardTriggered);
        }

        if (policy == GuardPolicy.TranslationRepair && TriggersTargetLanguageDrift(cleaned, targetLanguage))
        {
            return Fallback(originalText, TextRefinementCorrectionCodes.LexicalDriftGuardTriggered);
        }

        if (string.Equals(NormalizeWhitespace(originalText), NormalizeWhitespace(cleaned), StringComparison.Ordinal))
        {
            return new QwenRefinementGuardResult(
                cleaned,
                Accepted: false,
                TextRefinementGuardStatus.Unchanged,
                DisplayedText: originalText,
                [TextRefinementCorrectionCodes.FallbackUnchanged]);
        }

        return new QwenRefinementGuardResult(
            cleaned,
            Accepted: true,
            TextRefinementGuardStatus.Accepted,
            DisplayedText: cleaned,
            [TextRefinementCorrectionCodes.ModelPolishApplied]);
    }

    private static QwenRefinementGuardResult Fallback(string originalText, string reasonCode) =>
        new(
            originalText,
            Accepted: false,
            TextRefinementGuardStatus.Rejected,
            DisplayedText: originalText,
            [TextRefinementCorrectionCodes.FallbackUnchanged, reasonCode]);

    private static string CleanModelOutput(string modelOutput, List<string> corrections)
    {
        string result = modelOutput.Trim();
        bool stripped = false;

        foreach (string marker in SpecialTokenMarkers)
        {
            if (result.Contains(marker, StringComparison.OrdinalIgnoreCase))
            {
                result = result.Replace(marker, string.Empty, StringComparison.OrdinalIgnoreCase);
                stripped = true;
            }
        }

        result = result.Trim().Trim('"', '\'', '`');
        if (stripped && !string.IsNullOrWhiteSpace(result))
        {
            corrections.Add(TextRefinementCorrectionCodes.SpecialTokenStripped);
        }

        return result.Trim();
    }

    private static bool ContainsExplanationPattern(string text)
    {
        string lower = text.ToLowerInvariant();
        return ExplanationPatterns.Any(pattern => lower.Contains(pattern, StringComparison.Ordinal));
    }

    private static bool ContainsFormatViolation(string text)
    {
        if (SpeakerLabelRegex().IsMatch(text))
        {
            return true;
        }

        if (text.Contains('\n') || text.Contains('\r'))
        {
            return true;
        }

        return MarkdownListRegex().IsMatch(text);
    }

    private static bool ContainsMultiSegmentLeakage(string originalText, string cleaned)
    {
        if (!originalText.Contains('\n', StringComparison.Ordinal) &&
            cleaned.Contains("\n\n", StringComparison.Ordinal))
        {
            return true;
        }

        return false;
    }

    private static bool TriggersLengthGuard(string originalText, string cleaned)
    {
        int inputLength = originalText.Length;
        if (inputLength == 0)
        {
            return false;
        }

        int maxLength = Math.Min((int)Math.Ceiling(inputLength * 1.35), inputLength + 80);
        return cleaned.Length > maxLength;
    }

    private static bool TriggersEditDistanceGuard(string originalText, string cleaned)
    {
        if (originalText.Length >= 40)
        {
            return false;
        }

        // Punctuation and case are the primary polish operations. Measure
        // lexical changes so short replies such as "hi" -> "Hi." remain valid.
        string originalWords = NormalizeForEditDistance(originalText);
        string cleanedWords = NormalizeForEditDistance(cleaned);
        double ratio = NormalizedLevenshteinRatio(originalWords, cleanedWords);
        return ratio > 0.45;
    }

    private static string NormalizeForEditDistance(string text) =>
        string.Join(" ", WordTokenRegex().Matches(text).Select(match => match.Value)).ToLowerInvariant();

    private static bool TriggersNameNumberGuard(string originalText, string cleaned, int originalProfile, int cleanedProfile)
    {
        IReadOnlyList<string> originalNumbers = ExtractNumericTokens(originalText);
        IReadOnlyList<string> cleanedNumbers = ExtractNumericTokens(cleaned);
        if (!NumericTokenSetsEqual(originalNumbers, cleanedNumbers))
        {
            return true;
        }

        // Capitalization is a requested correction, not evidence of a new name.
        // Protect name-like words from either text by comparing their occurrences
        // against all words in the other text, independent of capitalization.
        HashSet<string> protectedNames = ExtractNameLikeTokens(originalText, originalProfile, otherText: null)
            .Concat(ExtractNameLikeTokens(cleaned, cleanedProfile, originalText))
            .ToHashSet(StringComparer.OrdinalIgnoreCase);
        IEnumerable<string> originalNames = NameOccurrences(originalText, protectedNames);
        IEnumerable<string> cleanedNames = NameOccurrences(cleaned, protectedNames);
        return !originalNames.SequenceEqual(cleanedNames, StringComparer.OrdinalIgnoreCase);
    }

    // A lowercase word right after a subject pronoun is a verb ("I mark calendars"), not an
    // occurrence of a name that shares its spelling. Capitalized occurrences still count.
    private static List<string> NameOccurrences(string text, HashSet<string> protectedNames)
    {
        MatchCollection matches = WordTokenRegex().Matches(text);
        var names = new List<string>();
        for (int index = 0; index < matches.Count; index++)
        {
            string word = matches[index].Value;
            if (!protectedNames.Contains(word))
            {
                continue;
            }

            bool verbAfterSubject = char.IsLower(word[0])
                && index > 0
                && AllSubjectPronouns.Contains(matches[index - 1].Value.ToLowerInvariant());
            if (!verbAfterSubject)
            {
                names.Add(word);
            }
        }

        return names;
    }

    private static IReadOnlyList<string> ExtractNumericTokens(string text)
    {
        MatchCollection matches = NumericTokenRegex().Matches(text);
        var tokens = new List<string>(matches.Count);
        foreach (Match match in matches)
        {
            tokens.Add(NormalizeNumericToken(match.Value));
        }

        return tokens;
    }

    private static bool NumericTokenSetsEqual(IReadOnlyList<string> left, IReadOnlyList<string> right)
    {
        if (left.Count != right.Count)
        {
            return false;
        }

        string[] sortedLeft = left.OrderBy(static token => token, StringComparer.Ordinal).ToArray();
        string[] sortedRight = right.OrderBy(static token => token, StringComparer.Ordinal).ToArray();
        for (int index = 0; index < sortedLeft.Length; index++)
        {
            if (!string.Equals(sortedLeft[index], sortedRight[index], StringComparison.Ordinal))
            {
                return false;
            }
        }

        return true;
    }

    private static string NormalizeNumericToken(string token) =>
        token.Replace(",", string.Empty, StringComparison.Ordinal)
            .Replace(" ", string.Empty, StringComparison.Ordinal)
            .TrimEnd('.', ';', ':');

    private static IReadOnlyList<string> ExtractNameLikeTokens(string text, int languageProfile, string? otherText)
    {
        MatchCollection matches = NameLikeTokenRegex().Matches(text);
        HashSet<string> stopwords = NameGuardStopwordsFor(languageProfile);
        var tokens = new List<string>(matches.Count);
        foreach (Match match in matches)
        {
            string normalized = NormalizeNameToken(match.Value);
            if (stopwords.Contains(normalized))
            {
                continue;
            }

            // Only the output may restate a sentence-initial capital as an ordinary word: "Open the
            // side door." restates "open the side door". The draft's capitals still count as names,
            // so "Mark arrived early. I mark calendars." keeps "Mark" protected.
            if (otherText is not null && IsSentenceInitial(text, match.Index) && WordAppears(otherText, normalized))
            {
                continue;
            }

            tokens.Add(normalized);
        }

        return tokens;
    }

    private static bool IsSentenceInitial(string text, int index)
    {
        for (int position = index - 1; position >= 0; position--)
        {
            if (!char.IsWhiteSpace(text[position]))
            {
                return ".!?。！？".IndexOf(text[position]) >= 0;
            }
        }

        return true;
    }

    private static bool WordAppears(string text, string word) =>
        WordTokenRegex().Matches(text).Any(match => string.Equals(NormalizeNameToken(match.Value), word, StringComparison.OrdinalIgnoreCase));

    // Closed-class words are never names, but sentence-initial capitalization makes them look
    // name-like ("The total..." -> "Total..."). Filtering them keeps dropped articles and
    // conjunctions from reading as name changes. Modal verbs that double as names (will, may,
    // can) stay out on purpose. The per-language sets also feed the condensation drift vote.
    private static readonly HashSet<string> EnglishFunctionWords = new(StringComparer.Ordinal)
    {
        "the", "a", "an", "and", "but", "or", "nor", "so", "yet", "for", "to", "of", "in", "on",
        "at", "by", "with", "from", "as", "is", "are", "was", "were", "be", "been", "being", "am",
        "it", "its", "this", "that", "these", "those", "there", "here", "i", "you", "he", "she",
        "we", "they", "them", "his", "her", "their", "our", "your", "my", "me", "him", "us",
        "do", "does", "did", "done", "have", "has", "had", "having", "not", "no", "yes", "if",
        "then", "than", "when", "while", "who", "whom", "whose", "which", "what", "where", "why",
        "how", "all", "any", "both", "each", "few", "more", "most", "other", "some", "such",
        "only", "own", "same", "too", "very", "just", "should", "would", "could", "might", "must",
        "shall", "now", "also", "about", "into", "over", "after", "before", "between", "under",
        "again", "once", "out", "up", "down", "off", "above", "below", "against", "during",
        "without", "within", "upon", "toward", "towards", "per", "via", "whether", "either",
        "neither", "lest", "unto"
    };

    private static readonly HashSet<string> SpanishFunctionWords = new(StringComparer.Ordinal)
    {
        "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "en", "y", "o", "u",
        "por", "para", "con", "sin", "sobre", "bajo", "entre", "hasta", "desde", "hacia", "según",
        "cada", "que", "se", "lo", "le", "les", "me", "te", "nos", "os", "mi", "mis", "tu", "tus",
        "su", "sus", "no", "sí", "ni", "también", "tampoco", "sino", "como", "cómo", "dónde",
        "cuándo", "quién", "quiénes", "cuál", "cuáles", "cuánto", "aquí", "allí", "ahí", "ahora",
        "antes", "después", "durante", "muy", "más", "menos", "tan", "tanto", "poco", "mucho",
        "algo", "nada", "alguien", "nadie", "alguno", "ninguno", "varios", "mismo", "misma",
        "otro", "otra", "otros", "otras", "todo", "toda", "todos", "todas", "a", "al", "ante",
        "tras", "e", "pero", "mas", "aunque", "porque", "pues", "entonces", "luego", "mientras",
        "además", "así", "aún", "aun", "ya", "cuando", "donde", "quien", "cual", "cuanto",
        "cuanta", "cuántos", "cuántas", "cuyo", "cuya", "cuyos", "cuyas", "quizá", "quizás",
        "acaso", "apenas", "siquiera", "incluso",
        // Copula and high-frequency auxiliaries; words shared with other profiles (es, son, ha)
        // are filtered out of the exclusive vote sets automatically.
        "es", "son", "está", "están", "esté", "estén", "sea", "sean", "ser", "estar", "soy",
        "eres", "somos", "sois", "fue", "fueron", "era", "eran", "he", "has", "ha", "hemos",
        "han", "hay", "había", "habían", "tiene", "tienen", "tener", "tienes", "hace", "hacen",
        "hacer", "voy", "vas", "va", "vamos", "van", "fui", "fuiste", "fuimos", "fueron",
        "ido", "vista", "visto", "dicho", "hecho", "puesto", "quiere", "quieren", "querer",
        "puede", "pueden", "poder", "debe", "deben", "deber", "sabe", "saben", "saber",
        // Imperfect, future and subjunctive stems of ser/estar/haber so valid output is not
        // outvoted by stray forms that collide with English words ("as" is French too).
        "estoy", "estás", "estaba", "estabas", "estábamos", "estabais", "estaban",
        "estuve", "estuviste", "estuvo", "estuvimos", "estuvisteis", "estuvieron",
        "estaré", "estarás", "estará", "estaremos", "estaréis", "estarán",
        "estaría", "estarías", "estaríamos", "estaríais", "estarían",
        "estés", "estemos", "estéis", "estando", "sido", "siendo",
        "seré", "serás", "será", "seremos", "seréis", "serán", "sería", "serían",
        "haya", "hayas", "hayamos", "hayáis", "hayan", "habría", "habrían",
        "hubiera", "hubieras", "hubiéramos", "hubierais", "hubieran",
        "hube", "hubiste", "hubo", "hubimos", "hubisteis", "hubieron",
        "habré", "habrás", "habrá", "habremos", "habréis", "habrán",
        "habría", "habrías", "habríamos", "habríais"
    };

    private static readonly HashSet<string> FrenchFunctionWords = new(StringComparer.Ordinal)
    {
        "le", "la", "les", "un", "une", "des", "du", "au", "aux", "en", "et", "ou", "mais", "donc",
        "car", "ni", "que", "qui", "quoi", "dont", "où", "quand", "comment", "pourquoi", "combien",
        "avec", "sans", "sous", "dans", "sur", "chez", "jusque", "ce", "cet", "cette", "ces",
        "son", "sa", "ses", "mon", "ma", "mes", "ton", "ta", "tes", "notre", "votre", "leur",
        "leurs", "moi", "toi", "il", "elle", "nous", "vous", "ils", "elles", "me", "te", "se",
        "ne", "je", "tu", "on", "est", "sont", "plus", "moins", "beaucoup", "peu", "trop",
        "très", "tout", "tous", "toute", "toutes", "autre", "autres", "même", "mêmes", "chaque",
        "plusieurs", "quel", "quelle", "quels", "quelles", "ici", "là", "maintenant", "ensuite",
        "après", "avant", "puis", "alors", "déjà", "encore", "comme", "suivant", "selon", "voici",
        "voilà", "non", "oui", "si", "y", "lorsque", "puisque", "quoique", "afin", "enfin", "soit",
        "vers", "durant", "malgré", "hors",
        // High-frequency verb forms; words shared with other profiles (as, a, es, son, va)
        // are filtered out of the exclusive vote sets automatically.
        "ai", "as", "a", "avons", "avez", "ont", "avais", "avait", "avions", "aviez",
        "avaient", "aurai", "auras", "aura", "aurons", "aurez", "auront", "aurais",
        "aurait", "aurions", "auriez", "auraient", "suis", "es", "sommes", "êtes",
        "étais", "était", "étions", "étiez", "étaient", "serai", "seras", "sera",
        "serons", "serez", "seront", "serais", "serait", "serions", "seriez", "seraient",
        "peux", "peut", "pouvons", "pouvez", "peuvent", "pouvais", "pouvait",
        "pouvions", "pouviez", "pouvaient", "veux", "veut", "voulons", "voulez",
        "veulent", "voulais", "voulait", "voudrais", "voudrait", "doit", "devons",
        "devez", "doivent", "devais", "devait", "sais", "sait", "savons", "savez",
        "savent", "savais", "savait", "viens", "vient", "venons", "venez", "viennent",
        "vais", "vas", "va", "allons", "allez", "vont", "fais", "fait", "faisons",
        "faites", "font", "fallait", "fallu", "dû", "due", "dus", "dues", "pu", "pus",
        "put", "pûmes", "purent", "vu", "vue", "vus", "vues", "dit", "dite", "dits",
        "dites", "mis", "mise", "mises", "pris", "prise", "prises", "su", "sue", "sues",
        "lu", "lue", "lues", "cru", "crue", "crues", "vécu", "vécue", "vécus", "vécues"
    };

    private static readonly HashSet<string> GermanFunctionWords = new(StringComparer.Ordinal)
    {
        "der", "die", "das", "den", "dem", "ein", "eine", "einer", "eines", "einem", "kein",
        "keine", "keinen", "keiner", "keinem", "keines", "und", "oder", "aber", "denn", "sondern",
        "als", "wenn", "weil", "dass", "ob", "wie", "wo", "wann", "warum", "wer", "wen", "wem",
        "was", "welcher", "welche", "welches", "ich", "du", "er", "sie", "es", "wir", "ihr", "man",
        "mich", "dich", "sich", "uns", "euch", "mir", "dir", "mein", "meine", "dein", "deine",
        "sein", "seine", "unser", "unsere", "euer", "ist", "sind", "war", "waren", "hat", "haben",
        "hatte", "hatten", "wird", "werden", "wurde", "wurden", "mit", "ohne", "für", "gegen",
        "um", "durch", "vor", "bei", "hinter", "neben", "zwischen", "über", "unter", "an", "auf",
        "aus", "zu", "nach", "seit", "von", "auch", "schon", "noch", "nie", "immer", "sehr", "mehr",
        "wenig", "viel", "nur", "ganz", "halb", "ja", "nein", "bitte", "danke", "hier", "dort",
        "jetzt", "dann", "heute", "morgen", "gestern", "oft", "manchmal", "überall", "irgendwo",
        "irgendwann", "irgendwie", "obwohl", "jedoch", "deshalb", "deswegen", "daher", "trotzdem",
        "während", "bevor", "nachdem", "sobald", "falls", "seitdem", "indem", "sowie", "zwar",
        "dennoch", "allerdings", "übrigens", "insofern", "demnach", "folglich", "somit", "dazu",
        "dabei", "davon", "dafür", "dagegen", "daneben", "darunter", "darüber", "davor", "dahinter"
    };

    // Stopword sets are per target language: unioning all four would strip valid content words
    // and names from unrelated languages ("car" is French for "because", "hat"/"man" are German,
    // "Les"/"Son" are names in English). The union remains only as the fallback for targets
    // outside the four profiled languages.
    private static readonly HashSet<string>[] NameGuardStopwordsByProfile =
    [
        EnglishFunctionWords,
        SpanishFunctionWords,
        FrenchFunctionWords,
        GermanFunctionWords
    ];

    private static readonly HashSet<string> NameGuardStopwordsAll = new(
        EnglishFunctionWords
            .Concat(SpanishFunctionWords)
            .Concat(FrenchFunctionWords)
            .Concat(GermanFunctionWords),
        StringComparer.Ordinal);

    // Words closed in every profiled language: the only safe exclusions when the target
    // language itself is unmapped and no single profile can be trusted.
    private static readonly HashSet<string> NameGuardStopwordsShared = new(
        EnglishFunctionWords
            .Intersect(SpanishFunctionWords)
            .Intersect(FrenchFunctionWords)
            .Intersect(GermanFunctionWords),
        StringComparer.Ordinal);

    private const int UnknownLanguageProfile = -1;
    private const int UnmappedTargetProfile = -2;

    private static HashSet<string> NameGuardStopwordsFor(int languageProfile) => languageProfile switch
    {
        >= 0 => NameGuardStopwordsByProfile[languageProfile],
        UnmappedTargetProfile => NameGuardStopwordsShared,
        _ => NameGuardStopwordsAll
    };

    // Negator sets are keyed by the draft's dominant function-word language, in the same order as
    // FunctionWordProfileIndex. Every negator also joins each profile's content stopwords (see
    // BuildContentStopwordsByProfile) so that a dropped negator never counts as lost content.
    private static readonly HashSet<string> EnglishNegationWords = new(StringComparer.Ordinal)
    {
        "no", "not", "never", "none", "nobody", "nothing", "neither", "nor", "without",
        "cannot", "can't", "don't", "doesn't", "didn't", "won't", "wouldn't", "shouldn't",
        "couldn't", "isn't", "aren't", "wasn't", "weren't", "haven't", "hasn't", "hadn't",
        "mustn't", "needn't", "ain't", "hardly", "scarcely", "barely", "seldom", "rarely"
    };

    private static readonly HashSet<string> SpanishNegationWords = new(StringComparer.Ordinal)
    {
        "no", "nunca", "jamas", "ni", "tampoco", "sin", "ningun", "ninguna", "ninguno", "ningunos",
        "ningunas", "nada", "nadie"
    };

    private static readonly HashSet<string> FrenchNegationWords = new(StringComparer.Ordinal)
    {
        "ne", "pas", "non", "jamais", "rien", "personne", "aucun", "aucune", "guere"
    };

    private static readonly HashSet<string> GermanNegationWords = new(StringComparer.Ordinal)
    {
        "nicht", "kein", "keine", "keinen", "keiner", "keinem", "keines", "nie", "niemals",
        "ohne", "weder", "kaum", "selten"
    };

    private static readonly HashSet<string>[] NegationWordsByProfile =
    [
        EnglishNegationWords, SpanishNegationWords, FrenchNegationWords, GermanNegationWords
    ];

    private static readonly HashSet<string> NegationWords = new(
        EnglishNegationWords.Concat(SpanishNegationWords).Concat(FrenchNegationWords).Concat(GermanNegationWords),
        StringComparer.Ordinal);

    // Contrastive words end a negator's clause even without punctuation. Coordinated predicates
    // ("do not smoke or drink") stay in scope, so the coordinating words are not listed:
    // "sin incluir el vehiculo pero con siete anos" negates only "incluir el vehiculo".
    private static readonly HashSet<string> EnglishClauseBreaks = new(StringComparer.Ordinal)
    {
        "but", "whereas", "however", "although", "though", "yet"
    };

    private static readonly HashSet<string> SpanishClauseBreaks = new(StringComparer.Ordinal)
    {
        "pero", "aunque", "sino"
    };

    private static readonly HashSet<string> FrenchClauseBreaks = new(StringComparer.Ordinal)
    {
        "mais", "pourtant", "cependant"
    };

    private static readonly HashSet<string> GermanClauseBreaks = new(StringComparer.Ordinal)
    {
        "aber", "sondern", "doch", "obwohl"
    };

    private static readonly HashSet<string>[] ClauseBreaksByProfile =
    [
        EnglishClauseBreaks, SpanishClauseBreaks, FrenchClauseBreaks, GermanClauseBreaks
    ];

    private static readonly HashSet<string> AllClauseBreaks = new(
        EnglishClauseBreaks.Concat(SpanishClauseBreaks).Concat(FrenchClauseBreaks).Concat(GermanClauseBreaks),
        StringComparer.Ordinal);

    // Content words for the condensation drift check: modal verbs (safe here because this set
    // never feeds name detection), low-information adverbs, greetings and fillers. Everything
    // else counts as content. Applied on top of each language's function-word profile.
    private static readonly HashSet<string> ContentStopwordsExtras = new(StringComparer.Ordinal)
    {
        "will", "would", "can", "could", "shall", "should", "may", "might", "must",
        "very", "really", "quite", "rather", "pretty", "fairly", "simply", "merely",
        "especially", "particularly", "generally", "typically", "mainly", "mostly", "largely",
        "partly", "fully", "completely", "totally", "entirely", "wholly", "highly", "deeply",
        "clearly", "obviously", "apparently", "probably", "possibly", "perhaps", "maybe",
        "definitely", "certainly", "surely", "indeed", "truly", "actually", "basically",
        "essentially", "primarily", "chiefly", "ever", "never", "always", "often", "sometimes",
        "usually", "almost", "nearly",
        // Greetings, courtesies and fillers carry no message content.
        "hello", "hi", "hey", "please", "thanks", "thank", "sorry", "yes", "yeah", "yep", "nope",
        "ok", "okay", "welcome", "goodbye", "bye", "hmm", "uh", "um", "oh", "ah", "well"
    };

    // ContentWords folds diacritics before lookup, so the stopword sets need folded copies or
    // accented entries (además, für, très) would count as content.
    private static readonly HashSet<string>[] ContentStopwordsByProfile = BuildContentStopwordsByProfile();

    private static readonly HashSet<string> ContentStopwordsAll = new(
        ContentStopwordsByProfile.SelectMany(static set => set),
        StringComparer.Ordinal);

    private static HashSet<string>[] BuildContentStopwordsByProfile()
    {
        HashSet<string>[] profiles =
        [
            FoldStopwords(EnglishFunctionWords),
            FoldStopwords(SpanishFunctionWords),
            FoldStopwords(FrenchFunctionWords),
            FoldStopwords(GermanFunctionWords)
        ];
        HashSet<string> extras = FoldStopwords(ContentStopwordsExtras);
        extras.UnionWith(NegationWords);
        for (int index = 0; index < profiles.Length; index++)
        {
            profiles[index].UnionWith(extras);
        }

        return profiles;
    }

    private static HashSet<string> ContentStopwordsFor(int languageProfile) =>
        languageProfile >= 0 ? ContentStopwordsByProfile[languageProfile] : ContentStopwordsAll;

    // French verb forms that are also ordinary English words. They are not English function words,
    // so the occurrence check alone would leave them voting French.
    private static readonly HashSet<string> EnglishHomographs = new(StringComparer.Ordinal)
    {
        "font", "aura", "due", "dues", "put", "sue", "pus"
    };

    // Words shared across profiles (no, si, es, la, en) carry no language signal, so each
    // profile keeps only its exclusive words before voting.
    private static readonly HashSet<string>[] ExclusiveFunctionWordProfiles = BuildExclusiveFunctionWordProfiles();

    private static HashSet<string> FoldStopwords(HashSet<string> words) =>
        new(words.Select(static word => StripDiacritics(word).ToLowerInvariant()), StringComparer.Ordinal);

    private static HashSet<string>[] BuildExclusiveFunctionWordProfiles()
    {
        HashSet<string>[] folded =
        [
            FoldStopwords(EnglishFunctionWords),
            FoldStopwords(SpanishFunctionWords),
            FoldStopwords(FrenchFunctionWords),
            FoldStopwords(GermanFunctionWords)
        ];
        var occurrences = new Dictionary<string, int>(StringComparer.Ordinal);
        foreach (HashSet<string> profile in folded)
        {
            foreach (string word in profile)
            {
                occurrences[word] = occurrences.TryGetValue(word, out int count) ? count + 1 : 1;
            }
        }

        for (int index = 0; index < folded.Length; index++)
        {
            folded[index].RemoveWhere(word => occurrences[word] > 1 || EnglishHomographs.Contains(word));
        }

        return folded;
    }

    private const double MinimumContentWordOverlap = 0.3;

    private const int CjkScript = 1;
    private const int KanaScript = 2;
    private const int HangulScript = 4;
    private const int CyrillicScript = 8;
    private const int ArabicScript = 16;
    private const int DevanagariScript = 32;
    private const int ThaiScript = 64;

    // Sentinel for ExpectedScriptMaskFor: the target uses Latin script, so any non-Latin
    // script bit in the output is drift (en/es/fr/de and explicit -Latn subtags).
    private const int LatinScriptMask = -1;

    // Condensation must not silently change language or message: reject output whose script
    // profile differs from the draft in either direction (en -> zh, zh -> en), whose dominant
    // function-word language differs (es -> en even when cognates survive), or that shares
    // almost no content words with the draft. A negator is load-bearing while a content word in its clause survives; if the whole clause was
    // condensed away, the missing negator is expected rather than drift.
    private static bool TriggersLexicalDriftGuard(string draftText, string cleaned, int languageProfile)
    {
        if (TriggersScriptDrift(draftText, cleaned)
            || TriggersFunctionLanguageDrift(draftText, cleaned))
        {
            return true;
        }

        HashSet<string> draftWords = ContentWords(draftText, languageProfile);
        HashSet<string> outputWords = ContentWords(cleaned, languageProfile);
        if (draftWords.Count == 0 && outputWords.Count == 0)
        {
            // Polarity still matters when every word is a stopword: "No, no." -> "Yes." has no
            // content words on either side, but it reverses the answer.
            return TriggersNegationFlip(draftText, cleaned, languageProfile);
        }

        int shared = draftWords.Count(word => outputWords.Contains(word));
        if (draftWords.Count < 3)
        {
            if (shared == 0)
            {
                return true;
            }
        }
        else
        {
            int required = Math.Max(2, (int)Math.Ceiling(draftWords.Count * MinimumContentWordOverlap));
            if (shared < required)
            {
                return true;
            }
        }

        return TriggersNegationFlip(draftText, cleaned, languageProfile);
    }

    // A shortening may drop a script the draft used (kana removed from Japanese), but it must
    // not introduce one and must keep at least one script the draft used. Dropping a script also
    // needs evidence that the output is still the draft's language: every Han character left must
    // come from the draft, because a Chinese rewrite of Japanese uses simplified forms the draft
    // never had.
    private static bool TriggersScriptDrift(string draftText, string cleaned)
    {
        int draftMask = ScriptMask(draftText);
        int outputMask = ScriptMask(cleaned);
        if ((outputMask == 0 && draftMask != 0) || (outputMask & ~draftMask) != 0)
        {
            return true;
        }

        return outputMask != draftMask
            && cleaned.Any(character => IsHanCharacter(character) && !draftText.Contains(character));
    }

    private static int UnmappedOrUnknownProfile(string? textLanguage) =>
        string.IsNullOrWhiteSpace(textLanguage) ? UnknownLanguageProfile : UnmappedTargetProfile;

    private static bool IsHanCharacter(char character) =>
        (character >= '\u4E00' && character <= '\u9FFF') || (character >= '\u3400' && character <= '\u4DBF');

    // Function words carry a language signature that content overlap cannot: cognates like
    // "hospital"/"central" survive an es -> en rewrite, but "el"/"de" do not become "the"/"of".
    // Only profile-exclusive words vote; shared words (no, si, es, la) and ties abstain.
    private static bool TriggersFunctionLanguageDrift(string draftText, string cleaned)
    {
        int draftLanguage = DominantFunctionWordIndex(draftText);
        int outputLanguage = DominantFunctionWordIndex(cleaned);
        return draftLanguage >= 0 && outputLanguage >= 0 && draftLanguage != outputLanguage;
    }

    private static int DominantFunctionWordIndex(string text)
    {
        int[] scores = new int[ExclusiveFunctionWordProfiles.Length];
        foreach (Match match in WordTokenRegex().Matches(text))
        {
            string word = FoldLookupToken(match.Value);
            for (int index = 0; index < ExclusiveFunctionWordProfiles.Length; index++)
            {
                if (ExclusiveFunctionWordProfiles[index].Contains(word))
                {
                    scores[index]++;
                }
            }
        }

        int best = -1;
        int bestScore = 0;
        bool tied = false;
        for (int index = 0; index < scores.Length; index++)
        {
            if (scores[index] > bestScore)
            {
                best = index;
                bestScore = scores[index];
                tied = false;
            }
            else if (scores[index] == bestScore && scores[index] > 0)
            {
                tied = true;
            }
        }

        return tied ? -1 : best;
    }

    // Repair output must land in the TARGET language, not merely differ from the draft: a
    // wrong-language draft is exactly what repair exists to fix, so comparing draft to output
    // would reject the correct answer. The function-word vote covers en/es/fr/de; the script
    // mask covers the other tracked languages; unmapped targets abstain entirely.
    private static bool TriggersTargetLanguageDrift(string cleaned, string? targetLanguage)
    {
        int profile = FunctionWordProfileIndex(targetLanguage);
        if (profile >= 0)
        {
            int outputLanguage = DominantFunctionWordIndex(cleaned);
            if (outputLanguage >= 0 && outputLanguage != profile)
            {
                return true;
            }
        }

        if (!HasLetter(cleaned))
        {
            // Number-and-punctuation output has no script to judge; the number guard has already
            // checked its digits.
            return false;
        }

        int mask = ScriptMask(cleaned);
        int expectedMask = ExpectedScriptMaskFor(targetLanguage);
        if (expectedMask == LatinScriptMask)
        {
            // ScriptMask does not track Greek or other scripts, so an untracked output reads as
            // mask 0. A Latin target therefore needs Latin letters and no letters from other scripts.
            return mask != 0 || !ContainsLatinLetter(cleaned) || ContainsNonLatinLetter(cleaned);
        }

        // The output's script set must be a non-empty subset of the target's: an empty mask
        // means the target script was lost entirely, and extra bits mean the output carries
        // a script the target does not use (kana inside a zh repair).
        return expectedMask != 0 && (mask == 0 || (mask & ~expectedMask) != 0);
    }

    private static int FunctionWordProfileIndex(string? targetLanguage)
    {
        string primary = PrimaryLanguageSubtag(targetLanguage);
        return primary switch
        {
            "en" => 0,
            "es" => 1,
            "fr" => 2,
            "de" => 3,
            _ => -1
        };
    }

    private static int ExpectedScriptMaskFor(string? targetLanguage)
    {
        string? tag = NormalizeLanguageTag(targetLanguage);
        if (tag is null)
        {
            return 0;
        }

        // A BCP-47 script subtag (four letters) wins over the primary language's default
        // script, so "sr-Latn" requires Latin output while bare "sr" defaults to Cyrillic.
        string[] parts = tag.Split('-');
        for (int index = 1; index < parts.Length; index++)
        {
            // A single-character subtag starts an extension or private-use section ("x-latn" is
            // private data), and the script subtag must come before it.
            if (parts[index].Length == 1)
            {
                break;
            }

            if (parts[index].Length == 4 && parts[index].All(static c => c is >= 'a' and <= 'z'))
            {
                int? scripted = parts[index] switch
                {
                    "latn" => LatinScriptMask,
                    "cyrl" => CyrillicScript,
                    "hans" or "hant" => CjkScript,
                    "jpan" => CjkScript | KanaScript,
                    "kore" => HangulScript,
                    "arab" => ArabicScript,
                    "deva" => DevanagariScript,
                    "thai" => ThaiScript,
                    _ => null
                };
                if (scripted.HasValue)
                {
                    return scripted.Value;
                }
            }
        }

        return PrimaryLanguageSubtag(targetLanguage) switch
        {
            "en" or "es" or "fr" or "de" => LatinScriptMask,
            "zh" => CjkScript,
            "ja" => CjkScript | KanaScript,
            "ko" => HangulScript,
            "ru" or "uk" or "bg" or "mk" or "sr" => CyrillicScript,
            "ar" or "fa" or "ur" => ArabicScript,
            "hi" or "mr" or "ne" => DevanagariScript,
            "th" => ThaiScript,
            _ => 0
        };
    }

    private static string PrimaryLanguageSubtag(string? targetLanguage)
    {
        string? tag = NormalizeLanguageTag(targetLanguage);
        if (tag is null)
        {
            return string.Empty;
        }

        int separator = tag.IndexOf('-');
        return separator >= 0 ? tag[..separator] : tag;
    }

    private static string? NormalizeLanguageTag(string? targetLanguage)
    {
        if (string.IsNullOrWhiteSpace(targetLanguage))
        {
            return null;
        }

        return targetLanguage.Trim().ToLowerInvariant().Replace('_', '-');
    }

    private const string ClauseBoundaries = ".,;:!?()。，；：！？";

    private static readonly char[] ClauseBoundaryChars = ClauseBoundaries.ToCharArray();

    private static bool TriggersNegationFlip(string draftText, string cleaned, int languageProfile)
    {
        int draftLanguage = DominantFunctionWordIndex(draftText);
        HashSet<string> negators = NegatorsFor(languageProfile, draftLanguage);
        HashSet<string> clauseBreaks = ClauseBreaksFor(languageProfile, draftLanguage);
        HashSet<string> subjects = SubjectPronounsFor(languageProfile, draftLanguage);
        List<NegatedScope> scopes = NegatedScopes(draftText, negators, clauseBreaks, subjects, languageProfile);
        if (scopes.Count == 0)
        {
            return HasNegation(cleaned, negators);
        }

        // Polarity is judged per output clause: a negator elsewhere in the output does not keep
        // this clause's negation, and a clause that drops its negator while restating the
        // negated content is a flip.
        List<(HashSet<string> Words, bool Negated, List<string> Tokens)> outputClauses = SplitClauses(cleaned, clauseBreaks, subjects)
            .Select(clause => (ContentWords(string.Join(' ', clause), languageProfile), clause.Any(word => negators.Contains(word)), clause))
            .ToList();
        List<List<string>> draftAffirmativeRuns = AffirmativeRuns(SplitClauses(draftText, clauseBreaks, subjects), negators);
        List<HashSet<string>> draftAffirmative = SplitClauses(draftText, clauseBreaks, subjects)
            .Where(clause => !clause.Any(negators.Contains))
            .Select(clause => ContentWords(string.Join(' ', clause), languageProfile))
            .Where(words => words.Count > 0)
            .ToList();
        if (outputClauses.Any(clause => clause.Negated
                && clause.Words.Count > 0
                && !scopes.Any(scope => clause.Words.IsSubsetOf(scope.Governed))
                && draftAffirmative.Any(words => clause.Words.IsSubsetOf(words))))
        {
            return true;
        }

        foreach (NegatedScope scope in scopes)
        {
            if (scope.Governed.Count >= 2
                && outputClauses.Any(clause => !clause.Negated
                    && clause.Words.IsSupersetOf(scope.Governed)
                    && !RetainsDraftClause(draftAffirmativeRuns, clause.Tokens)))
            {
                return true;
            }

            if (scope.Governed.Count == 0)
            {
                if (!outputClauses.Any(clause => clause.Negated))
                {
                    return true;
                }

                continue;
            }

            if (scope.Distinct.Count > 0
                && outputClauses.Any(clause => !clause.Negated && clause.Words.Overlaps(scope.Distinct)))
            {
                return true;
            }
        }

        return false;
    }

    // Consecutive affirmative fragments form one run, so wording split by punctuation or a
    // contrastive word ("The main door, however, is open.") still matches. A negated fragment
    // ends the run, so retained wording never spans a negated clause.
    private static List<List<string>> AffirmativeRuns(List<List<string>> clauses, HashSet<string> negators)
    {
        var runs = new List<List<string>>();
        List<string>? current = null;
        foreach (List<string> clause in clauses)
        {
            if (clause.Any(negators.Contains))
            {
                current = null;
                continue;
            }

            if (current is null)
            {
                current = [];
                runs.Add(current);
            }

            current.AddRange(clause);
        }

        return runs;
    }

    // Exempts only wording the draft actually kept: the output's tokens must appear contiguously in
    // a draft affirmative clause. Matching word sets alone would accept an imperative reversal
    // ("Open the main door.") of "The main door is open.".
    private static bool RetainsDraftClause(List<List<string>> draftClauses, List<string> outputTokens)
    {
        if (outputTokens.Count == 0)
        {
            return false;
        }

        return draftClauses.Any(draft =>
            Enumerable.Range(0, Math.Max(0, draft.Count - outputTokens.Count + 1))
                .Any(start => draft.Skip(start).Take(outputTokens.Count).SequenceEqual(outputTokens)));
    }

    // The target language and the draft's dominant language both contribute. A draft in the
    // wrong language keeps its negation visible, and a homograph that misleads the draft vote
    // is covered by the target's set.
    private static HashSet<string> NegatorsFor(int targetLanguage, int draftLanguage) =>
        LanguageSetUnion(NegationWordsByProfile, NegationWords, targetLanguage, draftLanguage);

    private static HashSet<string> ClauseBreaksFor(int targetLanguage, int draftLanguage) =>
        LanguageSetUnion(ClauseBreaksByProfile, AllClauseBreaks, targetLanguage, draftLanguage);

    private static HashSet<string> LanguageSetUnion(
        HashSet<string>[] setsByProfile, HashSet<string> fallback, int first, int second)
    {
        if (first < 0 && second < 0)
        {
            return fallback;
        }

        var union = new HashSet<string>(StringComparer.Ordinal);
        if (first >= 0)
        {
            union.UnionWith(setsByProfile[first]);
        }

        if (second >= 0)
        {
            union.UnionWith(setsByProfile[second]);
        }

        return union;
    }

    // A coordinator followed by a clause subject starts an independent clause ("I do not smoke and
    // I run"), so the negator must not reach it. A coordinator before a predicate ("do not open the
    // door or touch the window") keeps the shared negator.
    private static readonly HashSet<string> CoordinatingWords = new(StringComparer.Ordinal)
    {
        "and", "or", "y", "o", "et", "ou", "und", "oder"
    };

    // Matched in raw lowercase form: Spanish "tú" and "él" carry accents that tell them apart from
    // the possessive "tu" and the article "el", which fold to the same token. German "ihr" and "es"
    // are left out: both are also possessive or object forms ("und ihr Auto").
    private static readonly HashSet<string> EnglishSubjectPronouns = new(StringComparer.Ordinal)
    {
        "i", "you", "he", "she", "we", "they", "it"
    };

    private static readonly HashSet<string> SpanishSubjectPronouns = new(StringComparer.Ordinal)
    {
        "yo", "tú", "él", "ella", "nosotros", "nosotras", "ellos", "ellas", "usted", "ustedes"
    };

    private static readonly HashSet<string> FrenchSubjectPronouns = new(StringComparer.Ordinal)
    {
        "je", "tu", "il", "elle", "nous", "vous", "ils", "elles", "on"
    };

    private static readonly HashSet<string> GermanSubjectPronouns = new(StringComparer.Ordinal)
    {
        "ich", "du", "er", "sie", "wir"
    };

    private static readonly HashSet<string>[] SubjectPronounsByProfile =
    [
        EnglishSubjectPronouns, SpanishSubjectPronouns, FrenchSubjectPronouns, GermanSubjectPronouns
    ];

    private static readonly HashSet<string> AllSubjectPronouns = new(
        EnglishSubjectPronouns.Concat(SpanishSubjectPronouns).Concat(FrenchSubjectPronouns).Concat(GermanSubjectPronouns),
        StringComparer.Ordinal);

    private static HashSet<string> SubjectPronounsFor(int targetLanguage, int draftLanguage) =>
        LanguageSetUnion(SubjectPronounsByProfile, AllSubjectPronouns, targetLanguage, draftLanguage);

    // Splits at punctuation and contrastive words, so a negator never reaches across a clause
    // break to a word in a different clause.
    private static List<List<string>> SplitClauses(string text, HashSet<string> clauseBreaks, HashSet<string> clauseSubjects)
    {
        MatchCollection matches = WordTokenRegex().Matches(text);
        var clauses = new List<List<string>> { new() };
        int previousEnd = 0;
        for (int index = 0; index < matches.Count; index++)
        {
            Match match = matches[index];
            bool punctuationBefore = text.IndexOfAny(ClauseBoundaryChars, previousEnd, match.Index - previousEnd) >= 0;
            string folded = FoldLookupToken(match.Value);
            bool contrastive = clauseBreaks.Contains(folded);
            bool coordinatedSubject = CoordinatingWords.Contains(folded)
                && index + 1 < matches.Count
                && clauseSubjects.Contains(matches[index + 1].Value.ToLowerInvariant());
            if ((punctuationBefore || contrastive || coordinatedSubject) && clauses[^1].Count > 0)
            {
                clauses.Add(new List<string>());
            }

            if (!contrastive && !coordinatedSubject)
            {
                clauses[^1].Add(folded);
            }

            previousEnd = match.Index + match.Length;
        }

        return clauses;
    }

    private sealed record NegatedScope(HashSet<string> Governed, HashSet<string> Distinct);

    // A negator governs the content after it in its clause, or the content before it when it
    // ends the clause. Words that a retained clause (one without a negator) also states are not
    // counted, since that clause keeps them whatever happens to the negated one. Words shared
    // between negated clauses still count, so a repeated negation cannot hide a flip.
    private static List<NegatedScope> NegatedScopes(
        string text, HashSet<string> negators, HashSet<string> clauseBreaks, HashSet<string> clauseSubjects, int languageProfile)
    {
        List<List<string>> clauses = SplitClauses(text, clauseBreaks, clauseSubjects);
        List<HashSet<string>> clauseWords = clauses
            .Select(clause => ContentWords(string.Join(' ', clause), languageProfile))
            .ToList();
        List<bool> negated = clauses
            .Select(clause => clause.Any(word => negators.Contains(word)))
            .ToList();

        var scopes = new List<NegatedScope>();
        for (int clauseIndex = 0; clauseIndex < clauses.Count; clauseIndex++)
        {
            List<string> clause = clauses[clauseIndex];
            for (int position = 0; position < clause.Count; position++)
            {
                if (!negators.Contains(clause[position]))
                {
                    continue;
                }

                HashSet<string> governed = ContentWords(string.Join(' ', clause.Skip(position + 1)), languageProfile);
                if (governed.Count == 0)
                {
                    governed = ContentWords(string.Join(' ', clause.Take(position)), languageProfile);
                }

                var retained = new HashSet<string>(StringComparer.Ordinal);
                for (int other = 0; other < clauses.Count; other++)
                {
                    if (other != clauseIndex && !negated[other])
                    {
                        retained.UnionWith(clauseWords[other]);
                    }
                }

                HashSet<string> distinct = new(governed.Where(word => !retained.Contains(word)), StringComparer.Ordinal);
                scopes.Add(new NegatedScope(governed, distinct));
            }
        }

        return scopes;
    }

    private static bool HasNegation(string text, HashSet<string> negators)
    {
        foreach (Match match in WordTokenRegex().Matches(text))
        {
            if (negators.Contains(FoldLookupToken(match.Value)))
            {
                return true;
            }
        }

        return false;
    }


    private static bool HasLetter(string text) =>
        text.EnumerateRunes().Any(static rune => System.Text.Rune.IsLetter(rune));

    private static bool ContainsLatinLetter(string text) =>
        text.EnumerateRunes().Any(static rune => System.Text.Rune.IsLetter(rune) && IsLatinLetter(rune.Value));

    private static bool ContainsNonLatinLetter(string text) =>
        text.EnumerateRunes().Any(static rune => System.Text.Rune.IsLetter(rune) && !IsLatinLetter(rune.Value));

    // Basic and Latin-1 Supplement, Latin Extended-A/B, and Latin Extended Additional (Vietnamese).
    private static bool IsLatinLetter(int c) =>
        c < 0x0250 || (c >= 0x1E00 && c <= 0x1EFF);

    private static int ScriptMask(string text)
    {
        int mask = 0;
        foreach (char c in text)
        {
            int code = c;
            if (code is >= 0x3400 and <= 0x4DBF or >= 0x4E00 and <= 0x9FFF or >= 0xF900 and <= 0xFAFF)
            {
                mask |= CjkScript;
            }
            else if (code is >= 0x3040 and <= 0x30FF or >= 0x31F0 and <= 0x31FF)
            {
                mask |= KanaScript;
            }
            else if (code is >= 0x1100 and <= 0x11FF or >= 0x3130 and <= 0x318F or >= 0xA960 and <= 0xA97F
                or >= 0xAC00 and <= 0xD7AF or >= 0xD7B0 and <= 0xD7FF)
            {
                mask |= HangulScript;
            }
            else if (code is >= 0x0400 and <= 0x04FF or >= 0x0500 and <= 0x052F or >= 0x2DE0 and <= 0x2DFF
                or >= 0xA640 and <= 0xA69F)
            {
                mask |= CyrillicScript;
            }
            else if (code is >= 0x0600 and <= 0x06FF or >= 0x0750 and <= 0x077F or >= 0x08A0 and <= 0x08FF
                or >= 0xFB50 and <= 0xFDFF or >= 0xFE70 and <= 0xFEFF)
            {
                mask |= ArabicScript;
            }
            else if (code is >= 0x0900 and <= 0x097F)
            {
                mask |= DevanagariScript;
            }
            else if (code is >= 0x0E00 and <= 0x0E7F or >= 0x0E80 and <= 0x0EFF)
            {
                mask |= ThaiScript;
            }
        }

        return mask;
    }

    private static HashSet<string> ContentWords(string text, int languageProfile)
    {
        HashSet<string> stopwords = ContentStopwordsFor(languageProfile);
        var words = new HashSet<string>(StringComparer.Ordinal);
        foreach (Match match in WordTokenRegex().Matches(text))
        {
            AddContentWords(match.Value, stopwords, words);
        }

        return words;
    }

    private static void AddContentWords(string token, HashSet<string> stopwords, HashSet<string> words)
    {
        if (!ContainsWideScriptChar(token))
        {
            AddContentWord(token, stopwords, words);
            return;
        }

        // Unspaced scripts tokenize as a single run, so overlap would be all-or-nothing.
        // Count each ideograph/kana as its own unit; Latin/digit fragments stay whole words.
        var buffer = new StringBuilder();
        foreach (Rune rune in token.EnumerateRunes())
        {
            if (IsWideScriptChar(rune.Value))
            {
                FlushContentBuffer(buffer, stopwords, words);
                words.Add(rune.ToString());
            }
            else
            {
                buffer.Append(rune);
            }
        }

        FlushContentBuffer(buffer, stopwords, words);
    }

    private static void FlushContentBuffer(StringBuilder buffer, HashSet<string> stopwords, HashSet<string> words)
    {
        if (buffer.Length == 0)
        {
            return;
        }

        AddContentWord(buffer.ToString(), stopwords, words);
        buffer.Clear();
    }

    private static void AddContentWord(string word, HashSet<string> stopwords, HashSet<string> words)
    {
        string folded = FoldLookupToken(word);
        if (folded.Length > 1 && !stopwords.Contains(folded))
        {
            words.Add(folded);
        }
    }

    // WordTokenRegex accepts typographic apostrophes (don’t) while the stopword/negation sets
    // store straight ones; fold both to the same form before any set lookup.
    private static string FoldLookupToken(string token) =>
        StripDiacritics(token).Replace('’', '\'').Replace('‘', '\'').ToLowerInvariant();

    private static bool ContainsWideScriptChar(string token) => token.Any(static c => IsWideScriptChar(c));

    // CJK ideographs and kana carry no word spacing; Hangul is excluded because Korean text is
    // already space-separated into word-like tokens.
    private static bool IsWideScriptChar(int code) =>
        code is >= 0x3400 and <= 0x4DBF or >= 0x4E00 and <= 0x9FFF or >= 0xF900 and <= 0xFAFF
            or >= 0x3040 and <= 0x30FF or >= 0x31F0 and <= 0x31FF;

    private static string StripDiacritics(string text)
    {
        string decomposed = text.Normalize(NormalizationForm.FormD);
        var builder = new StringBuilder(decomposed.Length);
        foreach (char c in decomposed)
        {
            if (CharUnicodeInfo.GetUnicodeCategory(c) != UnicodeCategory.NonSpacingMark)
            {
                builder.Append(c);
            }
        }

        return builder.ToString().Normalize(NormalizationForm.FormC);
    }

    private static string NormalizeNameToken(string token)
    {
        string trimmed = token.Trim().TrimEnd('.', ',', ';', ':');
        return trimmed.ToLowerInvariant();
    }

    private static string NormalizeWhitespace(string text) =>
        WhitespaceRegex().Replace(text.Trim(), " ");

    private static double NormalizedLevenshteinRatio(string left, string right)
    {
        if (left.Length == 0 && right.Length == 0)
        {
            return 0;
        }

        int distance = LevenshteinDistance(left, right);
        int maxLength = Math.Max(left.Length, right.Length);
        return maxLength == 0 ? 0 : (double)distance / maxLength;
    }

    private static int LevenshteinDistance(string left, string right)
    {
        int[,] distances = new int[left.Length + 1, right.Length + 1];
        for (int i = 0; i <= left.Length; i++)
        {
            distances[i, 0] = i;
        }

        for (int j = 0; j <= right.Length; j++)
        {
            distances[0, j] = j;
        }

        for (int i = 1; i <= left.Length; i++)
        {
            for (int j = 1; j <= right.Length; j++)
            {
                int cost = left[i - 1] == right[j - 1] ? 0 : 1;
                distances[i, j] = Math.Min(
                    Math.Min(distances[i - 1, j] + 1, distances[i, j - 1] + 1),
                    distances[i - 1, j - 1] + cost);
            }
        }

        return distances[left.Length, right.Length];
    }

    [GeneratedRegex(@"(?i)(?:speaker\s*\d+\s*:|^\s*\[[^\]]+\]\s*:)", RegexOptions.CultureInvariant)]
    private static partial Regex SpeakerLabelRegex();

    [GeneratedRegex(@"(?m)^\s*[-*]\s+", RegexOptions.CultureInvariant)]
    private static partial Regex MarkdownListRegex();

    [GeneratedRegex(@"\b\d+(?:[.,]\d+)*\b", RegexOptions.CultureInvariant)]
    private static partial Regex NumericTokenRegex();

    [GeneratedRegex(@"\b\p{Lu}[\p{Ll}\p{M}]+(?:['’][\p{L}\p{M}]+)?\b", RegexOptions.CultureInvariant)]
    private static partial Regex NameLikeTokenRegex();

    [GeneratedRegex(@"\b\p{L}[\p{L}\p{M}]*(?:['’][\p{L}\p{M}]+)?\b", RegexOptions.CultureInvariant)]
    private static partial Regex WordTokenRegex();

    [GeneratedRegex(@"\s+", RegexOptions.CultureInvariant)]
    private static partial Regex WhitespaceRegex();
}
