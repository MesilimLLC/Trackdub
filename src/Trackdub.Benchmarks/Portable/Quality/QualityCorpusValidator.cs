using System.Security.Cryptography;
using System.Text;
using System.Text.Json;

namespace Trackdub.Benchmarks.Portable.Quality;

/// <summary>Result of validating a quality corpus evalset, rubric, or annotation reference.</summary>
public sealed record QualityValidationResult(
    bool IsValid,
    IReadOnlyList<string> Errors,
    IReadOnlyList<string> Warnings);

/// <summary>
/// Validates Quality Evaluation Corpus v1 manifests, rubrics, and annotation references:
/// enforces SHA-256 hygiene, leakage-free source-group splits, gold-only scoring eligibility,
/// voice-cloning consent, and hash matching across evalset/rubric/annotation/input.
/// </summary>
public static class QualityCorpusValidator
{
    public static bool IsValidSha256(string? value) =>
        !string.IsNullOrWhiteSpace(value) &&
        value.Length == 64 &&
        value.All(Uri.IsHexDigit);

    public static string ComputeUtf8Sha256(string content)
    {
        ArgumentNullException.ThrowIfNull(content);
        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(content));
        return Convert.ToHexString(hash).ToLowerInvariant();
    }

    public static string ComputeCanonicalJsonSha256<T>(T value) =>
        ComputeUtf8Sha256(JsonSerializer.Serialize(value, QualityCorpusJson.Options));

    public static async Task<string> ComputeFileSha256Async(string path, CancellationToken cancellationToken)
    {
        await using FileStream stream = File.OpenRead(path);
        byte[] hash = await SHA256.HashDataAsync(stream, cancellationToken).ConfigureAwait(false);
        return Convert.ToHexString(hash).ToLowerInvariant();
    }

    private static void CheckMediaSplit(string hash, string split, Dictionary<string, string> splits, List<string> errors)
    {
        if (IsValidSha256(hash) && !splits.TryAdd(hash, split) &&
            !string.Equals(splits[hash], split, StringComparison.OrdinalIgnoreCase))
        {
            errors.Add($"Split leakage detected: media SHA-256 '{hash}' appears in both '{splits[hash]}' and '{split}'.");
        }
    }

    public static QualityValidationResult ValidateEvalSet(QualityEvalSetManifest manifest)
    {
        ArgumentNullException.ThrowIfNull(manifest);
        var errors = new List<string>();
        var warnings = new List<string>();

        if (manifest.SchemaVersion != QualityCorpusJson.SchemaVersion)
        {
            errors.Add($"Unsupported evalset schemaVersion {manifest.SchemaVersion}; expected {QualityCorpusJson.SchemaVersion}.");
        }

        if (string.IsNullOrWhiteSpace(manifest.EvalSetId))
        {
            errors.Add("Evalset requires a non-empty evalSetId.");
        }

        if (!IsValidSha256(manifest.SourceManifestSha256))
        {
            errors.Add("Evalset requires a 64-hex sourceManifestSha256.");
        }

        if (manifest.Entries is null || manifest.Entries.Count == 0)
        {
            errors.Add("Evalset must contain at least one fixture entry.");
            return new QualityValidationResult(false, errors, warnings);
        }

        var seenFixtureIds = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var mediaSplits = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        var splitsBySourceGroup = new Dictionary<string, HashSet<string>>(StringComparer.OrdinalIgnoreCase);

        for (int i = 0; i < manifest.Entries.Count; i++)
        {
            QualityEvalSetEntry entry = manifest.Entries[i];
            string prefix = $"Entry[{i}] ({entry.FixtureId})";

            if (string.IsNullOrWhiteSpace(entry.FixtureId))
            {
                errors.Add($"Entry[{i}] requires a non-empty fixtureId.");
            }
            else if (!seenFixtureIds.Add(entry.FixtureId))
            {
                errors.Add($"Duplicate fixtureId '{entry.FixtureId}' in evalset.");
            }

            if (string.IsNullOrWhiteSpace(entry.SourceGroupId))
            {
                errors.Add($"{prefix} requires a non-empty sourceGroupId.");
            }

            if (!IsValidSha256(entry.OriginalSha256))
            {
                errors.Add($"{prefix} requires a 64-hex originalSha256.");
            }

            if (!IsValidSha256(entry.StageInputSha256))
            {
                errors.Add($"{prefix} requires a 64-hex stageInputSha256.");
            }

            if (entry.ExcerptStartMs < 0)
            {
                errors.Add($"{prefix} excerptStartMs must be >= 0.");
            }

            if (entry.ExcerptEndMs.HasValue && entry.ExcerptEndMs.Value <= entry.ExcerptStartMs)
            {
                errors.Add($"{prefix} excerptEndMs ({entry.ExcerptEndMs}) must be > excerptStartMs ({entry.ExcerptStartMs}).");
            }

            if (!QualityCorpusSplits.All.Contains(entry.Split))
            {
                errors.Add($"{prefix} has invalid split '{entry.Split}'.");
            }
            else if (!string.IsNullOrWhiteSpace(entry.SourceGroupId))
            {
                if (!splitsBySourceGroup.TryGetValue(entry.SourceGroupId, out HashSet<string>? groupSplits))
                {
                    groupSplits = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
                    splitsBySourceGroup[entry.SourceGroupId] = groupSplits;
                }
                groupSplits.Add(entry.Split);
                // A derivative may be imported as a new original under another group.
                CheckMediaSplit(entry.OriginalSha256, entry.Split, mediaSplits, errors);
                CheckMediaSplit(entry.StageInputSha256, entry.Split, mediaSplits, errors);
            }

            if (!QualityAnnotationStatuses.All.Contains(entry.AnnotationStatus))
            {
                errors.Add($"{prefix} has invalid annotationStatus '{entry.AnnotationStatus}'.");
            }
            else if (QualityAnnotationStatuses.IsGold(entry.AnnotationStatus))
            {
                if (!IsValidSha256(entry.AnnotationSha256))
                {
                    errors.Add($"{prefix} is marked gold but lacks a valid 64-hex annotationSha256.");
                }
            }
            else
            {
                warnings.Add($"{prefix} has annotationStatus '{entry.AnnotationStatus}' (not gold; ineligible for objective quality qualification).");
            }

            if (entry.ApplicableStages.Contains("translation", StringComparer.OrdinalIgnoreCase))
            {
                if (!string.IsNullOrWhiteSpace(entry.TranslationInputMode) &&
                    entry.TranslationInputMode is not ("gold-transcript" or "asr-output"))
                {
                    errors.Add($"{prefix} has invalid translationInputMode '{entry.TranslationInputMode}'.");
                }
                if (!string.IsNullOrWhiteSpace(entry.TranslationInputMode) && entry.TargetLanguages.Count == 0)
                {
                    errors.Add($"{prefix} translation entry requires at least one target language.");
                }
                if (string.IsNullOrWhiteSpace(entry.TranslationInputMode))
                {
                    warnings.Add($"{prefix} is a legacy translation entry without an explicit translationInputMode.");
                }
            }

            if (entry.TransformReceipt is not null)
            {
                if (!string.Equals(entry.TransformReceipt.ParentSha256, entry.OriginalSha256, StringComparison.OrdinalIgnoreCase))
                {
                    errors.Add($"{prefix} transformReceipt.parentSha256 does not match originalSha256.");
                }
                if (!string.Equals(entry.TransformReceipt.OutputSha256, entry.StageInputSha256, StringComparison.OrdinalIgnoreCase))
                {
                    errors.Add($"{prefix} transformReceipt.outputSha256 does not match stageInputSha256.");
                }
            }
        }

        foreach ((string groupId, HashSet<string> splits) in splitsBySourceGroup)
        {
            if (splits.Count > 1)
            {
                string joined = string.Join(", ", splits.OrderBy(static s => s, StringComparer.OrdinalIgnoreCase));
                errors.Add($"Split leakage detected: sourceGroupId '{groupId}' appears in multiple splits ({joined}).");
            }
        }

        return new QualityValidationResult(errors.Count == 0, errors, warnings);
    }

    public static QualityValidationResult ValidateRubric(QualityRubric rubric)
    {
        ArgumentNullException.ThrowIfNull(rubric);
        var errors = new List<string>();
        var warnings = new List<string>();

        if (rubric.SchemaVersion != QualityCorpusJson.SchemaVersion)
        {
            errors.Add($"Unsupported rubric schemaVersion {rubric.SchemaVersion}.");
        }
        if (string.IsNullOrWhiteSpace(rubric.RubricId))
        {
            errors.Add("Rubric requires a non-empty rubricId.");
        }
        if (string.IsNullOrWhiteSpace(rubric.NormalizerVersion))
        {
            errors.Add("Rubric requires a non-empty normalizerVersion.");
        }
        if (rubric.AsrMaxWordErrorRate is <= 0 or > 1.0)
        {
            errors.Add($"AsrMaxWordErrorRate ({rubric.AsrMaxWordErrorRate}) must be in (0, 1].");
        }
        if (rubric.DiarizationCollarSeconds < 0)
        {
            errors.Add($"DiarizationCollarSeconds ({rubric.DiarizationCollarSeconds}) must be >= 0.");
        }
        if (rubric.AlignmentMinCoverage is < 0 or > 1.0)
        {
            errors.Add($"AlignmentMinCoverage ({rubric.AlignmentMinCoverage}) must be in [0, 1].");
        }
        if (!rubric.CalibratedOnDev)
        {
            warnings.Add("Rubric is marked uncalibrated on dev; pilot qualification remains provisional until calibrated.");
        }

        return new QualityValidationResult(errors.Count == 0, errors, warnings);
    }

    public static QualityValidationResult ValidateAnnotationAgainstEntry(
        QualityEvalSetEntry entry,
        QualityAnnotationReference annotation,
        string? actualAnnotationSha256 = null,
        string? stage = null)
    {
        ArgumentNullException.ThrowIfNull(entry);
        ArgumentNullException.ThrowIfNull(annotation);

        var errors = new List<string>();
        var warnings = new List<string>();

        if (!string.Equals(entry.FixtureId, annotation.FixtureId, StringComparison.OrdinalIgnoreCase))
        {
            errors.Add($"Annotation fixtureId '{annotation.FixtureId}' does not match evalset entry '{entry.FixtureId}'.");
        }
        if (!string.Equals(entry.SourceGroupId, annotation.SourceGroupId, StringComparison.OrdinalIgnoreCase))
        {
            errors.Add($"Annotation sourceGroupId '{annotation.SourceGroupId}' does not match evalset entry '{entry.SourceGroupId}'.");
        }
        if (!string.Equals(entry.OriginalSha256, annotation.OriginalSha256, StringComparison.OrdinalIgnoreCase))
        {
            errors.Add($"Annotation originalSha256 '{annotation.OriginalSha256}' does not match evalset entry '{entry.OriginalSha256}'.");
        }
        if (!string.Equals(entry.StageInputSha256, annotation.StageInputSha256, StringComparison.OrdinalIgnoreCase))
        {
            errors.Add($"Annotation stageInputSha256 '{annotation.StageInputSha256}' does not match evalset entry '{entry.StageInputSha256}'.");
        }
        if (!string.Equals(entry.AnnotationRevision, annotation.AnnotationRevision, StringComparison.Ordinal))
        {
            errors.Add($"Annotation revision '{annotation.AnnotationRevision}' does not match evalset entry '{entry.AnnotationRevision}'.");
        }
        if (!QualityAnnotationStatuses.All.Contains(annotation.AnnotationStatus))
        {
            errors.Add($"Invalid annotationStatus '{annotation.AnnotationStatus}'.");
        }
        if (!string.IsNullOrWhiteSpace(actualAnnotationSha256) &&
            !string.IsNullOrWhiteSpace(entry.AnnotationSha256) &&
            !string.Equals(entry.AnnotationSha256, actualAnnotationSha256, StringComparison.OrdinalIgnoreCase))
        {
            errors.Add($"Annotation SHA-256 mismatch: expected '{entry.AnnotationSha256}', got '{actualAnnotationSha256}'.");
        }
        if (string.Equals(stage, "tts", StringComparison.OrdinalIgnoreCase) && !annotation.VoiceConsentGranted)
        {
            errors.Add($"Fixture '{annotation.FixtureId}' lacks explicit voiceConsentGranted=true for TTS voice-cloning evaluation.");
        }
        if (!QualityAnnotationStatuses.IsGold(annotation.AnnotationStatus))
        {
            warnings.Add($"Annotation status is '{annotation.AnnotationStatus}'; not adjudicated gold.");
        }

        foreach (string locale in entry.TargetLanguages.Where(locale => !annotation.ReferenceTranslations.ContainsKey(locale)))
        {
            if (QualityAnnotationStatuses.IsGold(entry.AnnotationStatus))
            {
                errors.Add($"Gold annotation lacks reference translation for target locale '{locale}'.");
            }
            else
            {
                warnings.Add($"Draft annotation lacks reference translation for target locale '{locale}'.");
            }
        }

        if (QualityAnnotationStatuses.IsGold(annotation.AnnotationStatus))
        {
            IEnumerable<string> reviewableLocales = annotation.ReferenceTranslations.Keys
                .Concat(annotation.ReferenceTranslationAlternatives.Keys)
                .Distinct(StringComparer.OrdinalIgnoreCase);
            foreach (string locale in reviewableLocales)
            {
                int reviewers = annotation.TranslationReviews
                    .Where(r => r.IsBilingual &&
                                string.Equals(r.TargetLanguage, locale, StringComparison.OrdinalIgnoreCase) &&
                                (string.Equals(r.ReviewStatus, QualityAnnotationStatuses.Reviewed, StringComparison.OrdinalIgnoreCase) ||
                                 string.Equals(r.ReviewStatus, QualityAnnotationStatuses.Gold, StringComparison.OrdinalIgnoreCase)))
                    .Select(r => r.ReviewerId)
                    .Where(id => !string.IsNullOrWhiteSpace(id))
                    .Distinct(StringComparer.OrdinalIgnoreCase)
                    .Count();
                if (reviewers < 2)
                {
                    errors.Add(
                        $"Gold reference translation '{locale}' requires independent bilingual review from at least 2 reviewers; found {reviewers}.");
                }
            }
        }

        foreach (QualityTranslationReview review in annotation.TranslationReviews.Where(static r => r.SemanticFidelity is < 1 or > 5 || r.Naturalness is < 1 or > 5))
        {
            errors.Add($"Translation review by '{review.ReviewerId}' has ratings outside the 1-5 range.");
        }

        foreach (QualityWordTiming word in annotation.Words)
        {
            if (word.StartMs < 0 || word.EndMs <= word.StartMs)
            {
                errors.Add($"Invalid word timing [{word.StartMs}, {word.EndMs}) for '{word.Text}'.");
            }
        }

        foreach (QualityTimeRegion region in annotation.VadRegions)
        {
            if (region.StartMs < 0 || region.EndMs <= region.StartMs)
            {
                errors.Add($"Invalid VAD region [{region.StartMs}, {region.EndMs}).");
            }
        }

        return new QualityValidationResult(errors.Count == 0, errors, warnings);
    }
}
