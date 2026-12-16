using System.Text.RegularExpressions;

namespace Trackdub.Inference.Onnx.QwenTextRefinement;

/// <summary>
/// Decides whether a translated segment needs condensation before dubbing. The audio may be stretched
/// up to <see cref="DefaultMaxStretch"/>; only the part stretching cannot cover is cut from the text.
/// </summary>
public static partial class DubbingLengthPlanner
{
    public const double DefaultMaxStretch = 1.25;
    public const double DefaultBuffer = 0.88;

    private static readonly IReadOnlyDictionary<string, double> MeasuredCharactersPerSecond =
        new Dictionary<string, double>(StringComparer.OrdinalIgnoreCase)
        {
            ["es"] = 11.3,
        };

    private static readonly IReadOnlyDictionary<string, double> FallbackCharactersPerSecond =
        new Dictionary<string, double>(StringComparer.OrdinalIgnoreCase)
        {
            ["en"] = 13.5,
            ["fr"] = 13.5,
            ["de"] = 11.5,
            ["ja"] = 6.0,
            ["ko"] = 5.2,
            ["zh"] = 5.0,
        };

    private static readonly HashSet<string> CjkLanguages =
        new(StringComparer.OrdinalIgnoreCase) { "zh", "zh-cn", "zh-tw", "ja", "ko" };

    /// <summary>Characters per second used to size a budget before any audio exists.</summary>
    public static double CharactersPerSecond(string language)
    {
        string code = PrimaryTag(language);
        if (MeasuredCharactersPerSecond.TryGetValue(code, out double measured))
        {
            return measured;
        }

        return FallbackCharactersPerSecond.TryGetValue(code, out double fallback) ? fallback : 13.5;
    }

    public static int CountUnits(string text, string language) =>
        CjkLanguages.Contains(PrimaryTag(language))
            ? CjkNonSpokenRegex().Replace(text, string.Empty).Length
            : text.Length;

    public static DubbingLengthPlan Plan(
        string text,
        string language,
        double allowedSeconds,
        double actualSeconds,
        double maxStretch = DefaultMaxStretch,
        double buffer = DefaultBuffer)
    {
        ArgumentException.ThrowIfNullOrEmpty(text);
        if (!(allowedSeconds > 0))
            throw new ArgumentOutOfRangeException(nameof(allowedSeconds), "Must be positive.");
        if (!(actualSeconds > 0))
            throw new ArgumentOutOfRangeException(nameof(actualSeconds), "Must be positive.");
        if (!(maxStretch >= 1))
            throw new ArgumentOutOfRangeException(nameof(maxStretch), "Must be >= 1.");
        if (!(buffer > 0 && buffer <= 1))
            throw new ArgumentOutOfRangeException(nameof(buffer), "Must be in (0, 1].");

        double effectiveSlot = allowedSeconds * maxStretch;
        if (actualSeconds <= effectiveSlot)
        {
            return new DubbingLengthPlan(
                NeedsCondensation: false,
                StretchFactor: Math.Round(Math.Max(1.0, actualSeconds / allowedSeconds), 3),
                HardMax: null,
                TargetBudget: null);
        }

        int units = CountUnits(text, language);
        int hardMax = Math.Max(1, (int)Math.Floor(units * (effectiveSlot / actualSeconds)));
        int targetBudget = Math.Max(1, (int)Math.Round(hardMax * buffer, MidpointRounding.ToEven));
        return new DubbingLengthPlan(
            NeedsCondensation: true,
            StretchFactor: maxStretch,
            HardMax: hardMax,
            TargetBudget: targetBudget);
    }

    private static string PrimaryTag(string language)
    {
        string trimmed = language.Trim();
        string tag = trimmed.Split(['-', '_'], 2)[0].ToLowerInvariant();
        return tag.Length > 0 ? tag : trimmed.ToLowerInvariant();
    }

    [GeneratedRegex(@"[\s\.,!?;:、。，！？；：「」『』（）\(\)\-—""'…]", RegexOptions.CultureInvariant)]
    private static partial Regex CjkNonSpokenRegex();
}

public sealed record DubbingLengthPlan(bool NeedsCondensation, double StretchFactor, int? HardMax, int? TargetBudget);
