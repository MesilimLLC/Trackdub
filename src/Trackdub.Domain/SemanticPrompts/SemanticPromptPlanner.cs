using System.Collections.Immutable;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Domain.SemanticPrompts;

/// <summary>Provenance of an immutable provider output; its bytes must be verified before planning.</summary>
public sealed record SemanticEvidenceOrigin(string ModelId, string Revision, string OutputSha256)
{
    internal void Validate()
    {
        if (string.IsNullOrWhiteSpace(ModelId) || string.IsNullOrWhiteSpace(Revision) ||
            ModelId.Length > 256 || Revision.Length > 256 || !SemanticPromptPlanner.IsHash(OutputSha256))
        {
            throw new ArgumentException("Invalid semantic model provenance.");
        }
    }
}

public sealed record AudioSemanticEvidence(string SourceSha256, string Caption,
    ImmutableArray<string> Labels, SemanticEvidenceOrigin Origin)
{
    /// <summary>Optional verified alignment of the exact audio derivative to the original video PTS.</summary>
    public VisualInterval? SourceRange { get; init; }
    public string? AudioInputSha256 { get; init; }
}

/// <summary>Detector coordinates in the decoded frame, XYXY, not an identity or a mask.</summary>
public sealed record SemanticDetection(string Label, double Left, double Top, double Right, double Bottom);

public sealed record VisualSemanticEvidence(VisualSourceKey Source, long SourcePts, string FrameSha256,
    int FrameWidth, int FrameHeight, ImmutableArray<SemanticDetection> Detections, SemanticEvidenceOrigin Origin);

/// <summary>A source-bound visual proposal; may initialize tracking but cannot confirm a speaker.</summary>
public sealed record SemanticPersonSeed(VisualSourceKey Source, long SourcePts, string FrameSha256,
    string Label, double Left, double Top, double Right, double Bottom, SemanticEvidenceOrigin Origin)
{
    public int FrameWidth { get; init; }
    public int FrameHeight { get; init; }
}

/// <summary>Caption of the exact selected box's crop, not an entire scene caption.</summary>
public sealed record SemanticTargetCaption(SemanticPersonSeed Seed, string CropSha256,
    string Caption, SemanticEvidenceOrigin Origin);

public sealed record SemanticScenePromptPlan(string DefaultSpeechPrompt,
    ImmutableArray<string> SpeechSuggestions, ImmutableArray<string> OtherSoundSuggestions,
    ImmutableArray<SemanticPersonSeed> PersonSeeds);

/// <summary>A suggested descriptor for a selected visual target. No activity, identity or edit authorization.</summary>
public sealed record SemanticTargetDescription(SemanticPersonSeed Seed, string Description,
    SemanticEvidenceOrigin? AudioOrigin, SemanticEvidenceOrigin? CropCaptionOrigin)
{
    public string? CropSha256 { get; init; }
    public VisualInterval? AudioSourceRange { get; init; }
    public string? AudioInputSha256 { get; init; }
}

/// <summary>Portable, bounded normalization of independent caption and detection evidence.
/// Consumers must still establish target selection, source/region alignment, active speaker evidence
/// and verified masks before invoking identity-specific separation.</summary>
public static class SemanticPromptPlanner
{
    private const string GenericSpeech = "speech";
    private static readonly string[] PersonLabels = ["man", "woman", "person", "human"];
    private static readonly string[] SpeechPhrases = ["man speaking", "woman speaking", "person speaking"];
    private static readonly string[] BackgroundLabels = ["music", "rain", "wind", "applause", "laughter",
        "traffic noise", "engine", "dog barking", "door slamming", "crowd noise"];
    private static readonly string[] Colors = ["grey", "gray", "black", "white", "red", "blue", "purple",
        "green", "yellow", "brown", "striped"];
    private static readonly string[] Clothing = ["blazer", "jacket", "shirt", "t shirt", "suit", "dress", "top"];

    public static SemanticScenePromptPlan Plan(string sourceSha256, AudioSemanticEvidence? audio,
        VisualSemanticEvidence? visual)
    {
        if (!IsHash(sourceSha256))
        {
            throw new ArgumentException("Invalid source hash.", nameof(sourceSha256));
        }
        ValidateAudio(sourceSha256, audio);
        var speech = GetSpeechSuggestion(audio);
        var other = audio is null
            ? ImmutableArray<string>.Empty
            : BackgroundLabels.Where(l => audio.Labels.Any(tag => Normalize(tag) == l)).ToImmutableArray();
        var seeds = visual is null
            ? ImmutableArray<SemanticPersonSeed>.Empty
            : SelectSeeds(sourceSha256, visual);
        return new(GenericSpeech, speech is null ? [] : [speech], other, seeds);
    }

    public static SemanticTargetDescription DescribeSelectedTarget(SemanticPersonSeed seed,
        SemanticTargetCaption? crop, AudioSemanticEvidence? audio)
    {
        ArgumentNullException.ThrowIfNull(seed);
        seed.Source.Validate();
        seed.Origin.Validate();
        if (!IsHash(seed.FrameSha256) || seed.SourcePts < seed.Source.OriginPts ||
            (Int128)seed.SourcePts - seed.Source.OriginPts >= seed.Source.DurationPts ||
            seed.FrameWidth <= 0 || seed.FrameHeight <= 0 ||
            !ValidBox(seed.Left, seed.Top, seed.Right, seed.Bottom, 1, 1) ||
            seed.Label is not ("man" or "woman" or "person"))
        {
            throw new ArgumentException("Invalid visual proposal.", nameof(seed));
        }
        ValidateAudio(seed.Source.Sha256, audio);
        if (crop is not null)
        {
            crop.Origin.Validate();
            if (crop.Seed != seed || !IsHash(crop.CropSha256) || !ValidCaption(crop.Caption))
            {
                throw new ArgumentException("Selected target caption does not match its exact crop.", nameof(crop));
            }
        }

        var suggestion = GetSpeechSuggestion(audio);
        string description = GenericSpeech;
        bool audioAligned = audio?.SourceRange is VisualInterval range &&
            new VisualInterval(seed.Source.OriginPts, seed.Source.OriginPts + seed.Source.DurationPts).Contains(range) &&
            range.Start <= seed.SourcePts && seed.SourcePts < range.End;
        if (audioAligned && suggestion is not null &&
            (suggestion == "person speaking" || seed.Label == "person" || suggestion.StartsWith(seed.Label + " ", StringComparison.Ordinal)))
        {
            string label = seed.Label;
            description = label + " speaking";
            if (crop is not null)
            {
                string? appearance = GetAppearance(crop.Caption);
                if (appearance is not null)
                {
                    description = label + " in a " + appearance + " speaking";
                }
            }
        }
        return new(seed, description, audio?.Origin, crop?.Origin)
        {
            CropSha256 = crop?.CropSha256,
            AudioSourceRange = audio?.SourceRange,
            AudioInputSha256 = audio?.AudioInputSha256
        };
    }

    /// <summary>Revalidates a persisted automatic suggestion before handing it to a model.</summary>
    public static bool IsSupportedTargetDescription(SemanticTargetDescription suggestion)
    {
        ArgumentNullException.ThrowIfNull(suggestion);
        try
        {
            _ = DescribeSelectedTarget(suggestion.Seed, null, null);
            suggestion.AudioOrigin?.Validate();
            suggestion.CropCaptionOrigin?.Validate();
        }
        catch (ArgumentException)
        {
            return false;
        }
        if ((suggestion.CropCaptionOrigin is not null) != IsHash(suggestion.CropSha256))
        {
            return false;
        }
        string label = suggestion.Seed.Label;
        if (suggestion.Description == GenericSpeech || suggestion.Description == label + " speaking")
        {
            return true;
        }
        return suggestion.CropCaptionOrigin is not null && Clothing.Any(garment => Colors.Any(color =>
            suggestion.Description == label + " in a " + color + " " + garment + " speaking"));
    }
    private static string? GetSpeechSuggestion(AudioSemanticEvidence? audio)
    {
        if (audio is null || !audio.Labels.Any(l => Normalize(l) == "speech"))
        {
            return null;
        }
        string words = " " + Normalize(audio.Caption) + " ";
        if (words.Contains(" others ", StringComparison.Ordinal) ||
            words.Contains(" people ", StringComparison.Ordinal) ||
            words.Contains(" conversation ", StringComparison.Ordinal) ||
            words.Contains(" speakers ", StringComparison.Ordinal) ||
            words.Contains(" voices ", StringComparison.Ordinal))
        {
            return null;
        }
        // A small allowlist deliberately does not execute arbitrary caption text or infer an identity.
        var matches = SpeechPhrases.Where(p =>
        {
            string label = p[..p.IndexOf(' ')];
            return words.Contains(" " + p + " ", StringComparison.Ordinal) ||
                words.Contains(" " + label + " is speaking ", StringComparison.Ordinal) ||
                words.Contains(" " + label + " is giving a speech ", StringComparison.Ordinal) ||
                words.Contains(" " + label + " talking ", StringComparison.Ordinal) ||
                words.Contains(" " + label + " is talking ", StringComparison.Ordinal);
        }).ToArray();
        return matches.Length == 1 ? matches[0] : null;
    }

    private static string? GetAppearance(string caption)
    {
        string words = " " + Normalize(caption) + " ";
        foreach (string garment in Clothing)
        {
            foreach (string phrase in Colors.Select(color => color + " " + garment))
            {
                if (words.Contains(" " + phrase + " ", StringComparison.Ordinal))
                {
                    return phrase;
                }
            }
        }
        return null;
    }

    private static ImmutableArray<SemanticPersonSeed> SelectSeeds(string sourceSha256, VisualSemanticEvidence visual)
    {
        ArgumentNullException.ThrowIfNull(visual.Source);
        visual.Source.Validate();
        visual.Origin.Validate();
        if (!string.Equals(sourceSha256, visual.Source.Sha256, StringComparison.OrdinalIgnoreCase) ||
            !IsHash(visual.FrameSha256) || visual.SourcePts < visual.Source.OriginPts ||
            (Int128)visual.SourcePts - visual.Source.OriginPts >= visual.Source.DurationPts ||
            visual.FrameWidth <= 0 || visual.FrameHeight <= 0 || visual.Detections.IsDefault ||
            visual.Detections.Length > 128)
        {
            throw new ArgumentException("Invalid or mismatched frame evidence.", nameof(visual));
        }

        var candidates = new List<SemanticPersonSeed>();
        var faces = new List<SemanticDetection>();
        foreach (var box in visual.Detections)
        {
            if (box is null || string.IsNullOrWhiteSpace(box.Label) || box.Label.Length > 128 ||
                !ValidBox(box.Left, box.Top, box.Right, box.Bottom, visual.FrameWidth, visual.FrameHeight))
            {
                throw new ArgumentException("Invalid detector output.", nameof(visual));
            }
            string label = Normalize(box.Label);
            if (label is "human face" or "face")
            {
                if (!faces.Any(f => DetectionIoU(f, box) >= .75))
                {
                    faces.Add(box);
                }
                continue;
            }
            if (!PersonLabels.Contains(label, StringComparer.Ordinal))
            {
                continue;
            }
            if (label == "human")
            {
                label = "person";
            }
            candidates.Add(new(visual.Source, visual.SourcePts, visual.FrameSha256, label,
                box.Left / visual.FrameWidth, box.Top / visual.FrameHeight,
                box.Right / visual.FrameWidth, box.Bottom / visual.FrameHeight, visual.Origin)
            { FrameWidth = visual.FrameWidth, FrameHeight = visual.FrameHeight });
        }

        // A detector may label the entire crowd "man". Do not use such a box for a single target.
        // This is conservative: foreground boxes containing several nearby faces also abstain.
        candidates.RemoveAll(candidate => faces.Count(face =>
        {
            double x = (face.Left + face.Right) / (2d * visual.FrameWidth);
            double y = (face.Top + face.Bottom) / (2d * visual.FrameHeight);
            return candidate.Left <= x && x <= candidate.Right && candidate.Top <= y && y <= candidate.Bottom;
        }) > 1);

        var seeds = new List<SemanticPersonSeed>();
        foreach (var candidate in candidates.OrderByDescending(s => s.Label != "person").ThenByDescending(Area)
            .ThenBy(s => s.Left).ThenBy(s => s.Top).ThenBy(s => s.Right).ThenBy(s => s.Bottom)
            .ThenBy(s => s.Label, StringComparer.Ordinal))
        {
            int duplicate = seeds.FindIndex(s => IoU(s, candidate) >= .85);
            if (duplicate < 0)
            {
                seeds.Add(candidate);
            }
            else if (seeds[duplicate].Label != candidate.Label && candidate.Label != "person")
            {
                seeds[duplicate] = seeds[duplicate] with { Label = "person" };
            }
        }
        return seeds.OrderBy(s => s.Left).ThenBy(s => s.Top).ThenBy(s => s.Right).ThenBy(s => s.Bottom)
            .ToImmutableArray();
    }

    private static double DetectionIoU(SemanticDetection a, SemanticDetection b)
    {
        double intersection = Math.Max(0, Math.Min(a.Right, b.Right) - Math.Max(a.Left, b.Left)) *
            Math.Max(0, Math.Min(a.Bottom, b.Bottom) - Math.Max(a.Top, b.Top));
        double areaA = (a.Right - a.Left) * (a.Bottom - a.Top);
        double areaB = (b.Right - b.Left) * (b.Bottom - b.Top);
        return intersection / (areaA + areaB - intersection);
    }
    private static bool ValidBox(double l, double t, double r, double b, double width, double height) =>
        double.IsFinite(l) && double.IsFinite(t) && double.IsFinite(r) && double.IsFinite(b) &&
        l >= 0 && t >= 0 && r > l && b > t && r <= width && b <= height;

    private static double Area(SemanticPersonSeed box) => (box.Right - box.Left) * (box.Bottom - box.Top);

    private static double IoU(SemanticPersonSeed a, SemanticPersonSeed b)
    {
        double intersection = Math.Max(0, Math.Min(a.Right, b.Right) - Math.Max(a.Left, b.Left)) *
            Math.Max(0, Math.Min(a.Bottom, b.Bottom) - Math.Max(a.Top, b.Top));
        return intersection / (Area(a) + Area(b) - intersection);
    }

    private static void ValidateAudio(string sourceHash, AudioSemanticEvidence? audio)
    {
        if (audio is null)
        {
            return;
        }
        audio.Origin.Validate();
        if (!string.Equals(sourceHash, audio.SourceSha256, StringComparison.OrdinalIgnoreCase) ||
            !ValidCaption(audio.Caption) || audio.Labels.IsDefault || audio.Labels.Length > 64 ||
            (audio.SourceRange.HasValue != (audio.AudioInputSha256 is not null)) ||
            (audio.SourceRange is VisualInterval range && (range.Start >= range.End || !IsHash(audio.AudioInputSha256))) ||
            audio.Labels.Any(l => string.IsNullOrWhiteSpace(l) || l.Length > 128))
        {
            throw new ArgumentException("Invalid or mismatched audio evidence.", nameof(audio));
        }
    }

    internal static bool IsHash(string? value) => value is { Length: 64 } && value.All(char.IsAsciiHexDigit);
    private static bool ValidCaption(string? value) => value is not null && value.Length > 0 && value.Length <= 4096;
    private static string Normalize(string value) =>
        string.Join(' ', new string(value.ToLowerInvariant().Select(c => char.IsAsciiLetterOrDigit(c) ? c : ' ')
            .ToArray()).Split(' ', StringSplitOptions.RemoveEmptyEntries));
}
