using System.Collections.Immutable;
using System.Security.Cryptography;
using System.Text.Json;
using Trackdub.Domain.SemanticPrompts;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Application.SemanticPrompts;

/// <summary>Converts one item of model output to bounded, source-bound semantic evidence.
/// Inputs are data, never instructions. The caller must supply a verified source/frame/crop
/// identity and actual model revision; this adapter does not invoke a model.</summary>
public static class SemanticCaptionAdapters
{
    private const int MaxJsonBytes = 256 * 1024;

    public static AudioSemanticEvidence ParseCoNeTTE(ReadOnlyMemory<byte> json, string sourceSha256,
        string modelId, string modelRevision, VisualInterval? audioSourceRange = null, string? audioInputSha256 = null)
    {
        using var document = Parse(json);
        var root = document.RootElement;
        var captions = Property(root, "cands");
        RequireArray(captions, 1);
        string caption = Text(captions[0], 4096);
        ImmutableArray<string> tags = [];
        if (root.TryGetProperty("tags", out var batchTags))
        {
            RequireArray(batchTags, 1);
            var values = batchTags[0];
            RequireBoundedArray(values, 64);
            tags = values.EnumerateArray().Select(t => Text(t, 128)).ToImmutableArray();
        }
        var evidence = new AudioSemanticEvidence(sourceSha256, caption, tags, Origin(json, modelId, modelRevision))
        { SourceRange = audioSourceRange, AudioInputSha256 = audioInputSha256 };
        _ = SemanticPromptPlanner.Plan(sourceSha256, evidence, null);
        return evidence;
    }

    public static VisualSemanticEvidence ParseFlorenceObjects(ReadOnlyMemory<byte> json, VisualSourceKey source,
        long sourcePts, string frameSha256, int frameWidth, int frameHeight, string modelId, string modelRevision)
    {
        using var document = Parse(json);
        var objects = Property(document.RootElement, "<OD>");
        var boxes = Property(objects, "bboxes");
        var labels = Property(objects, "labels");
        RequireBoundedArray(boxes, 128);
        RequireArray(labels, boxes.GetArrayLength());
        var detections = ImmutableArray.CreateBuilder<SemanticDetection>(boxes.GetArrayLength());
        for (int i = 0; i < boxes.GetArrayLength(); i++)
        {
            var box = boxes[i];
            RequireArray(box, 4);
            detections.Add(new(Text(labels[i], 128), Number(box[0]), Number(box[1]), Number(box[2]), Number(box[3])));
        }
        var evidence = new VisualSemanticEvidence(source, sourcePts, frameSha256, frameWidth, frameHeight,
            detections.MoveToImmutable(), Origin(json, modelId, modelRevision));
        _ = SemanticPromptPlanner.Plan(source.Sha256, null, evidence);
        return evidence;
    }

    /// <summary>Only pass a caption actually produced from the selected seed crop, never from the full frame.</summary>
    public static SemanticTargetCaption ParseFlorenceTargetCaption(ReadOnlyMemory<byte> json, SemanticPersonSeed seed,
        string cropSha256, string modelId, string modelRevision)
    {
        using var document = Parse(json);
        var evidence = new SemanticTargetCaption(seed, cropSha256,
            Text(Property(document.RootElement, "<MORE_DETAILED_CAPTION>"), 4096),
            Origin(json, modelId, modelRevision));
        _ = SemanticPromptPlanner.DescribeSelectedTarget(seed, evidence, null);
        return evidence;
    }

    private static JsonDocument Parse(ReadOnlyMemory<byte> json)
    {
        if (json.IsEmpty || json.Length > MaxJsonBytes)
        {
            throw new InvalidDataException("Semantic model output is empty or exceeds the byte limit.");
        }
        try
        {
            return JsonDocument.Parse(json, new JsonDocumentOptions { MaxDepth = 16 });
        }
        catch (JsonException ex)
        {
            throw new InvalidDataException("Semantic model output is not valid JSON.", ex);
        }
    }

    private static SemanticEvidenceOrigin Origin(ReadOnlyMemory<byte> json, string modelId, string modelRevision) =>
        new(modelId, modelRevision, Convert.ToHexString(SHA256.HashData(json.Span)));

    private static JsonElement Property(JsonElement parent, string name) =>
        parent.ValueKind == JsonValueKind.Object && parent.TryGetProperty(name, out var value)
            ? value : throw new InvalidDataException($"Missing semantic output field {name}.");

    private static void RequireArray(JsonElement value, int length)
    {
        if (value.ValueKind != JsonValueKind.Array || value.GetArrayLength() != length)
        {
            throw new InvalidDataException("Semantic output has an unexpected array shape.");
        }
    }

    private static void RequireBoundedArray(JsonElement value, int max)
    {
        if (value.ValueKind != JsonValueKind.Array || value.GetArrayLength() > max)
        {
            throw new InvalidDataException("Semantic output exceeds the array limit or has an unexpected shape.");
        }
    }

    private static string Text(JsonElement value, int max) =>
        value.ValueKind == JsonValueKind.String && value.GetString() is string text && text.Length <= max
            ? text : throw new InvalidDataException("Semantic output contains an invalid string.");

    private static double Number(JsonElement value) =>
        value.ValueKind == JsonValueKind.Number && value.TryGetDouble(out double number) && double.IsFinite(number)
            ? number : throw new InvalidDataException("Semantic output contains an invalid coordinate.");
}
