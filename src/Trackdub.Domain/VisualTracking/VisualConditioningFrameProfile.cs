using System.Buffers.Binary;

namespace Trackdub.Domain.VisualTracking;

/// <summary>Canonical model-facing frame recipe. A shared track does not imply interchangeable tensors.</summary>
public sealed record VisualConditioningFrameProfile
{
    public const string MouthRecipe = "mouth-gray-u8-96-25fps-v1";
    public const string SamTvRecipe = "sam-tv-black-target-rgb-chw-f32-336-4fps-v1";
    public const long MaxStagedBytes = 256L * 1024 * 1024;

    private VisualConditioningFrameProfile(string recipe, int rate, int bytes)
    {
        Recipe = recipe;
        Rate = rate;
        Bytes = bytes;
    }

    public string Recipe { get; }
    public int Rate { get; }
    public int Bytes { get; }

    public static VisualConditioningFrameProfile ForKind(VisualConditioningKind kind) => kind switch
    {
        VisualConditioningKind.MouthFrames => new(MouthRecipe, 25, 96 * 96),
        VisualConditioningKind.SegmentationMasks => new(SamTvRecipe, 4, 3 * 336 * 336 * sizeof(float)),
        _ => throw new NotSupportedException("Not a visual frame-conditioning kind.")
    };

    public void ValidateBytes(ReadOnlySpan<byte> bytes)
    {
        if (bytes.Length != Bytes)
            throw new InvalidDataException("Conditioning frame byte count is invalid.");
        if (Recipe != SamTvRecipe) return;
        if (bytes.Length % sizeof(float) != 0)
            throw new InvalidDataException("Conditioning frame byte count is invalid.");
        for (int offset = 0; offset < bytes.Length; offset += sizeof(float))
        {
            float value = BinaryPrimitives.ReadSingleLittleEndian(bytes.Slice(offset, sizeof(float)));
            if (!float.IsFinite(value) || value is < -1f or > 1f)
                throw new InvalidDataException("SAM-Audio TV pixels must be finite normalized CHW float32.");
        }
    }
}
