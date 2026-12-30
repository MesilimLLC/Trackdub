using Trackdub.Contracts.Pipeline;

namespace Trackdub.Application.Transcripts;

internal static class SpeechRegionTimelineComparer
{
    private const double DefaultToleranceSeconds = 0.01d;

    public static bool AreEquivalent(
        IReadOnlyList<SpeechRegion> left,
        IReadOnlyList<SpeechRegion> right,
        double toleranceSeconds = DefaultToleranceSeconds)
    {
        if (left.Count != right.Count)
        {
            return false;
        }

        if (left.Any(static region => region is null) || right.Any(static region => region is null))
        {
            return false;
        }

        SpeechRegion[] orderedLeft = left.OrderBy(static region => region.Index).ToArray();
        SpeechRegion[] orderedRight = right.OrderBy(static region => region.Index).ToArray();
        for (int index = 0; index < orderedLeft.Length; index++)
        {
            SpeechRegion a = orderedLeft[index];
            SpeechRegion b = orderedRight[index];
            if (a.Index != b.Index)
            {
                return false;
            }

            if (Math.Abs(a.StartSeconds - b.StartSeconds) > toleranceSeconds ||
                Math.Abs(a.EndSeconds - b.EndSeconds) > toleranceSeconds)
            {
                return false;
            }
        }

        return true;
    }
}
