using System.Globalization;
using Trackdub.Contracts.Diagnostics;

namespace Trackdub.Inference.Onnx.Madlad;

internal sealed record MadladSegmentTiming(
    int Index,
    int SourceChars,
    int TargetChars,
    int Sentences,
    double Milliseconds,
    bool LooksTruncated);

internal static class MadladSegmentDiagnostics
{
    internal const string LogEnvironmentVariable = TrackdubEnvironmentVariables.MadladSegmentLog;

    // Spanish and similar targets come out at about the source length; far shorter output on a long
    // segment means MADLAD stopped early and dropped sentences. CJK, Korean and Thai targets are naturally much shorter.
    private const double MinLengthRatio = 0.5;
    private const int MinSourceChars = 40;

    internal static MadladSegmentTiming Measure(
        int index,
        string source,
        string target,
        string targetLanguageTag,
        TimeSpan elapsed) =>
        new(
            index,
            source.Length,
            target.Length,
            MadladSentenceSplitter.Split(source).Count,
            elapsed.TotalMilliseconds,
            LooksTruncated(source, target, targetLanguageTag));

    internal static bool LooksTruncated(string source, string target, string targetLanguageTag) =>
        !MadladSentenceSplitter.IsCompactTarget(targetLanguageTag)
        && source.Length >= MinSourceChars
        && !string.IsNullOrWhiteSpace(target)
        && target.Length < source.Length * MinLengthRatio;

    internal static string Format(MadladSegmentTiming timing) =>
        string.Create(CultureInfo.InvariantCulture,
            $"madlad-segment index={timing.Index} src_chars={timing.SourceChars} tgt_chars={timing.TargetChars} " +
            $"sentences={timing.Sentences} ms={timing.Milliseconds:F0} truncated={timing.LooksTruncated}");

    internal static void LogIfEnabled(MadladSegmentTiming timing)
    {
        if (Environment.GetEnvironmentVariable(LogEnvironmentVariable) is "1" or "true")
        {
            Console.Error.WriteLine(Format(timing));
        }
    }
}
