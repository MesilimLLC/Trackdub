using System.Globalization;

namespace Trackdub.Benchmarks.Micro;

internal sealed record ProbeOptions(
    IReadOnlyList<ProbeTarget> Targets,
    int Iterations,
    int Warmups,
    bool IncludeTts)
{
    public const string Usage = "Usage: worker-startup-probe <hello|echo-tts> <iterations> <warmups> <name=path> [name=path...]";

    public static ProbeOptions Parse(string[] args)
    {
        if (args.Length < 4)
        {
            throw new ArgumentException("The startup probe requires a mode, iteration counts, and at least one worker.");
        }

        bool echoTts = string.Equals(args[0], "echo-tts", StringComparison.OrdinalIgnoreCase);
        if (!echoTts && !string.Equals(args[0], "hello", StringComparison.OrdinalIgnoreCase))
        {
            throw new ArgumentException($"Unknown startup probe mode '{args[0]}'.");
        }

        int iterations = int.Parse(args[1], NumberStyles.None, CultureInfo.InvariantCulture);
        int warmups = int.Parse(args[2], NumberStyles.None, CultureInfo.InvariantCulture);
        if (iterations < 1 || warmups < 0)
        {
            throw new ArgumentException("Iterations must be positive and warmups must be non-negative.");
        }

        ProbeTarget[] targets = args.Skip(3).Select(ParseTarget).ToArray();
        IGrouping<string, ProbeTarget>? duplicate = targets
            .GroupBy(static target => target.Name, StringComparer.Ordinal)
            .FirstOrDefault(static group => group.Count() > 1);
        if (duplicate is not null)
        {
            throw new ArgumentException($"Worker target name '{duplicate.Key}' is used more than once.");
        }

        return new ProbeOptions(targets, iterations, warmups, echoTts);
    }

    private static ProbeTarget ParseTarget(string specification)
    {
        int separator = specification.IndexOf('=', StringComparison.Ordinal);
        if (separator <= 0 || separator == specification.Length - 1)
        {
            throw new ArgumentException($"Worker specification '{specification}' must use name=path.");
        }

        return new ProbeTarget(specification[..separator], specification[(separator + 1)..]);
    }
}
