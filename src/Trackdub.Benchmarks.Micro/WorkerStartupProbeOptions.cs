using System.Globalization;

namespace Trackdub.Benchmarks.Micro;

internal enum ProbeMode
{
    Hello,
    EchoTts,
    KokoroTts,
}

internal sealed record ProbeOptions
{
    public const string Usage = "Usage: worker-startup-probe <hello|echo-tts|kokoro-tts> <iterations> <warmups> <name=path> [name=path...]";

    public required IReadOnlyList<ProbeTarget> Targets { get; init; }

    public required int Iterations { get; init; }

    public required int Warmups { get; init; }

    public required ProbeMode Mode { get; init; }

    public bool IncludeTts => Mode != ProbeMode.Hello;

    public bool RealKokoro => Mode == ProbeMode.KokoroTts;

    public static ProbeOptions Parse(string[] args)
    {
        if (args.Length < 4)
        {
            throw new ArgumentException("The startup probe requires a mode, iteration counts, and at least one worker.");
        }

        ProbeMode mode = ParseMode(args[0]);
        int iterations = int.Parse(args[1], NumberStyles.None, CultureInfo.InvariantCulture);
        int warmups = int.Parse(args[2], NumberStyles.None, CultureInfo.InvariantCulture);
        if (iterations < 1 || warmups < 0)
        {
            throw new ArgumentException("Iterations must be positive and warmups must be non-negative.");
        }

        ProbeTarget[] targets = args.Skip(3).Select(ParseTarget).ToArray();
        ThrowIfDuplicateNames(targets);
        return new ProbeOptions { Targets = targets, Iterations = iterations, Warmups = warmups, Mode = mode };
    }

    private static ProbeMode ParseMode(string value) => value.ToLowerInvariant() switch
    {
        "hello" => ProbeMode.Hello,
        "echo-tts" => ProbeMode.EchoTts,
        "kokoro-tts" => ProbeMode.KokoroTts,
        _ => throw new ArgumentException($"Unknown startup probe mode '{value}'."),
    };

    private static void ThrowIfDuplicateNames(ProbeTarget[] targets)
    {
        IGrouping<string, ProbeTarget>? duplicate = targets
            .GroupBy(static target => target.Name, StringComparer.Ordinal)
            .FirstOrDefault(static group => group.Count() > 1);
        if (duplicate is not null)
        {
            throw new ArgumentException($"Worker target name '{duplicate.Key}' is used more than once.");
        }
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
