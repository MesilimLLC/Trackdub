namespace Trackdub.Benchmarks;

public sealed record QualityEvalOptions(
    string ManifestPath,
    string ResultsPath,
    string EvidencePath,
    bool ShowHelp)
{
    public const string Usage =
        "quality-eval --manifest <path> [--results <path>] [--evidence <path>]";

    public static bool TryParse(
        IReadOnlyList<string> args,
        TextWriter errorWriter,
        out QualityEvalOptions options)
    {
        string? manifestPath = null;
        string resultsPath = Path.Join(Environment.CurrentDirectory, "quality-eval-results.jsonl");
        string evidencePath = Path.Join(Environment.CurrentDirectory, "quality-eval-evidence.json");
        bool showHelp = false;

        for (int index = 0; index < args.Count; index++)
        {
            switch (args[index])
            {
                case "--help":
                case "-h":
                case "/?":
                    showHelp = true;
                    break;

                case "--manifest":
                    if (!TryReadValue(args, ref index, "--manifest", errorWriter, out manifestPath))
                    {
                        options = DefaultWithHelp();
                        return false;
                    }

                    break;

                case "--results":
                    if (!TryReadValue(args, ref index, "--results", errorWriter, out resultsPath))
                    {
                        options = DefaultWithHelp();
                        return false;
                    }

                    break;

                case "--evidence":
                    if (!TryReadValue(args, ref index, "--evidence", errorWriter, out evidencePath))
                    {
                        options = DefaultWithHelp();
                        return false;
                    }

                    break;

                default:
                    errorWriter.WriteLine($"Unknown quality-eval argument '{args[index]}'.");
                    options = DefaultWithHelp();
                    return false;
            }
        }

        if (showHelp)
        {
            options = new QualityEvalOptions(string.Empty, resultsPath, evidencePath, ShowHelp: true);
            return true;
        }

        if (string.IsNullOrWhiteSpace(manifestPath))
        {
            errorWriter.WriteLine("Missing required argument --manifest <path>.");
            options = DefaultWithHelp();
            return false;
        }

        options = new QualityEvalOptions(
            Path.GetFullPath(manifestPath),
            Path.GetFullPath(resultsPath),
            Path.GetFullPath(evidencePath),
            ShowHelp: false);
        return true;
    }

    private static QualityEvalOptions DefaultWithHelp() =>
        new(
            string.Empty,
            Path.Join(Environment.CurrentDirectory, "quality-eval-results.jsonl"),
            Path.Join(Environment.CurrentDirectory, "quality-eval-evidence.json"),
            ShowHelp: true);

    private static bool TryReadValue(
        IReadOnlyList<string> args,
        ref int index,
        string optionName,
        TextWriter errorWriter,
        out string value)
    {
        if (index + 1 >= args.Count)
        {
            errorWriter.WriteLine($"Missing value for {optionName}.");
            value = string.Empty;
            return false;
        }

        value = args[++index];
        return true;
    }
}
