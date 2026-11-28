namespace Trackdub.Benchmarks.Micro;

internal static class WorkerStartupProbeSummary
{
    public static void Print(IReadOnlyList<ProbeTarget> targets, IReadOnlyList<ProbeRow> rows)
    {
        foreach (ProbeTarget target in targets)
        {
            ProbeRow[] targetRows = rows.Where(row => row.Target == target.Name).ToArray();
            ProbeStats hello = Summarize(targetRows.Select(row => row.HelloMs));
            ProbeStats warm = Summarize(targetRows.Select(row => row.WarmMs));
            ProbeStats firstTts = Summarize(targetRows.Select(row => row.FirstTtsMs));
            ProbeStats secondTts = Summarize(targetRows.Select(row => row.SecondTtsMs));
            ProbeStats shutdown = Summarize(targetRows.Select(row => row.ShutdownMs));
            Console.WriteLine(FormattableString.Invariant(
                $"summary {target.Name}: helloMedian={hello.Median:0.000} ms, helloP90={hello.P90:0.000} ms, warmMedian={warm.Median:0.000} ms, firstTtsMedian={firstTts.Median:0.000} ms, secondTtsMedian={secondTts.Median:0.000} ms, shutdownMedian={shutdown.Median:0.000} ms"));
        }
    }

    private static ProbeStats Summarize(IEnumerable<double> values)
    {
        double[] ordered = values.Where(value => !double.IsNaN(value)).OrderBy(static value => value).ToArray();
        if (ordered.Length == 0)
        {
            return new ProbeStats(double.NaN, double.NaN);
        }

        double medianPosition = (ordered.Length - 1) * 0.5;
        int medianLower = (int)Math.Floor(medianPosition);
        int medianUpper = (int)Math.Ceiling(medianPosition);
        double median = ordered[medianLower] + ((ordered[medianUpper] - ordered[medianLower]) * (medianPosition - medianLower));

        double p90Position = (ordered.Length - 1) * 0.9;
        int p90Lower = (int)Math.Floor(p90Position);
        int p90Upper = (int)Math.Ceiling(p90Position);
        double p90 = ordered[p90Lower] + ((ordered[p90Upper] - ordered[p90Lower]) * (p90Position - p90Lower));
        return new ProbeStats(median, p90);
    }

    private sealed record ProbeStats(double Median, double P90);
}
