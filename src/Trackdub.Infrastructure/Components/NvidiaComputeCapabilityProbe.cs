using System.Diagnostics;
using System.Globalization;
namespace Trackdub.Infrastructure.Components;

public interface INvidiaComputeCapabilityProbe
{
    /// <summary>Distinct NVIDIA SM versions (e.g. 86, 121) sorted descending; empty when none can be detected.</summary>
    IReadOnlyList<int> DetectSmVersions();
}
public sealed class NvidiaComputeCapabilityProbe(
    Func<string?>? runner = null,
    Func<string, string?>? getEnvironmentVariable = null) : INvidiaComputeCapabilityProbe
{
    public const string OverrideEnvironmentVariable = "TRACKDUB_NVIDIA_SM";
    private readonly Func<string?> _runner = runner ?? RunNvidiaSmi;
    private readonly Func<string, string?> _getEnv = getEnvironmentVariable ?? Environment.GetEnvironmentVariable;
    public IReadOnlyList<int> DetectSmVersions()
    {
        string? overrideValue = _getEnv(OverrideEnvironmentVariable);
        if (!string.IsNullOrWhiteSpace(overrideValue))
        {
            return Parse(overrideValue.Replace(',', '\n'), allowBareInteger: true);
        }
        string? output;
        try
        {
            output = _runner();
        }
        catch (Exception ex) when (ex is InvalidOperationException or System.ComponentModel.Win32Exception or IOException)
        {
            return [];
        }
        return string.IsNullOrWhiteSpace(output) ? [] : Parse(output, allowBareInteger: false);
    }
    internal static IReadOnlyList<int> Parse(string text, bool allowBareInteger)
    {
        var result = new SortedSet<int>(Comparer<int>.Create(static (a, b) => b.CompareTo(a)));
        result.UnionWith(text
            .Split(['\r', '\n'], StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
            .Select(raw => TryParseSm(raw, allowBareInteger, out int sm) ? sm : 0)
            .Where(static sm => sm > 0));
        return [.. result];
    }
    private static bool TryParseSm(string value, bool allowBareInteger, out int sm)
    {
        sm = 0;
        string[] parts = value.Split('.');
        if (parts.Length == 2
            && int.TryParse(parts[0], NumberStyles.None, CultureInfo.InvariantCulture, out int major)
            && int.TryParse(parts[1], NumberStyles.None, CultureInfo.InvariantCulture, out int minor)
            && major > 0 && parts[1].Length == 1)
        {
            sm = (major * 10) + minor;
            return true;
        }
        return allowBareInteger
            && parts.Length == 1
            && int.TryParse(value, NumberStyles.None, CultureInfo.InvariantCulture, out sm)
            && sm > 0;
    }
    /// <summary>
    /// The longest the probe waits for nvidia-smi, including reading its output. Inventory and
    /// downloads call the probe synchronously, so a stalled driver query must not block them.
    /// </summary>
    internal static readonly TimeSpan ProbeTimeout = TimeSpan.FromSeconds(10);

    private static string? RunNvidiaSmi()
    {
        var startInfo = new ProcessStartInfo("nvidia-smi", "--query-gpu=compute_cap --format=csv,noheader")
        {
            RedirectStandardOutput = true,
            RedirectStandardError = false,
            UseShellExecute = false,
            CreateNoWindow = true,
        };
        using Process? process = Process.Start(startInfo);
        if (process is null)
        {
            return null;
        }

        return ReadWithDeadline(process, process.StandardOutput.ReadToEndAsync(), ProbeTimeout);
    }

    /// <summary>
    /// Waits for <paramref name="process"/> to exit and <paramref name="output"/> to finish within
    /// <paramref name="timeout"/>. On timeout the process tree is killed and null is returned, so a
    /// child that never closes stdout cannot block the caller. Returns null on a non-zero exit code.
    /// </summary>
    internal static string? ReadWithDeadline(Process process, Task<string> output, TimeSpan timeout)
    {
        var deadline = Stopwatch.StartNew();
        bool exited = process.WaitForExit(timeout);
        TimeSpan remaining = timeout - deadline.Elapsed;
        bool read;
        try
        {
            read = exited && output.Wait(remaining > TimeSpan.Zero ? remaining : TimeSpan.Zero);
        }
        catch (AggregateException)
        {
            // Reading stdout failed (for example the pipe broke); treat it as no output.
            return null;
        }
        if (!exited || !read)
        {
            try
            {
                process.Kill(entireProcessTree: true);
            }
            catch (Exception ex) when (ex is InvalidOperationException or System.ComponentModel.Win32Exception)
            {
                // Already exited, or the tree could not be signalled; the probe still gives up.
            }

            return null;
        }

        return process.ExitCode == 0 ? output.Result : null;
    }
}
