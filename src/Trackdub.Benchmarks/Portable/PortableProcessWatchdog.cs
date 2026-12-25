using System.Text.Json;

namespace Trackdub.Benchmarks.Portable;

/// <summary>
/// Hard process-level watchdog for portable CLI benchmark commands.
/// Native C++ ORT <c>InferenceSession.Run()</c> calls cannot be interrupted by a managed
/// <see cref="CancellationToken"/>; if execution remains blocked past
/// <c>timeoutSeconds + graceSeconds</c>, this writes a valid failure report (if none was
/// written yet) and terminates the process with exit code <c>124</c>.
/// </summary>
internal sealed class PortableProcessWatchdog : IDisposable
{
    public const int DefaultGraceSeconds = 15;
    public const int ExitCodeTimedOut = 124;

    private readonly Timer? timer;
    private readonly Action onExpire;
    private int fired;
    private int disposed;

    private PortableProcessWatchdog(TimeSpan deadline, Action onExpire)
    {
        this.onExpire = onExpire;
        timer = new Timer(OnTimer, null, deadline, Timeout.InfiniteTimeSpan);
    }

    public static IDisposable Start(
        bool enabled,
        int timeoutSeconds,
        string reportPath,
        string mode,
        string stage,
        string modelAlias,
        string? variant,
        string requestedProvider,
        int graceSeconds = DefaultGraceSeconds)
    {
        if (!enabled)
        {
            return NullDisposable.Instance;
        }

        int safeTimeout = Math.Max(1, timeoutSeconds);
        int safeGrace = Math.Max(1, graceSeconds);
        var deadline = TimeSpan.FromSeconds(safeTimeout + safeGrace);

        return new PortableProcessWatchdog(deadline, () =>
        {
            string reason =
                $"Benchmark hard-killed after {safeTimeout}s (+{safeGrace}s grace) due to unresponsive native execution.";
            try
            {
                if (!string.IsNullOrWhiteSpace(reportPath) && !File.Exists(reportPath))
                {
                    string? parent = Path.GetDirectoryName(reportPath);
                    if (!string.IsNullOrWhiteSpace(parent))
                    {
                        Directory.CreateDirectory(parent);
                    }

                    var report = new PortableBenchmarkReport
                    {
                        ReportId = Guid.NewGuid(),
                        TimestampUtc = DateTimeOffset.UtcNow,
                        KitVersion = typeof(PortableProcessWatchdog).Assembly.GetName().Version?.ToString() ?? "unknown",
                        Mode = mode,
                        Outcome = PortableBenchmarkOutcomes.Failed,
                        FailureReason = reason,
                        Caveats = ["Hard-killed by process watchdog after native inference failed to respond to cooperative cancellation."],
                        ModelIdentity = new PortableModelIdentity
                        {
                            Stage = stage,
                            Family = "unknown",
                            ModelId = modelAlias,
                            ModelAlias = modelAlias,
                            Revision = "unknown",
                            Variant = variant ?? "default",
                            Format = "unknown",
                            ProvenanceUrl = string.Empty,
                            License = "unknown",
                            CommercialAllowed = false,
                            RedistributionAllowed = false,
                        },
                        HardwareRuntime = new PortableHardwareRuntime
                        {
                            CpuModel = "unknown",
                            LogicalProcessors = Environment.ProcessorCount,
                            TotalSystemRamMb = 0,
                            OsDescription = System.Runtime.InteropServices.RuntimeInformation.OSDescription,
                            OsPlatform = OperatingSystem.IsWindows() ? "windows" : OperatingSystem.IsMacOS() ? "macos" : "linux",
                            Architecture = System.Runtime.InteropServices.RuntimeInformation.ProcessArchitecture.ToString().ToLowerInvariant(),
                            DotNetVersion = Environment.Version.ToString(),
                            RequestedProvider = requestedProvider,
                            ActualProvider = "none",
                            FallbackOccurred = false,
                        },
                        FixtureIdentity = new PortableFixtureIdentity
                        {
                            FixtureId = "unknown",
                            FileName = string.Empty,
                            Sha256 = string.Empty,
                        },
                        Memory = new PortableMemoryEvidence
                        {
                            MeasurementScope = "Process watchdog abort.",
                            SamplingIntervalMs = 25,
                            UnavailableTelemetry = ["peakWorkingSetBytes", "peakGpuDedicatedBytes"],
                        },
                        Performance = new PortablePerformanceEvidence
                        {
                            CacheMode = "isolated",
                            WarmRuns = [],
                            Summary = new PortableLatencySummary
                            {
                                WarmSampleCount = 0,
                                SuccessCount = 0,
                                ErrorCount = 1,
                            },
                        },
                        Quality = new PortableQualityEvidence(),
                    };

                    string json = JsonSerializer.Serialize(report, PortableBenchmarkJson.Options);
                    File.WriteAllText(reportPath, json);
                }
            }
            catch
            {
                // Best-effort failure report write before terminating.
            }

            try
            {
                Console.Error.WriteLine($"ERROR: {reason}");
                Console.Error.Flush();
            }
            catch
            {
            }

            Environment.Exit(ExitCodeTimedOut);
        });
    }

    private void OnTimer(object? state)
    {
        if (Volatile.Read(ref disposed) != 0)
        {
            return;
        }

        if (Interlocked.Exchange(ref fired, 1) != 0)
        {
            return;
        }

        onExpire();
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref disposed, 1) != 0)
        {
            return;
        }

        timer?.Dispose();
    }

    private sealed class NullDisposable : IDisposable
    {
        public static readonly NullDisposable Instance = new();
        public void Dispose() { }
    }
}
