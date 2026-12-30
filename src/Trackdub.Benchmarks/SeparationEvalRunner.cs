using System.Diagnostics;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Trackdub.Composition.Headless;
using Trackdub.Contracts.Benchmarking;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Routing;
using Trackdub.Inference.Onnx.Spleeter;

namespace Trackdub.Benchmarks;

/// <summary>One separation job: a PCM16 source and the target/bed WAV paths to write in the engine's native layout.</summary>
public sealed record SeparationEvalJob(string Id, string Input, string VocalsOutput, string BedOutput);

/// <summary>Per-job timing and resource record. Written as one JSON line per job.</summary>
public sealed record SeparationEvalResult(
    string Id,
    int JobIndex,
    bool Ok,
    string? Error,
    double WallMs,
    double AudioSeconds,
    double? Rtf,
    long WorkingSetBeforeBytes,
    long? PeakWorkingSetBytes,
    string? RequestedProvider,
    string? SelectedProvider,
    string? BootstrapDetail,
    IReadOnlyDictionary<string, string>? Metadata)
{
    /// <summary>
    /// Advisory warning when the peak sampler's cadence dilated under load.
    /// Informational only: the peak still stands. Null when ticks stayed within cadence.
    /// </summary>
    public string? PeakWorkingSetSamplingWarning { get; init; }

    /// <summary>Actual product output format, preserved so evaluation cannot silently treat every stem as mono.</summary>
    public int? SampleRate { get; init; }

    public int? ChannelCount { get; init; }

    public string? EngineFamily { get; init; }

    public string? SelectedModel { get; init; }

    /// <summary>Process-dedicated GPU memory before and during the job, when the host can report it.</summary>
    public long? PreRunGpuDedicatedBytes { get; init; }

    public long? PeakGpuDedicatedBytes { get; init; }

    public long? IncrementalGpuDedicatedBytes { get; init; }

    public string? GpuMemorySamplingWarning { get; init; }
}

public sealed record SeparationEvalOptions(
    string JobsPath,
    string ResultsPath,
    string? Provider,
    string Model,
    string? ModelDirectory,
    string? ModelCacheDirectory,
    string? FfmpegPath,
    string? FfprobePath,
    bool ShowHelp,
    bool AllowNativeCudaWindows = false)
{
    public const string Usage =
        "separation-eval --jobs <jobs.jsonl> --results <results.jsonl> [--model <alias>] [--provider <kind>] " +
        "[--model-directory <dir>] [--model-cache-directory <dir>] [--ffmpeg <path>] [--ffprobe <path>] " +
        "[--allow-native-cuda-windows]";

    public static bool TryParse(IReadOnlyList<string> args, TextWriter error, out SeparationEvalOptions options)
    {
        string? jobs = null, results = null, provider = null, modelDirectory = null, modelCacheDirectory = null, ffmpeg = null, ffprobe = null;
        string model = SpleeterStemSeparationEngine.EngineFamilyName;
        bool allowNativeCudaWindows = false;
        options = new SeparationEvalOptions("", "", null, model, null, null, null, null, ShowHelp: false);

        for (int index = 0; index < args.Count; index++)
        {
            string arg = args[index];
            if (arg is "--help" or "-h")
            {
                options = options with { ShowHelp = true };
                return true;
            }

            if (arg is "--allow-native-cuda-windows")
            {
                allowNativeCudaWindows = true;
                continue;
            }

            if (index + 1 >= args.Count)
            {
                error.WriteLine($"Missing value for {arg}.");
                return false;
            }

            string value = args[++index];
            switch (arg)
            {
                case "--jobs": jobs = value; break;
                case "--results": results = value; break;
                case "--model": model = value; break;
                case "--provider": provider = value; break;
                case "--model-directory": modelDirectory = value; break;
                case "--model-cache-directory": modelCacheDirectory = value; break;
                case "--ffmpeg": ffmpeg = value; break;
                case "--ffprobe": ffprobe = value; break;
                default:
                    error.WriteLine($"Unknown option '{arg}'.");
                    return false;
            }
        }

        if (string.IsNullOrWhiteSpace(jobs) || string.IsNullOrWhiteSpace(results))
        {
            error.WriteLine("--jobs and --results are required.");
            return false;
        }

        ExecutionProviderKind parsedProvider = default;
        if (provider is not null && !ExecutionProviderTokens.TryParse(provider, out parsedProvider))
        {
            error.WriteLine($"Unknown provider '{provider}'. Expected one of: {ExecutionProviderTokens.FormatSupportedCliTags()}.");
            return false;
        }

        if (provider is not null)
        {
            provider = ExecutionProviderTokens.ToCanonicalTag(parsedProvider);
        }

        options = new SeparationEvalOptions(
            jobs, results, provider, model, modelDirectory, modelCacheDirectory, ffmpeg, ffprobe,
            ShowHelp: false, AllowNativeCudaWindows: allowNativeCudaWindows);
        return true;
    }
}

/// <summary>
/// Runs a list of separation jobs through the shipped stem-separation engine in one warm host,
/// recording wall time, RTF and peak working set per job. Scoring is done elsewhere
/// (tools/separation-eval); this only produces stems and resource evidence.
/// </summary>
public static class SeparationEvalRunner
{
    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        WriteIndented = false,
    };

    public static IReadOnlyList<SeparationEvalJob> ReadJobs(TextReader reader)
    {
        var jobs = new List<SeparationEvalJob>();
        var ids = new HashSet<string>(StringComparer.Ordinal);
        int lineNumber = 0;
        while (reader.ReadLine() is { } line)
        {
            lineNumber++;
            if (string.IsNullOrWhiteSpace(line) || line.TrimStart().StartsWith('#'))
            {
                continue;
            }

            SeparationEvalJob? job;
            try
            {
                job = JsonSerializer.Deserialize<SeparationEvalJob>(line, JsonOptions);
            }
            catch (JsonException ex)
            {
                throw new InvalidDataException($"Jobs line {lineNumber}: invalid JSON: {ex.Message}", ex);
            }

            if (job is null ||
                string.IsNullOrWhiteSpace(job.Id) || string.IsNullOrWhiteSpace(job.Input) ||
                string.IsNullOrWhiteSpace(job.VocalsOutput) || string.IsNullOrWhiteSpace(job.BedOutput))
            {
                throw new InvalidDataException(
                    $"Jobs line {lineNumber}: id, input, vocals_output and bed_output are required.");
            }

            if (!ids.Add(job.Id))
            {
                throw new InvalidDataException($"Jobs line {lineNumber}: duplicate id '{job.Id}'.");
            }

            jobs.Add(job);
        }

        return jobs;
    }

    public static async Task<int> RunAsync(
        SeparationEvalOptions options,
        TextWriter output,
        TextWriter error,
        CancellationToken cancellationToken)
    {
        IReadOnlyList<SeparationEvalJob> jobs;
        try
        {
            using var reader = new StreamReader(options.JobsPath);
            jobs = ReadJobs(reader);
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or UnauthorizedAccessException)
        {
            error.WriteLine(ex.Message);
            return 1;
        }

        Dictionary<string, ExecutionProviderKind>? pins = null;
        if (options.Provider is not null)
        {
            if (!ExecutionProviderTokens.TryParse(options.Provider, out ExecutionProviderKind parsedProvider))
            {
                error.WriteLine($"Unknown provider '{options.Provider}'. Expected one of: {ExecutionProviderTokens.FormatSupportedCliTags()}.");
                return 1;
            }

            pins = new Dictionary<string, ExecutionProviderKind>
            {
                [RuntimeStage.Separation.ToString()] = parsedProvider,
            };
        }

        try
        {
            EnsureParentDirectory(options.ResultsPath);
            await using var results = new StreamWriter(options.ResultsPath, append: false);
            using HeadlessDubbingHost host = HeadlessDubbingHost.Create(new HeadlessTrackdubOptions
            {
                ModelDirectory = options.ModelDirectory,
                ModelCacheDirectory = options.ModelCacheDirectory,
                FfmpegPath = options.FfmpegPath,
                FfprobePath = options.FfprobePath,
                HardwareOverrides = pins,
                RequirePreferredExecutionProviders = pins is not null,
                AllowNativeCudaTensorRtOnWindows = options.AllowNativeCudaWindows,
            });

            using IServiceScope scope = host.Services.CreateScope();
            IStemSeparationEngine engine = scope.ServiceProvider.GetRequiredService<IStemSeparationEngine>();
            IReadOnlyList<SeparationEvalResult> all = await RunJobsAsync(
                jobs,
                engine,
                scope.ServiceProvider.GetRequiredService<IWorkingSetSampler>(),
                options.Model,
                options.Provider,
                results,
                cancellationToken,
                scope.ServiceProvider.GetService<IProcessGpuMemoryReader>()).ConfigureAwait(false);

            int failed = all.Count(r => !r.Ok);
            output.WriteLine($"separation-eval: {all.Count - failed} ok, {failed} failed; results in {options.ResultsPath}");
            return failed == 0 ? 0 : 2;
        }
        catch (Exception ex) when (ex is IOException or
            UnauthorizedAccessException or
            ArgumentException or
            InvalidOperationException or
            NotSupportedException or
            JsonException or
            System.ComponentModel.Win32Exception or
            System.Security.SecurityException)
        {
            return ReportSetupFailure(error, ex);
        }
    }

    public static Task<IReadOnlyList<SeparationEvalResult>> RunJobsAsync(
        IReadOnlyList<SeparationEvalJob> jobs,
        IStemSeparationEngine engine,
        IWorkingSetSampler sampler,
        string model,
        string? provider,
        TextWriter results,
        CancellationToken cancellationToken,
        IProcessGpuMemoryReader? gpuMemoryReader = null) =>
        RunJobsAsync(jobs, engine, sampler, model, provider, results, cancellationToken,
            new WorkingSetPeakMonitorFactory(), gpuMemoryReader);

    internal static async Task<IReadOnlyList<SeparationEvalResult>> RunJobsAsync(
        IReadOnlyList<SeparationEvalJob> jobs,
        IStemSeparationEngine engine,
        IWorkingSetSampler sampler,
        string model,
        string? provider,
        TextWriter results,
        CancellationToken cancellationToken,
        IWorkingSetPeakMonitorFactory monitorFactory,
        IProcessGpuMemoryReader? gpuMemoryReader = null)
    {
        ArgumentNullException.ThrowIfNull(jobs);
        ArgumentNullException.ThrowIfNull(engine);
        ArgumentNullException.ThrowIfNull(sampler);
        ArgumentNullException.ThrowIfNull(results);
        ArgumentNullException.ThrowIfNull(monitorFactory);

        var all = new List<SeparationEvalResult>(jobs.Count);
        for (int index = 0; index < jobs.Count; index++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            SeparationEvalJob job = jobs[index];
            SeparationEvalResult result = await RunJobAsync(
                    job, index, engine, sampler, model, provider, monitorFactory, cancellationToken, gpuMemoryReader)
                .ConfigureAwait(false);
            all.Add(result);
            await results.WriteLineAsync(JsonSerializer.Serialize(result, JsonOptions)).ConfigureAwait(false);
            await results.FlushAsync(cancellationToken).ConfigureAwait(false);
        }

        return all;
    }

    private static async Task<SeparationEvalResult> RunJobAsync(
        SeparationEvalJob job,
        int index,
        IStemSeparationEngine engine,
        IWorkingSetSampler sampler,
        string model,
        string? provider,
        IWorkingSetPeakMonitorFactory monitorFactory,
        CancellationToken cancellationToken,
        IProcessGpuMemoryReader? gpuMemoryReader = null)
    {
        long before = 0;
        IWorkingSetPeakMonitor? monitor = null;
        long? gpuBefore = TryReadGpuBytes(gpuMemoryReader);
        GpuPeakMonitor? gpuMonitor = gpuMemoryReader is null
            ? null
            : new GpuPeakMonitor(gpuMemoryReader, gpuBefore);
        var clock = Stopwatch.StartNew();
        try
        {
            EnsureParentDirectory(job.VocalsOutput);
            EnsureParentDirectory(job.BedOutput);

            var request = new StemSeparationRequest(
                SourceAudioPath: job.Input,
                VocalsOutputPath: job.VocalsOutput,
                AmbianceOutputPath: job.BedOutput,
                PreferredModelAlias: model,
                PreferredExecutionProvider: provider,
                RequirePreferredExecutionProvider: provider is not null);

            before = sampler.CaptureWorkingSetBytes();
            monitor = monitorFactory.Create(sampler, before);
            StemSeparationResult separated = await engine.SeparateAsync(request, progress: null, cancellationToken)
                .ConfigureAwait(false);
            clock.Stop();
            long? peak = monitor.Stop();
            long? gpuPeak = gpuMonitor?.Stop();

            StageRuntimeExecutionSummary? summary = (engine as IStageRuntimeExecutionReporter)?.LastExecutionSummary;
            double wallMs = clock.Elapsed.TotalMilliseconds;
            string? engineFamily = separated.Metadata is not null &&
                separated.Metadata.TryGetValue("engine_family", out string? family)
                ? family
                : null;
            return new SeparationEvalResult(
                job.Id, index, Ok: true, Error: null, wallMs, separated.DurationSeconds,
                Rtf: separated.DurationSeconds > 0 ? wallMs / 1000.0 / separated.DurationSeconds : null,
                before, peak,
                summary?.RequestedProvider, summary?.SelectedProvider, summary?.BootstrapDetail,
                separated.Metadata)
            {
                PeakWorkingSetSamplingWarning = monitor?.SamplingWarning,
                SampleRate = separated.SampleRate,
                ChannelCount = separated.ChannelCount,
                EngineFamily = engineFamily,
                SelectedModel = summary?.ModelAlias,
                PreRunGpuDedicatedBytes = gpuBefore,
                PeakGpuDedicatedBytes = gpuPeak,
                IncrementalGpuDedicatedBytes = gpuBefore is >= 0 && gpuPeak is >= 0
                    ? Math.Max(0, gpuPeak.Value - gpuBefore.Value)
                    : null,
                GpuMemorySamplingWarning = gpuMonitor?.UnavailableReason,
            };
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            monitor?.Stop();
            gpuMonitor?.Stop();
            throw;
        }
        // Unrequested cancellations (e.g. an engine timing out on its own) are job
        // failures; caller-requested cancellation takes the rethrow arm above.
        catch (Exception ex) when (ex is OperationCanceledException or
            IOException or
            UnauthorizedAccessException or
            InvalidOperationException or
            ArgumentException or
            JsonException or
            NotSupportedException or
            TimeoutException or
            System.ComponentModel.Win32Exception or
            System.Security.SecurityException)
        {
            long? gpuPeak = gpuMonitor?.Stop();
            string? gpuWarning = gpuMonitor?.UnavailableReason;
            return CreateFailedResult(job, index, provider, before, clock, monitor, gpuBefore, gpuPeak, gpuWarning, ex);
        }
        finally
        {
            monitor?.Stop();
            gpuMonitor?.Stop();
        }
    }

    private static long? TryReadGpuBytes(IProcessGpuMemoryReader? reader)
    {
        if (reader is null)
        {
            return null;
        }

        try
        {
            return reader.ReadDedicatedGpuMemoryBytes();
        }
        catch (Exception exception) when (TelemetryExceptionFilters.IsProcessGpuSamplingFailure(exception))
        {
            return null;
        }
    }

    private static SeparationEvalResult CreateFailedResult(
        SeparationEvalJob job,
        int index,
        string? provider,
        long before,
        Stopwatch clock,
        IWorkingSetPeakMonitor? monitor,
        long? gpuBefore,
        long? gpuPeak,
        string? gpuWarning,
        Exception exception)
    {
        clock.Stop();
        long? peak = monitor?.Stop();
        return new SeparationEvalResult(
            job.Id, index, Ok: false, Error: exception.Message, clock.Elapsed.TotalMilliseconds, AudioSeconds: 0,
            Rtf: null, before, peak, RequestedProvider: provider, SelectedProvider: null,
            BootstrapDetail: null, Metadata: null)
        {
            PeakWorkingSetSamplingWarning = monitor?.SamplingWarning,
            PreRunGpuDedicatedBytes = gpuBefore,
            PeakGpuDedicatedBytes = gpuPeak,
            IncrementalGpuDedicatedBytes = gpuBefore is >= 0 && gpuPeak is >= 0
                ? Math.Max(0, gpuPeak.Value - gpuBefore.Value)
                : null,
            GpuMemorySamplingWarning = gpuWarning,
        };
    }

    private static int ReportSetupFailure(TextWriter error, Exception exception)
    {
        error.WriteLine($"separation-eval setup failed: {exception.Message}");
        return 1;
    }

    private static void EnsureParentDirectory(string path) =>
        Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path))!);
}
