using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Trackdub.Benchmarks.Metrics;
using Trackdub.Composition;
using Trackdub.Composition.Headless;
using Trackdub.Contracts;
using Trackdub.Contracts.Benchmarking;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Apple;
using Trackdub.Inference.OpenVino;
using Trackdub.Inference.Onnx.Runtime.Planning;
using Trackdub.Inference.Runtime.Routing;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Infrastructure.Settings;

namespace Trackdub.Benchmarks.Portable;

public sealed record PortableAsrBenchmarkOptions
{
    public required string FixturePath { get; init; }
    public required string OutputPath { get; init; }
    public required string ModelAlias { get; init; }
    public string? Variant { get; init; }
    public string Provider { get; init; } = "cpu";
    public string BackendId { get; init; } = RuntimeBackendIds.Onnx;
    public string RequestedAcceleration { get; init; } = "automatic";
    public double? MaxCacheGb { get; init; }
    public string? EvidenceClass { get; init; }
    public string? HostEligibility { get; init; }
    public string Profile { get; init; } = "quick";
    public int? WarmRuns { get; init; }
    public string? ExpectedFixtureSha256 { get; init; }
    public string? FixtureId { get; init; }
    public string? FixtureLicense { get; init; }
    public string? SourceLanguage { get; init; }
    public string? ReferenceTranscript { get; init; }
    public string? ReferenceFile { get; init; }
    public string? QualityEvalSetPath { get; init; }
    public string? ModelDirectory { get; init; }
    public string? ModelCacheDirectory { get; init; }
    public string? EngineCacheDirectory { get; init; }
    public bool ReuseEngineCache { get; init; }
    public bool Acquire { get; init; }
    public int TimeoutSeconds { get; init; } = 600;
    public int? Threads { get; init; }
    public string? HostId { get; init; }
    public string? RunId { get; init; }
    public string? SaveTranscriptPath { get; init; }
    public bool AcceptTrtRtxLicense { get; init; }
    public bool AllowNativeCudaWindows { get; init; }
    public bool EnableProcessWatchdog { get; init; }
    public bool ShowHelp { get; init; }

    public const string Usage =
        "asr-bench <fixture.wav> --output <report.json|dir> --model <alias> " +
        "[--variant <alias>] [--provider <cpu|cuda|directml|...>] [--backend <onnx|apple-native|openvino-native>] " +
        "[--acceleration <automatic|cpu|gpu|ane>] [--max-cache-gb <n>] " +
        "[--evidence-class <HostedPackaging|HardwareQualification>] [--host-eligibility <Eligible|DeviceNotEligible|Unverified>] " +
        "[--profile smoke|quick|full] [--warm-runs <n>] " +
        "[--sha256 <64-hex>] [--fixture-id <id>] [--fixture-license <str>] " +
        "[--source-language <code>] [--reference-transcript <text>] [--reference-file <path>] " +
        "[--quality-eval-set <manifest.json>] " +
        "[--model-directory <dir>] [--model-cache-directory <dir>] [--engine-cache-directory <dir>] " +
        "[--reuse-engine-cache] [--acquire] [--timeout-seconds <n>] [--threads <n>] " +
        "[--host-id <id>] [--run-id <id>] " +
        "[--save-transcript <path>] [--accept-trt-rtx-license] [--allow-native-cuda-windows]";

    public static bool TryParse(
        IReadOnlyList<string> args,
        TextWriter error,
        out PortableAsrBenchmarkOptions? options)
    {
        options = null;
        if (args.Count == 0 || args[0] is "--help" or "-h")
        {
            options = new PortableAsrBenchmarkOptions
            {
                FixturePath = string.Empty,
                OutputPath = string.Empty,
                ModelAlias = string.Empty,
                ShowHelp = true,
            };
            return args.Count > 0;
        }

        string fixturePath = args[0];
        string? outputPath = null;
        string? modelAlias = null;
        string? variant = null;
        string provider = "cpu";
        string backendId = RuntimeBackendIds.Onnx;
        string requestedAcceleration = "automatic";
        double? maxCacheGb = null;
        string? evidenceClass = null;
        string? hostEligibility = null;
        string profile = "quick";
        int? warmRuns = null;
        string? sha256 = null;
        string? fixtureId = null;
        string? fixtureLicense = null;
        string? sourceLanguage = null;
        string? referenceTranscript = null;
        string? referenceFile = null;
        string? qualityEvalSet = null;
        string? modelDirectory = null;
        string? modelCacheDirectory = null;
        string? engineCacheDirectory = null;
        bool reuseEngineCache = false;
        bool acquire = false;
        int timeoutSeconds = 600;
        int? threads = null;
        string? hostId = null;
        string? runId = null;
        string? saveTranscriptPath = null;
        bool acceptTrtRtxLicense = false;
        bool allowNativeCudaWindows = false;

        for (int i = 1; i < args.Count; i++)
        {
            string arg = args[i];
            if (arg is "--reuse-engine-cache")
            {
                reuseEngineCache = true;
                continue;
            }
            if (arg is "--acquire")
            {
                acquire = true;
                continue;
            }
            if (arg is "--accept-trt-rtx-license")
            {
                acceptTrtRtxLicense = true;
                continue;
            }
            if (arg is "--allow-native-cuda-windows")
            {
                allowNativeCudaWindows = true;
                continue;
            }
            if (arg is "--help" or "-h")
            {
                options = new PortableAsrBenchmarkOptions
                {
                    FixturePath = string.Empty,
                    OutputPath = string.Empty,
                    ModelAlias = string.Empty,
                    ShowHelp = true,
                };
                return true;
            }
            if (i + 1 >= args.Count)
            {
                error.WriteLine($"Missing value for {arg}.");
                return false;
            }
            string value = args[++i];
            switch (arg)
            {
                case "--output": outputPath = value; break;
                case "--model": modelAlias = value; break;
                case "--variant": variant = value; break;
                case "--provider": provider = value; break;
                case "--backend": backendId = RuntimeBackendIds.Normalize(value); break;
                case "--acceleration": requestedAcceleration = value.Trim().ToLowerInvariant(); break;
                case "--max-cache-gb":
                    if (!double.TryParse(value, System.Globalization.NumberStyles.Float, System.Globalization.CultureInfo.InvariantCulture, out double parsedCacheGb) || parsedCacheGb <= 0)
                    {
                        error.WriteLine($"Invalid --max-cache-gb '{value}'. Expected a positive number.");
                        return false;
                    }
                    maxCacheGb = parsedCacheGb;
                    break;
                case "--evidence-class": evidenceClass = value.Trim(); break;
                case "--host-eligibility": hostEligibility = value.Trim(); break;
                case "--profile": profile = value.ToLowerInvariant(); break;
                case "--warm-runs":
                    if (!int.TryParse(value, out int parsedWarm) || parsedWarm < 0)
                    {
                        error.WriteLine($"Invalid --warm-runs '{value}'. Expected a non-negative integer.");
                        return false;
                    }
                    warmRuns = parsedWarm;
                    break;
                case "--sha256": sha256 = value; break;
                case "--fixture-id": fixtureId = value; break;
                case "--fixture-license": fixtureLicense = value; break;
                case "--source-language": sourceLanguage = value; break;
                case "--reference-transcript": referenceTranscript = value; break;
                case "--reference-file": referenceFile = value; break;
                case "--quality-eval-set": qualityEvalSet = value; break;
                case "--model-directory": modelDirectory = value; break;
                case "--model-cache-directory": modelCacheDirectory = value; break;
                case "--engine-cache-directory": engineCacheDirectory = value; break;
                case "--timeout-seconds":
                    if (!int.TryParse(value, out timeoutSeconds) || timeoutSeconds <= 0)
                    {
                        error.WriteLine($"Invalid --timeout-seconds '{value}'. Expected a positive integer.");
                        return false;
                    }
                    break;
                case "--threads":
                    if (!int.TryParse(value, out int parsedThreads) || parsedThreads <= 0)
                    {
                        error.WriteLine($"Invalid --threads '{value}'. Expected a positive integer.");
                        return false;
                    }
                    threads = parsedThreads;
                    break;
                case "--host-id": hostId = value; break;
                case "--run-id": runId = value; break;
                case "--save-transcript": saveTranscriptPath = value; break;
                default:
                    error.WriteLine($"Unknown option '{arg}'.");
                    return false;
            }
        }

        if (string.IsNullOrWhiteSpace(outputPath))
        {
            error.WriteLine("--output is required.");
            return false;
        }
        if (string.IsNullOrWhiteSpace(modelAlias))
        {
            error.WriteLine("--model is required.");
            return false;
        }
        if (profile is not ("smoke" or "quick" or "full"))
        {
            error.WriteLine($"Invalid --profile '{profile}'. Expected smoke, quick, or full.");
            return false;
        }
        if (!ExecutionProviderTokens.TryParse(provider, out ExecutionProviderKind parsedProvider))
        {
            error.WriteLine($"Unknown provider '{provider}'. Expected one of: {ExecutionProviderTokens.FormatSupportedCliTags()}.");
            return false;
        }
        if (sha256 is not null && (sha256.Length != 64 || !sha256.All(Uri.IsHexDigit)))
        {
            error.WriteLine("--sha256 must be 64 hexadecimal characters.");
            return false;
        }

        options = new PortableAsrBenchmarkOptions
        {
            FixturePath = fixturePath,
            OutputPath = outputPath,
            ModelAlias = modelAlias,
            Variant = string.IsNullOrWhiteSpace(variant) ? null : variant.Trim(),
            Provider = ExecutionProviderTokens.ToCanonicalTag(parsedProvider),
            BackendId = backendId,
            RequestedAcceleration = requestedAcceleration,
            MaxCacheGb = maxCacheGb,
            EvidenceClass = evidenceClass,
            HostEligibility = hostEligibility,
            Profile = profile,
            WarmRuns = warmRuns,
            ExpectedFixtureSha256 = sha256?.ToLowerInvariant(),
            FixtureId = fixtureId,
            FixtureLicense = fixtureLicense,
            SourceLanguage = sourceLanguage,
            ReferenceTranscript = referenceTranscript,
            ReferenceFile = referenceFile,
            QualityEvalSetPath = qualityEvalSet,
            ModelDirectory = modelDirectory,
            ModelCacheDirectory = modelCacheDirectory,
            EngineCacheDirectory = engineCacheDirectory,
            ReuseEngineCache = reuseEngineCache,
            Acquire = acquire,
            TimeoutSeconds = timeoutSeconds,
            Threads = threads,
            HostId = string.IsNullOrWhiteSpace(hostId) ? null : hostId.Trim(),
            RunId = string.IsNullOrWhiteSpace(runId) ? null : runId.Trim(),
            SaveTranscriptPath = saveTranscriptPath,
            AcceptTrtRtxLicense = acceptTrtRtxLicense,
            AllowNativeCudaWindows = allowNativeCudaWindows,
        };
        return true;
    }

    public int ResolveWarmRunCount() => WarmRuns ?? Profile switch
    {
        "smoke" => 0,
        "quick" => 3,
        "full" => 10,
        _ => 3,
    };
}

/// <summary>
/// Isolated, portable ASR benchmark runner that reuses Trackdub's actual
/// <see cref="RoutedAudioTranscriptionEngine"/>, <see cref="IModelDownloadOrchestrator"/>,
/// and <see cref="BundledModelManifestRegistry"/> without requiring a full pipeline or FFmpeg.
/// </summary>
public sealed partial class PortableAsrBenchmarkRunner
{
    private readonly IWorkingSetPeakMonitorFactory _monitorFactory;
    private readonly Func<PortableAsrBenchmarkOptions, ExecutionProviderKind, (IDisposable Host, IAudioTranscriptionEngine Engine, IWorkingSetSampler Sampler, IProcessGpuMemoryReader? GpuReader, IModelDownloadOrchestrator? Downloader)>? _hostFactory;
    private readonly IAppleWorkerClient? _appleWorkerClient;

    public PortableAsrBenchmarkRunner() : this(new WorkingSetPeakMonitorFactory(), null, null)
    {
    }

    internal PortableAsrBenchmarkRunner(
        IWorkingSetPeakMonitorFactory monitorFactory,
        Func<PortableAsrBenchmarkOptions, ExecutionProviderKind, (IDisposable Host, IAudioTranscriptionEngine Engine, IWorkingSetSampler Sampler, IProcessGpuMemoryReader? GpuReader, IModelDownloadOrchestrator? Downloader)>? hostFactory = null,
        IAppleWorkerClient? appleWorkerClient = null)
    {
        _monitorFactory = monitorFactory ?? throw new ArgumentNullException(nameof(monitorFactory));
        _hostFactory = hostFactory;
        _appleWorkerClient = appleWorkerClient;
    }

    public static async Task<int> RunCliAsync(
        string[] args,
        TextWriter output,
        TextWriter error,
        CancellationToken cancellationToken)
    {
        if (!PortableAsrBenchmarkOptions.TryParse(args, error, out PortableAsrBenchmarkOptions? options) || options is null)
        {
            error.WriteLine(PortableAsrBenchmarkOptions.Usage);
            return 1;
        }
        if (options.ShowHelp)
        {
            output.WriteLine(PortableAsrBenchmarkOptions.Usage);
            return 0;
        }

        var runner = new PortableAsrBenchmarkRunner();
        (PortableBenchmarkReport report, string reportPath, int exitCode) =
            await runner.RunAsync(options with { EnableProcessWatchdog = true }, output, cancellationToken).ConfigureAwait(false);

        output.WriteLine($"asr-bench [{report.Outcome}] {report.ModelIdentity.ModelAlias} ({report.HardwareRuntime.RequestedProvider} -> {report.HardwareRuntime.ActualProvider ?? "none"})");
        if (report.Performance.Summary.ColdMs.HasValue)
        {
            output.WriteLine($"  Cold: {report.Performance.Summary.ColdMs:F1} ms | Warm median: {report.Performance.Summary.MedianMs?.ToString("F1") ?? "n/a"} ms ({report.Performance.Summary.WarmSampleCount} warm) | P95: {report.Performance.Summary.P95Ms?.ToString("F1") ?? "null"} ms | RTF: {report.Performance.Summary.Rtf?.ToString("F3") ?? "n/a"}");
        }
        if (report.Quality.WordErrorRate.HasValue)
        {
            output.WriteLine($"  WER: {report.Quality.WordErrorRate:F4} | CER: {report.Quality.CharacterErrorRate:F4}");
        }
        if (!string.IsNullOrWhiteSpace(report.FailureReason))
        {
            error.WriteLine($"  Reason: {report.FailureReason}");
        }
        output.WriteLine($"  Report written to: {reportPath}");
        return exitCode;
    }

    internal async Task<(PortableBenchmarkReport Report, string ReportPath, int ExitCode)> RunAsync(
        PortableAsrBenchmarkOptions options,
        TextWriter output,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(options);
        Guid reportId = Guid.NewGuid();
        string reportPath = ResolveReportPath(options.OutputPath, reportId);
        string reportDir = Path.GetDirectoryName(reportPath)!;
        Directory.CreateDirectory(reportDir);

        using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        CancellationToken runToken = timeoutCts.Token;

        if (!File.Exists(options.FixturePath))
        {
            PortableBenchmarkReport missingFixture = BuildMinimalFailureReport(
                reportId, options, null, string.Empty, null,
                PortableBenchmarkOutcomes.Failed, $"Fixture not found: {Path.GetFileName(options.FixturePath)}");
            await WriteReportAsync(reportPath, missingFixture, CancellationToken.None).ConfigureAwait(false);
            return (missingFixture, reportPath, 1);
        }

        string fixtureSha = await ComputeFileSha256Async(options.FixturePath, runToken).ConfigureAwait(false);
        PortableWavHeaderReader.TryRead(options.FixturePath, out WavFixtureMetadata? wavMeta);

        if (options.ExpectedFixtureSha256 is not null &&
            !fixtureSha.Equals(options.ExpectedFixtureSha256, StringComparison.OrdinalIgnoreCase))
        {
            PortableBenchmarkReport mismatch = BuildMinimalFailureReport(
                reportId, options, null, fixtureSha, wavMeta,
                PortableBenchmarkOutcomes.Failed,
                $"Fixture SHA-256 mismatch: expected {options.ExpectedFixtureSha256}, actual {fixtureSha}.");
            await WriteReportAsync(reportPath, mismatch, CancellationToken.None).ConfigureAwait(false);
            return (mismatch, reportPath, 1);
        }

        if (RuntimeBackendIds.IsAppleNative(options.BackendId))
        {
            return await RunAppleNativeSpeechAnalyzerAsync(
                reportId,
                reportPath,
                options,
                fixtureSha,
                wavMeta,
                runToken).ConfigureAwait(false);
        }

        if (string.Equals(options.BackendId, OpenVinoRuntimePlanContributor.Id, StringComparison.OrdinalIgnoreCase))
        {
            return await RunOpenVinoAsync(reportId, reportPath, options, fixtureSha, wavMeta, runToken).ConfigureAwait(false);
        }

        if (!BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? manifestError) ||
            registry is null)
        {
            PortableBenchmarkReport manifestFail = BuildMinimalFailureReport(
                reportId, options, null, fixtureSha, wavMeta,
                PortableBenchmarkOutcomes.Failed, manifestError ?? "Bundled model manifest unavailable.");
            await WriteReportAsync(reportPath, manifestFail, CancellationToken.None).ConfigureAwait(false);
            return (manifestFail, reportPath, 1);
        }

        if (!registry.TryResolve(options.ModelAlias, out BundledModelManifestResolution? resolution) ||
            resolution is null)
        {
            PortableBenchmarkReport unknownModel = BuildMinimalFailureReport(
                reportId, options, null, fixtureSha, wavMeta,
                PortableBenchmarkOutcomes.Failed, $"Unknown model alias '{options.ModelAlias}'.");
            await WriteReportAsync(reportPath, unknownModel, CancellationToken.None).ConfigureAwait(false);
            return (unknownModel, reportPath, 1);
        }

        BundledModelManifestEntry entry = resolution.Entry;
        if (!string.Equals(entry.Task, "asr", StringComparison.OrdinalIgnoreCase))
        {
            PortableBenchmarkReport wrongTask = BuildMinimalFailureReport(
                reportId, options, entry, fixtureSha, wavMeta,
                PortableBenchmarkOutcomes.Unsupported,
                $"Model '{entry.ModelId}' has task '{entry.Task}', not 'asr'.");
            await WriteReportAsync(reportPath, wrongTask, CancellationToken.None).ConfigureAwait(false);
            return (wrongTask, reportPath, 1);
        }

        if (!ExecutionProviderTokens.TryParse(options.Provider, out ExecutionProviderKind requestedEp))
        {
            PortableBenchmarkReport badProvider = BuildMinimalFailureReport(
                reportId, options, entry, fixtureSha, wavMeta,
                PortableBenchmarkOutcomes.Unsupported, $"Unknown provider '{options.Provider}'.");
            await WriteReportAsync(reportPath, badProvider, CancellationToken.None).ConfigureAwait(false);
            return (badProvider, reportPath, 1);
        }

        string effectiveEngineCache = options.ReuseEngineCache
            ? options.EngineCacheDirectory ?? Environment.GetEnvironmentVariable(TrackdubStoragePathResolver.EngineCacheRootEnvironmentVariable) ?? Path.Join(reportDir, "engine-cache-shared")
            : Path.Join(reportDir, $"engine-cache-{reportId:N}");
        Directory.CreateDirectory(effectiveEngineCache);

        using var envCacheScope = new ScopedEnvVar(TrackdubStoragePathResolver.EngineCacheRootEnvironmentVariable, effectiveEngineCache);
        using var envThreadScope = options.Threads.HasValue
            ? new ScopedEnvVar("OMP_NUM_THREADS", options.Threads.Value.ToString(System.Globalization.CultureInfo.InvariantCulture))
            : null;

        IReadOnlyList<DeviceEntry> devices = await PortableProbeRunner.EnumerateDevicesBestEffortAsync(runToken)
            .ConfigureAwait(false);

        string? gpuDriverVersion = null;
        try
        {
            HardwareProfile profile = await new MachineHardwareProfileProvider()
                .GetCurrentAsync(runToken)
                .ConfigureAwait(false);
            gpuDriverVersion = profile.GpuDriverVersion;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            // Driver version is optional diagnostic evidence.
        }

        (string? referenceTranscript, string? evalSetId) = await ResolveReferenceTranscriptAsync(options, fixtureSha, runToken)
            .ConfigureAwait(false);

        IDisposable? hostHandle = null;
        IServiceScope? scope = null;
        IWorkingSetPeakMonitor? runPeakMonitor = null;
        GpuPeakMonitor? gpuPeakMonitor = null;
        var unavailableTelemetry = new List<string>();
        var caveats = new List<string>();

        int warmTarget = options.ResolveWarmRunCount();
        if (options.Profile == "smoke")
        {
            caveats.Add("Smoke test verifies compatibility only, not optimal performance.");
        }
        else if (warmTarget < PortableBenchmarkJson.MinSamplesForPercentiles)
        {
            caveats.Add($"Warm sample count ({warmTarget}) is screening evidence; p95 is reported as null until >= {PortableBenchmarkJson.MinSamplesForPercentiles} warm samples are collected.");
        }

        double? downloadMs = null;
        long? artifactTotalBytes = null;
        int? artifactFileCount = null;
        long? preRunWs = null;
        long? peakWs = null;
        long? preRunGpu = null;
        long? endGpu = null;
        long? peakGpu = null;
        long allocStart = GC.GetTotalAllocatedBytes(precise: false);
        int gen0Start = GC.CollectionCount(0);
        int gen1Start = GC.CollectionCount(1);
        int gen2Start = GC.CollectionCount(2);

        PortableRunSample? coldRun = null;
        var warmRuns = new List<PortableRunSample>(warmTarget);
        string outcome = PortableBenchmarkOutcomes.Pass;
        string? failureReason = null;
        string? actualProvider = null;
        string? actualVariant = null;
        string? bootstrapDetail = null;
        bool fallbackOccurred = false;
        string? executionVerificationLevel = null;
        string? partitionCoverageJson = null;
        IReadOnlyList<RecognizedTranscriptSegment> lastSegments = [];
        int errorCount = 0;

        IDisposable StartWatchdog() => PortableProcessWatchdog.Start(
            options.EnableProcessWatchdog,
            options.TimeoutSeconds,
            reportPath,
            options.Profile,
            "asr",
            options.ModelAlias,
            options.Variant,
            options.Provider);

        IDisposable? watchdog = null;
        using Trackdub.Inference.Onnx.Diagnostics.OrtPartitionProfileCollector? partitionProfiler =
            requestedEp is ExecutionProviderKind.Cpu
                ? null
                : Trackdub.Inference.Onnx.Diagnostics.OrtPartitionProfileCollector.BeginScope();

        try
        {
            IAudioTranscriptionEngine engine;
            IWorkingSetSampler sampler;
            IProcessGpuMemoryReader? gpuReader;
            IModelDownloadOrchestrator? downloader;

            // Host setup makes native GPU calls, so it needs its own hard deadline.
            watchdog = StartWatchdog();

            if (_hostFactory is not null)
            {
                (hostHandle, engine, sampler, gpuReader, downloader) = _hostFactory(options, requestedEp);
            }
            else
            {
                var pins = new Dictionary<string, ExecutionProviderKind>
                {
                    [RuntimeStage.Asr.ToString()] = requestedEp,
                };
                bool acceptTrtRtx = options.AcceptTrtRtxLicense ||
                    string.Equals(Environment.GetEnvironmentVariable("TRACKDUB_ACCEPT_NVIDIA_TENSORRT_RTX_LICENSE"), "1", StringComparison.OrdinalIgnoreCase);
                HeadlessDubbingHost host = HeadlessDubbingHost.Create(new HeadlessTrackdubOptions
                {
                    ModelDirectory = options.ModelDirectory,
                    ModelCacheDirectory = options.ModelCacheDirectory,
                    HardwareOverrides = pins,
                    RequirePreferredExecutionProviders = true,
                    NvidiaTensorRtRtxLicenseAccepted = acceptTrtRtx,
                    AllowNativeCudaTensorRtOnWindows = options.AllowNativeCudaWindows,
                });
                hostHandle = host;
                scope = host.Services.CreateScope();
                // Ensure the DI-wired execution provider bootstrapper is materialized so
                // OnnxExecutionSessionFactory receives the host's opt-in policies (e.g.
                // --allow-native-cuda-windows) instead of its lazy static default.
                _ = scope.ServiceProvider.GetService<Trackdub.Inference.Onnx.ExecutionProviders.IExecutionProviderBootstrapper>();
                engine = scope.ServiceProvider.GetRequiredService<IAudioTranscriptionEngine>();
                sampler = scope.ServiceProvider.GetRequiredService<IWorkingSetSampler>();
                gpuReader = scope.ServiceProvider.GetService<IProcessGpuMemoryReader>();
                downloader = scope.ServiceProvider.GetService<IModelDownloadOrchestrator>();
            }

            // Re-apply isolated engine cache root in case host bootstrap touched env vars.
            envCacheScope.Apply();

            if (options.Acquire && downloader is not null)
            {
                watchdog.Dispose();
                watchdog = null;
                using var downloadCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
                downloadCts.CancelAfter(TimeSpan.FromSeconds(Math.Max(1800, options.TimeoutSeconds * 6)));
                var dlClock = Stopwatch.StartNew();
                ModelDownloadResult dlResult = await downloader.DownloadAsync(
                    entry.ModelId,
                    options.Variant,
                    progress: null,
                    cancellationToken: downloadCts.Token).ConfigureAwait(false);
                dlClock.Stop();
                downloadMs = dlClock.Elapsed.TotalMilliseconds;

                if (!dlResult.Success)
                {
                    outcome = dlResult.FailureReason?.Contains("not cleared for commercial", StringComparison.OrdinalIgnoreCase) == true
                        ? PortableBenchmarkOutcomes.Unsupported
                        : PortableBenchmarkOutcomes.Failed;
                    failureReason = $"Model acquisition failed: {dlResult.FailureReason ?? dlResult.NewState.ToString()}";
                    errorCount++;
                }
            }

            // Bound model load + inference (not model acquisition) with --timeout-seconds and watchdog.
            timeoutCts.CancelAfter(TimeSpan.FromSeconds(Math.Max(1, options.TimeoutSeconds)));
            watchdog ??= StartWatchdog();

            async Task RunAsrSamplesAsync()
            {
                if (outcome == PortableBenchmarkOutcomes.Pass)
                {
                    (artifactTotalBytes, artifactFileCount) = MeasureArtifactFootprint(options, entry);

                    preRunWs = TrySampleWorkingSet(sampler);
                    if (!preRunWs.HasValue) unavailableTelemetry.Add("processWorkingSet");
                    preRunGpu = TryReadGpuBytes(gpuReader);
                    if (!preRunGpu.HasValue) unavailableTelemetry.Add("processGpuDedicatedBytes");
                    unavailableTelemetry.Add("sharedUmaMemoryBytes");
                    unavailableTelemetry.Add("npuMemoryBytes");

                    runPeakMonitor = _monitorFactory.Create(sampler, preRunWs);
                    if (gpuReader is not null)
                    {
                        gpuPeakMonitor = new GpuPeakMonitor(gpuReader, preRunGpu);
                    }

                    // Supply the full clip as one explicit region so competing ASR engines receive
                    // identical deterministic input without VAD (and clips >= 30s are never skipped).
                    IReadOnlyList<SpeechRegion> regions = wavMeta is { DurationSeconds: > 0 }
                        ? [new SpeechRegion(0, 0.0, wavMeta.DurationSeconds)]
                        : [];

                    var request = new AudioTranscriptionRequest(
                        Path.GetFullPath(options.FixturePath),
                        Regions: regions,
                        Options: new InferenceRequestOptions(
                            PreferredModelAlias: options.ModelAlias,
                            RequirePreferredModelAlias: true,
                            PreferredModelVariantAlias: options.Variant,
                            PreferredExecutionProvider: options.Provider,
                            RequirePreferredExecutionProvider: true),
                        SourceLanguage: options.SourceLanguage);

                    // Cold run
                    long? coldBefore = TrySampleWorkingSet(sampler);
                    IWorkingSetPeakMonitor coldMonitor = _monitorFactory.Create(sampler, coldBefore);
                    var phases = new BenchmarkPhaseCapture();
                    var coldClock = Stopwatch.StartNew();
                    using (BenchmarkPhaseCapture.Activate(phases))
                    {
                        lastSegments = await engine.TranscribeAsync(request, runToken).ConfigureAwait(false);
                    }
                    coldClock.Stop();
                    long? coldPeak = coldMonitor.Stop();
                    double coldMs = coldClock.Elapsed.TotalMilliseconds;
                    double? audioDuration = wavMeta?.DurationSeconds;
                    coldRun = new PortableRunSample
                    {
                        RunIndex = 0,
                        IsCold = true,
                        WallMilliseconds = coldMs,
                        AudioDurationSeconds = audioDuration,
                        Rtf = audioDuration is > 0 ? coldMs / 1000.0 / audioDuration.Value : null,
                        WorkingSetBeforeBytes = coldBefore,
                        PeakWorkingSetBytes = coldPeak,
                        PhaseMilliseconds = ExtractPhaseTimings(phases),
                    };

                    StageRuntimeExecutionSummary? summary = (engine as IStageRuntimeExecutionReporter)?.LastExecutionSummary;
                    actualProvider = summary?.SelectedProvider;
                    actualVariant = summary?.ModelVariant;
                    bootstrapDetail = summary?.BootstrapDetail;

                    // Strict actual-provider validation: never classify silent fallback as Pass.
                    if (string.IsNullOrWhiteSpace(actualProvider) ||
                        !BenchmarkComparison.ProviderMatches(options.Provider, actualProvider))
                    {
                        outcome = PortableBenchmarkOutcomes.UnintendedFallback;
                        fallbackOccurred = true;
                        failureReason = string.IsNullOrWhiteSpace(actualProvider)
                            ? $"Actual execution provider was not reported for requested provider '{options.Provider}'."
                            : $"Requested provider '{options.Provider}', but actual provider was '{actualProvider}'.";
                    }
                    else
                    {
                        // Warm runs
                        for (int runIndex = 1; runIndex <= warmTarget; runIndex++)
                        {
                            runToken.ThrowIfCancellationRequested();
                            long? before = TrySampleWorkingSet(sampler);
                            IWorkingSetPeakMonitor iterMonitor = _monitorFactory.Create(sampler, before);
                            var iterPhases = new BenchmarkPhaseCapture();
                            var clock = Stopwatch.StartNew();
                            using (BenchmarkPhaseCapture.Activate(iterPhases))
                            {
                                lastSegments = await engine.TranscribeAsync(request, runToken).ConfigureAwait(false);
                            }
                            clock.Stop();
                            long? iterPeak = iterMonitor.Stop();
                            double ms = clock.Elapsed.TotalMilliseconds;
                            warmRuns.Add(new PortableRunSample
                            {
                                RunIndex = runIndex,
                                IsCold = false,
                                WallMilliseconds = ms,
                                AudioDurationSeconds = audioDuration,
                                Rtf = audioDuration is > 0 ? ms / 1000.0 / audioDuration.Value : null,
                                WorkingSetBeforeBytes = before,
                                PeakWorkingSetBytes = iterPeak,
                                PhaseMilliseconds = ExtractPhaseTimings(iterPhases),
                            });
                        }
                    }

                    if (outcome == PortableBenchmarkOutcomes.Pass &&
                        !string.Equals(options.Provider, "cpu", StringComparison.OrdinalIgnoreCase))
                    {
                        if (partitionProfiler is not null)
                        {
                            Trackdub.Inference.Onnx.Diagnostics.OrtPartitionProfileSummary profileSummary =
                                partitionProfiler.CompleteAndAnalyze(requestedEp);
                            if (profileSummary.TotalNodeCount > 0)
                            {
                                partitionCoverageJson = System.Text.Json.JsonSerializer.Serialize(
                                    profileSummary.ToPartitionCoverageMap(),
                                    PortableBenchmarkJson.Options);
                                if (profileSummary.IsPathologicalFallback)
                                {
                                    outcome = PortableBenchmarkOutcomes.UnintendedFallback;
                                    fallbackOccurred = true;
                                    executionVerificationLevel = ExecutionVerificationLevels.PerOperatorPartitionVerified;
                                    failureReason =
                                        $"Pathological EP fallback detected: target={profileSummary.TargetProviderNodeCount}, " +
                                        $"cpu={profileSummary.CpuNodeCount}, memcpy={profileSummary.MemcpyNodeCount} " +
                                        $"({profileSummary.TargetProviderDurationPercent:F1}% duration on {profileSummary.TargetExecutionProviderName}).";
                                }
                                else
                                {
                                    executionVerificationLevel = ExecutionVerificationLevels.PerOperatorPartitionVerified;
                                }
                            }
                            else
                            {
                                executionVerificationLevel = ExecutionVerificationLevels.SelectedProviderOnly;
                                caveats.Add("Execution verified via SelectedProvider only; per-operator EP partition coverage was not profiled.");
                            }
                        }
                        else
                        {
                            executionVerificationLevel = ExecutionVerificationLevels.SelectedProviderOnly;
                            caveats.Add("Execution verified via SelectedProvider only; per-operator EP partition coverage was not profiled.");
                        }
                    }
                    else if (outcome == PortableBenchmarkOutcomes.Pass && !string.IsNullOrWhiteSpace(actualProvider))
                    {
                        executionVerificationLevel = ExecutionVerificationLevels.SelectedProviderOnly;
                    }

                    endGpu = TryReadGpuBytes(gpuReader);
                    long? sampledGpuPeak = gpuPeakMonitor?.Stop();
                    gpuPeakMonitor = null;
                    peakGpu = sampledGpuPeak ?? (preRunGpu.HasValue && endGpu.HasValue ? Math.Max(preRunGpu.Value, endGpu.Value) : endGpu ?? preRunGpu);
                    peakWs = runPeakMonitor.Stop();
                }
            }
            await RunAsrSamplesAsync().ConfigureAwait(false);
        }
        catch (OutOfMemoryException ex)
        {
            outcome = PortableBenchmarkOutcomes.Oom;
            failureReason = ex.Message;
            errorCount++;
        }
        catch (Exception ex) when (ex.Message.Contains("out of memory", StringComparison.OrdinalIgnoreCase) ||
                                   ex.Message.Contains("bad_alloc", StringComparison.OrdinalIgnoreCase))
        {
            outcome = PortableBenchmarkOutcomes.Oom;
            failureReason = $"{ex.GetType().Name}: {ex.Message}";
            errorCount++;
        }
        catch (NotSupportedException ex)
        {
            outcome = PortableBenchmarkOutcomes.Unsupported;
            failureReason = ex.Message;
            errorCount++;
        }
        catch (OperationCanceledException) when (timeoutCts.IsCancellationRequested && !cancellationToken.IsCancellationRequested)
        {
            outcome = PortableBenchmarkOutcomes.Failed;
            failureReason = $"Benchmark timed out after {options.TimeoutSeconds}s.";
            errorCount++;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            outcome = PortableBenchmarkOutcomes.Failed;
            failureReason = $"{ex.GetType().Name}: {ex.Message}";
            errorCount++;
        }
        finally
        {
            watchdog?.Dispose();
            if (gpuPeakMonitor is not null)
            {
                long? stoppedGpu = gpuPeakMonitor.Stop();
                peakGpu ??= stoppedGpu;
            }
            if (runPeakMonitor is not null && !peakWs.HasValue)
            {
                peakWs = runPeakMonitor.Stop();
            }
            scope?.Dispose();
            hostHandle?.Dispose();
        }

        if (!string.IsNullOrWhiteSpace(options.SaveTranscriptPath) &&
            outcome == PortableBenchmarkOutcomes.Pass)
        {
            string txPath = Path.GetFullPath(options.SaveTranscriptPath);
            string? txDir = Path.GetDirectoryName(txPath);
            if (!string.IsNullOrEmpty(txDir))
            {
                Directory.CreateDirectory(txDir);
            }
            string txText = string.Join(' ', lastSegments.Select(s => s.Text).Where(t => !string.IsNullOrWhiteSpace(t)));
            await File.WriteAllTextAsync(txPath, txText, Encoding.UTF8, CancellationToken.None).ConfigureAwait(false);
        }

        long managedAllocated = Math.Max(0, GC.GetTotalAllocatedBytes(precise: false) - allocStart);
        long gen0 = Math.Max(0, GC.CollectionCount(0) - gen0Start);
        long gen1 = Math.Max(0, GC.CollectionCount(1) - gen1Start);
        long gen2 = Math.Max(0, GC.CollectionCount(2) - gen2Start);

        long? engineCacheBytes = MeasureDirectorySizeBytes(effectiveEngineCache);
        PortableLatencySummary latencySummary = BuildLatencySummary(coldRun, warmRuns, wavMeta?.DurationSeconds, outcome == PortableBenchmarkOutcomes.Pass, errorCount);
        PortableQualityEvidence quality = BuildQualityEvidence(lastSegments, referenceTranscript, evalSetId, outcome == PortableBenchmarkOutcomes.Pass);

        Dictionary<string, string> runtimeVersions = BenchmarkRuntimeVersions.Capture();
        runtimeVersions.TryGetValue("Microsoft.ML.OnnxRuntime", out string? ortVersion);
        runtimeVersions.TryGetValue("Microsoft.ML.OnnxRuntimeGenAI", out string? genAiVersion);
        if (genAiVersion is null)
        {
            runtimeVersions.TryGetValue("Microsoft.ML.OnnxRuntimeGenAI.Managed", out genAiVersion);
        }

        string cpuModel = BenchmarkHardwareInfo.GetCpuName();
        long totalRamMb = BenchmarkHardwareInfo.GetTotalMemoryMb();
        string osPlatform = PortableProbeRunner.ResolveOsPlatform();
        string arch = RuntimeInformation.ProcessArchitecture.ToString().ToLowerInvariant();
        string hostId = ResolveHostId(options.HostId, osPlatform, arch, cpuModel, totalRamMb, devices);
        string? runId = options.RunId ??
            (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("TRACKDUB_BENCHMARK_RUN_ID"))
                ? null
                : Environment.GetEnvironmentVariable("TRACKDUB_BENCHMARK_RUN_ID")!.Trim());
        (string? execDeviceKind, string? execDeviceName, int? execDeviceIndex, bool execDeviceAmbiguous) =
            ResolveExecutionDevice(devices, cpuModel, actualProvider, options.Provider);
        if (execDeviceAmbiguous)
        {
            caveats.Add("Multiple candidate accelerators matched the requested provider; actual execution device index was not reported by the engine.");
        }

        string reportedVariant = coldRun is null ? options.Variant ?? "default" : actualVariant ?? "unreported";

        var report = new PortableBenchmarkReport
        {
            ReportId = reportId,
            TimestampUtc = DateTimeOffset.UtcNow,
            GitRevision = PortableProbeRunner.ResolveSourceRevision(),
            Mode = options.Profile,
            Outcome = outcome,
            FailureReason = failureReason,
            Caveats = caveats,
            ModelIdentity = new PortableModelIdentity
            {
                Stage = "asr",
                Family = entry.EngineFamily,
                ModelId = entry.ModelId,
                ModelAlias = options.ModelAlias,
                Revision = entry.Revision,
                ArtifactSha256 = ManifestBenchmarkEntrySelection.ResolveReportedArtifactSha256(
                    entry,
                    reportedVariant),
                Variant = reportedVariant,
                RequestedVariant = options.Variant,
                Precision = reportedVariant switch
                {
                    "unreported" => null,
                    "default" => InferPrecision(null, entry),
                    _ => InferPrecision(reportedVariant, entry),
                },
                Format = entry.EngineFamily.Contains("genai", StringComparison.OrdinalIgnoreCase) ? "onnx-genai" : "onnx",
                ParameterCount = null,
                ArtifactTotalBytes = artifactTotalBytes,
                ArtifactFileCount = artifactFileCount,
                ProvenanceUrl = entry.SourceUrl,
                License = entry.License,
                CommercialAllowed = entry.CommercialAllowed,
                RedistributionAllowed = entry.RedistributionAllowed,
            },
            HardwareRuntime = new PortableHardwareRuntime
            {
                CpuModel = BenchmarkHardwareInfo.GetCpuName(),
                HostId = ResolveHostId(
                    options.HostId,
                    PortableProbeRunner.ResolveOsPlatform(),
                    RuntimeInformation.ProcessArchitecture.ToString().ToLowerInvariant(),
                    BenchmarkHardwareInfo.GetCpuName(),
                    BenchmarkHardwareInfo.GetTotalMemoryMb(),
                    []),
                RunId = options.RunId ??
                    (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("TRACKDUB_BENCHMARK_RUN_ID"))
                        ? null
                        : Environment.GetEnvironmentVariable("TRACKDUB_BENCHMARK_RUN_ID")!.Trim()),
                LogicalProcessors = Environment.ProcessorCount,
                ConfiguredThreads = options.Threads,
                TotalSystemRamMb = BenchmarkHardwareInfo.GetTotalMemoryMb(),
                OsDescription = RuntimeInformation.OSDescription,
                OsPlatform = PortableProbeRunner.ResolveOsPlatform(),
                Architecture = RuntimeInformation.ProcessArchitecture.ToString().ToLowerInvariant(),
                DotNetVersion = Environment.Version.ToString(),
                OnnxRuntimeVersion = ortVersion,
                OnnxRuntimeGenAiVersion = genAiVersion,
                GpuDriverVersion = gpuDriverVersion,
                Devices = devices.Select(d => new PortableDeviceRecord
                {
                    Kind = d.Kind.ToString(),
                    DeviceIndex = d.DeviceIndex,
                    Name = d.AdapterDescription,
                    Vendor = d.VendorName,
                    DedicatedVramMb = d.Kind == DeviceKind.Cpu ? null : d.DedicatedVramMb,
                    SharedMemoryMb = d.Kind == DeviceKind.Cpu ? null : d.SharedMemoryMb,
                    DriverVersion = d.Kind is DeviceKind.DiscreteGpu or DeviceKind.IntegratedGpu ? gpuDriverVersion : null,
                    SupportedProviders = d.SupportedProviders.Select(p => p.ToString()).ToArray(),
                }).ToArray(),
                RequestedProvider = options.Provider,
                ActualProvider = actualProvider,
                ExecutionDeviceName = execDeviceName,
                ExecutionDeviceKind = execDeviceKind,
                ExecutionDeviceIndex = execDeviceIndex,
                ExecutionVerificationLevel = executionVerificationLevel ?? (string.IsNullOrWhiteSpace(actualProvider) ? null : ExecutionVerificationLevels.SelectedProviderOnly),
                BootstrapDetail = bootstrapDetail,
                UnsupportedOps = null,
                PartitionCoverage = partitionCoverageJson,
                FallbackOccurred = fallbackOccurred,
            },
            FixtureIdentity = new PortableFixtureIdentity
            {
                FixtureId = options.FixtureId ?? Path.GetFileNameWithoutExtension(options.FixturePath),
                FileName = Path.GetFileName(options.FixturePath),
                Sha256 = fixtureSha,
                WorkloadSha256 = PortableWorkloadFingerprint.ForAsr(options, fixtureSha, referenceTranscript),
                DurationSeconds = wavMeta?.DurationSeconds,
                SampleRateHz = wavMeta?.SampleRateHz,
                Channels = wavMeta?.Channels,
                SourceLanguage = options.SourceLanguage,
                License = options.FixtureLicense,
            },
            Memory = new PortableMemoryEvidence
            {
                PreRunWorkingSetBytes = preRunWs,
                PeakWorkingSetBytes = peakWs,
                IncrementalWorkingSetBytes = preRunWs.HasValue && peakWs.HasValue ? Math.Max(0, peakWs.Value - preRunWs.Value) : null,
                ManagedAllocatedBytes = managedAllocated,
                Gen0Collections = gen0,
                Gen1Collections = gen1,
                Gen2Collections = gen2,
                PreRunGpuDedicatedBytes = preRunGpu,
                PeakGpuDedicatedBytes = peakGpu,
                IncrementalGpuDedicatedBytes = preRunGpu.HasValue && peakGpu.HasValue ? Math.Max(0, peakGpu.Value - preRunGpu.Value) : null,
                SharedUmaMemoryBytes = null,
                NpuMemoryBytes = null,
                MeasurementScope = "Process-wide working set and GC; isolated single-stage ASR process.",
                SamplingIntervalMs = 25,
                SamplingWarning = runPeakMonitor?.SamplingWarning,
                UnavailableTelemetry = unavailableTelemetry.Distinct(StringComparer.Ordinal).ToArray(),
            },
            Performance = new PortablePerformanceEvidence
            {
                DownloadMilliseconds = downloadMs,
                CacheMode = options.ReuseEngineCache ? "reused" : "isolated",
                EngineCacheSizeBytes = engineCacheBytes,
                ColdRun = coldRun,
                WarmRuns = warmRuns,
                Summary = latencySummary,
            },
            Quality = quality,
        };

        await WriteReportAsync(reportPath, report, CancellationToken.None).ConfigureAwait(false);

        int exitCode = outcome switch
        {
            PortableBenchmarkOutcomes.Pass => 0,
            PortableBenchmarkOutcomes.UnintendedFallback => 2,
            _ => 1,
        };
        return (report, reportPath, exitCode);
    }

    private static PortableLatencySummary BuildLatencySummary(
        PortableRunSample? coldRun,
        IReadOnlyList<PortableRunSample> warmRuns,
        double? audioDurationSeconds,
        bool succeeded,
        int errorCount)
    {
        int warmCount = warmRuns.Count;
        double[] warmMs = warmRuns.Select(w => w.WallMilliseconds).OrderBy(v => v).ToArray();
        double? medianMs = warmCount > 0 ? PercentileCalculator.CalculatePercentile(warmMs, 0.5) : null;
        double? minMs = warmCount > 0 ? warmMs[0] : null;
        double? maxMs = warmCount > 0 ? warmMs[^1] : null;
        double? meanMs = warmCount > 0 ? warmMs.Average() : null;
        bool hasSufficientForPercentiles = warmCount >= PortableBenchmarkJson.MinSamplesForPercentiles;
        double? p50Ms = hasSufficientForPercentiles ? PercentileCalculator.CalculatePercentile(warmMs, 0.50) : null;
        double? p95Ms = hasSufficientForPercentiles ? PercentileCalculator.CalculatePercentile(warmMs, 0.95) : null;
        double? headlineMs = medianMs ?? coldRun?.WallMilliseconds;
        double? rtf = headlineMs is > 0 && audioDurationSeconds is > 0
            ? headlineMs.Value / 1000.0 / audioDurationSeconds.Value
            : null;
        double? throughput = rtf is > 0 ? 1.0 / rtf.Value : null;

        return new PortableLatencySummary
        {
            WarmSampleCount = warmCount,
            ColdMs = coldRun?.WallMilliseconds,
            MedianMs = medianMs,
            MinMs = minMs,
            MaxMs = maxMs,
            MeanMs = meanMs,
            P50Ms = p50Ms,
            P95Ms = p95Ms,
            Rtf = rtf,
            ThroughputAudioSecondsPerWallSecond = throughput,
            SuccessCount = succeeded ? (coldRun is not null ? 1 : 0) + warmCount : 0,
            ErrorCount = errorCount,
        };
    }

    private static PortableQualityEvidence BuildQualityEvidence(
        IReadOnlyList<RecognizedTranscriptSegment> segments,
        string? referenceTranscript,
        string? evalSetId,
        bool succeeded)
    {
        if (!succeeded)
        {
            return new PortableQualityEvidence
            {
                EvalSetId = evalSetId,
                ReferenceSha256 = null,
                WordErrorRate = null,
                CharacterErrorRate = null,
                SegmentCount = null,
                HasTimestamps = null,
                TranscriptLengthChars = null,
            };
        }

        string transcript = string.Join(' ', segments.Select(s => s.Text).Where(t => !string.IsNullOrWhiteSpace(t)));
        bool hasTimestamps = segments.Any(s => s.EndSeconds > s.StartSeconds);

        if (string.IsNullOrWhiteSpace(referenceTranscript))
        {
            return new PortableQualityEvidence
            {
                EvalSetId = evalSetId,
                ReferenceSha256 = null,
                WordErrorRate = null,
                CharacterErrorRate = null,
                SegmentCount = segments.Count,
                HasTimestamps = hasTimestamps,
                TranscriptLengthChars = transcript.Length,
            };
        }

        string refSha = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(referenceTranscript))).ToLowerInvariant();
        return new PortableQualityEvidence
        {
            EvalSetId = evalSetId,
            ReferenceSha256 = refSha,
            WordErrorRate = TextErrorRate.WordErrorRate(referenceTranscript, transcript),
            CharacterErrorRate = TextErrorRate.CharacterErrorRate(referenceTranscript, transcript),
            SegmentCount = segments.Count,
            HasTimestamps = hasTimestamps,
            TranscriptLengthChars = transcript.Length,
        };
    }

    private static async Task<(string? ReferenceTranscript, string? EvalSetId)> ResolveReferenceTranscriptAsync(
        PortableAsrBenchmarkOptions options,
        string fixtureSha,
        CancellationToken cancellationToken)
    {
        if (!string.IsNullOrWhiteSpace(options.ReferenceTranscript))
        {
            return (options.ReferenceTranscript, "inline");
        }
        if (!string.IsNullOrWhiteSpace(options.ReferenceFile) && File.Exists(options.ReferenceFile))
        {
            string text = await File.ReadAllTextAsync(options.ReferenceFile, cancellationToken).ConfigureAwait(false);
            return (text.Trim(), Path.GetFileNameWithoutExtension(options.ReferenceFile));
        }
        if (!string.IsNullOrWhiteSpace(options.QualityEvalSetPath) && File.Exists(options.QualityEvalSetPath))
        {
            try
            {
                string json = await File.ReadAllTextAsync(options.QualityEvalSetPath, cancellationToken).ConfigureAwait(false);
                QualityEvalManifest? manifest = JsonSerializer.Deserialize<QualityEvalManifest>(json, new JsonSerializerOptions
                {
                    PropertyNameCaseInsensitive = true,
                });
                if (manifest?.Fixtures is not null)
                {
                    string manifestDir = Path.GetDirectoryName(Path.GetFullPath(options.QualityEvalSetPath)) ?? ".";
                    foreach (QualityEvalFixture fixture in manifest.Fixtures)
                    {
                        if (string.Equals(fixture.Sha256, fixtureSha, StringComparison.OrdinalIgnoreCase))
                        {
                            return (fixture.ReferenceTranscript, manifest.EvalSetId);
                        }
                        if (!string.IsNullOrWhiteSpace(fixture.AudioPath))
                        {
                            string candidatePath = Path.GetFullPath(Path.Join(manifestDir, fixture.AudioPath));
                            if (File.Exists(candidatePath))
                            {
                                string candidateSha = await ComputeFileSha256Async(candidatePath, cancellationToken).ConfigureAwait(false);
                                if (candidateSha.Equals(fixtureSha, StringComparison.OrdinalIgnoreCase))
                                {
                                    return (fixture.ReferenceTranscript, manifest.EvalSetId);
                                }
                            }
                        }
                    }
                }
            }
            catch (JsonException)
            {
                // Ignore malformed eval manifest; quality metrics stay null.
            }
        }
        return (null, null);
    }

    private static PortableBenchmarkReport BuildMinimalFailureReport(
        Guid reportId,
        PortableAsrBenchmarkOptions options,
        BundledModelManifestEntry? entry,
        string fixtureSha,
        WavFixtureMetadata? wavMeta,
        string outcome,
        string reason) => new()
        {
            ReportId = reportId,
            TimestampUtc = DateTimeOffset.UtcNow,
            GitRevision = PortableProbeRunner.ResolveSourceRevision(),
            Mode = options.Profile,
            Outcome = outcome,
            FailureReason = reason,
            ModelIdentity = new PortableModelIdentity
            {
                Stage = entry?.Task ?? "asr",
                Family = entry?.EngineFamily ?? "unknown",
                ModelId = entry?.ModelId ?? options.ModelAlias,
                ModelAlias = options.ModelAlias,
                Revision = entry?.Revision ?? "unknown",
                ArtifactSha256 = entry is not null && !string.IsNullOrWhiteSpace(entry.Sha256) ? entry.Sha256 : null,
                Variant = options.Variant ?? "default",
                RequestedVariant = options.Variant,
                Precision = entry is null ? null : InferPrecision(options.Variant, entry),
                Format = entry?.EngineFamily.Contains("genai", StringComparison.OrdinalIgnoreCase) == true ? "onnx-genai" : "onnx",
                ParameterCount = null,
                ArtifactTotalBytes = null,
                ArtifactFileCount = null,
                ProvenanceUrl = entry?.SourceUrl ?? string.Empty,
                License = entry?.License ?? "unknown",
                CommercialAllowed = entry?.CommercialAllowed ?? false,
                RedistributionAllowed = entry?.RedistributionAllowed ?? false,
            },
            HardwareRuntime = new PortableHardwareRuntime
            {
                CpuModel = BenchmarkHardwareInfo.GetCpuName(),
                HostId = ResolveHostId(
                    options.HostId,
                    PortableProbeRunner.ResolveOsPlatform(),
                    RuntimeInformation.ProcessArchitecture.ToString().ToLowerInvariant(),
                    BenchmarkHardwareInfo.GetCpuName(),
                    BenchmarkHardwareInfo.GetTotalMemoryMb(),
                    []),
                RunId = options.RunId ??
                    (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("TRACKDUB_BENCHMARK_RUN_ID"))
                        ? null
                        : Environment.GetEnvironmentVariable("TRACKDUB_BENCHMARK_RUN_ID")!.Trim()),
                LogicalProcessors = Environment.ProcessorCount,
                ConfiguredThreads = options.Threads,
                TotalSystemRamMb = BenchmarkHardwareInfo.GetTotalMemoryMb(),
                OsDescription = RuntimeInformation.OSDescription,
                OsPlatform = PortableProbeRunner.ResolveOsPlatform(),
                Architecture = RuntimeInformation.ProcessArchitecture.ToString().ToLowerInvariant(),
                DotNetVersion = Environment.Version.ToString(),
                OnnxRuntimeVersion = null,
                OnnxRuntimeGenAiVersion = null,
                Devices = [],
                BackendId = options.BackendId,
                RequestedProvider = options.Provider,
                ActualProvider = null,
                BootstrapDetail = null,
                UnsupportedOps = null,
                PartitionCoverage = null,
                FallbackOccurred = false,
            },
            FixtureIdentity = new PortableFixtureIdentity
            {
                FixtureId = options.FixtureId ?? Path.GetFileNameWithoutExtension(options.FixturePath),
                FileName = Path.GetFileName(options.FixturePath),
                Sha256 = fixtureSha,
                WorkloadSha256 = PortableWorkloadFingerprint.ForAsr(options, fixtureSha, options.ReferenceTranscript),
                DurationSeconds = wavMeta?.DurationSeconds,
                SampleRateHz = wavMeta?.SampleRateHz,
                Channels = wavMeta?.Channels,
                SourceLanguage = options.SourceLanguage,
                License = options.FixtureLicense,
            },
            Memory = new PortableMemoryEvidence
            {
                MeasurementScope = "Run failed before inference.",
                SamplingIntervalMs = 25,
                UnavailableTelemetry = ["processWorkingSet", "processGpuDedicatedBytes", "sharedUmaMemoryBytes", "npuMemoryBytes"],
            },
            Performance = new PortablePerformanceEvidence
            {
                CacheMode = options.ReuseEngineCache ? "reused" : "isolated",
                Summary = new PortableLatencySummary
                {
                    WarmSampleCount = 0,
                    SuccessCount = 0,
                    ErrorCount = 1,
                },
            },
            Quality = new PortableQualityEvidence(),
        };

    private static string InferPrecision(string? variant, BundledModelManifestEntry entry)
    {
        string token = (variant ?? entry.DefaultBenchmarkEntryPath).ToLowerInvariant();
        if (token.Contains("q4f16", StringComparison.Ordinal)) return "q4f16";
        if (token.Contains("q8f16", StringComparison.Ordinal)) return "q8f16";
        if (token.Contains("int4", StringComparison.Ordinal) || token.Contains("q4", StringComparison.Ordinal) || token.Contains("bnb4", StringComparison.Ordinal)) return "int4";
        if (token.Contains("uint8", StringComparison.Ordinal)) return "uint8";
        if (token.Contains("int8", StringComparison.Ordinal) || token.Contains("q8", StringComparison.Ordinal) || token.Contains("quantized", StringComparison.Ordinal)) return "int8";
        if (token.Contains("fp16", StringComparison.Ordinal)) return "fp16";
        if (token.Contains("bf16", StringComparison.Ordinal)) return "bf16";
        return "fp32";
    }

    private static PortablePhaseTimings? ExtractPhaseTimings(BenchmarkPhaseCapture phases)
    {
        IReadOnlyDictionary<string, double?> snap = phases.SnapshotMilliseconds();
        double? load = snap.GetValueOrDefault("modelLoad") ?? snap.GetValueOrDefault("phase:modelLoad");
        double? init = snap.GetValueOrDefault("sessionInit") ?? snap.GetValueOrDefault("phase:sessionInit");
        double? inf = snap.GetValueOrDefault("inference") ?? snap.GetValueOrDefault("phase:inference");
        return load.HasValue || init.HasValue || inf.HasValue
            ? new PortablePhaseTimings { ModelLoadMs = load, SessionInitMs = init, InferenceMs = inf }
            : null;
    }

    private static (long? Bytes, int? Files) MeasureArtifactFootprint(
        PortableAsrBenchmarkOptions options,
        BundledModelManifestEntry entry)
    {
        try
        {
            string? cacheRoot = options.ModelCacheDirectory ?? Environment.GetEnvironmentVariable("TRACKDUB_MODEL_CACHE");
            if (string.IsNullOrWhiteSpace(cacheRoot))
            {
                return (null, null);
            }

            string modelRoot = Path.Join(cacheRoot, entry.ModelId.Replace('/', Path.DirectorySeparatorChar));
            if (!Directory.Exists(modelRoot))
            {
                return (null, null);
            }

            long totalBytes = 0;
            int count = 0;
            foreach (string file in Directory.EnumerateFiles(modelRoot, "*", SearchOption.AllDirectories))
            {
                totalBytes += new FileInfo(file).Length;
                count++;
            }

            return (totalBytes, count);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return (null, null);
        }
    }

    private static long? MeasureDirectorySizeBytes(string directory)
    {
        try
        {
            if (!Directory.Exists(directory)) return 0;
            long total = 0;
            foreach (string file in Directory.EnumerateFiles(directory, "*", SearchOption.AllDirectories))
            {
                total += new FileInfo(file).Length;
            }
            return total;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    private static long? TrySampleWorkingSet(IWorkingSetSampler sampler)
    {
        try
        {
            long bytes = sampler.CaptureWorkingSetBytes();
            return bytes > 0 ? bytes : null;
        }
        catch (Exception ex) when (TelemetryExceptionFilters.IsWorkingSetSamplingFailure(ex))
        {
            return null;
        }
    }

    private static long? TryReadGpuBytes(IProcessGpuMemoryReader? reader)
    {
        if (reader is null) return null;
        try
        {
            return reader.ReadDedicatedGpuMemoryBytes();
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            return null;
        }
    }

    private static string ResolveHostId(
        string? explicitHostId,
        string osPlatform,
        string arch,
        string cpuModel,
        long totalRamMb,
        IReadOnlyList<DeviceEntry> devices)
    {
        if (!string.IsNullOrWhiteSpace(explicitHostId))
        {
            return explicitHostId.Trim();
        }
        string? envHostId = Environment.GetEnvironmentVariable("TRACKDUB_BENCHMARK_HOST_ID");
        if (!string.IsNullOrWhiteSpace(envHostId))
        {
            return envHostId.Trim();
        }

        string sortedDevices = string.Join(';', devices
            .Where(d => d.Kind != DeviceKind.Cpu)
            .OrderBy(d => d.Kind.ToString(), StringComparer.OrdinalIgnoreCase)
            .ThenBy(d => d.DeviceIndex)
            .Select(d => $"{d.Kind}:{d.AdapterDescription}"));
        string raw = $"{osPlatform}|{arch}|{Environment.MachineName}|{cpuModel}|{totalRamMb}|{sortedDevices}";
        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(raw));
        return Convert.ToHexString(hash)[..16].ToLowerInvariant();
    }

    internal static (string? Kind, string? Name, int? Index, bool Ambiguous) ResolveExecutionDevice(
        IReadOnlyList<DeviceEntry> devices,
        string cpuModel,
        string? actualProvider,
        string? requestedProvider)
    {
        string provider = !string.IsNullOrWhiteSpace(actualProvider) ? actualProvider : (requestedProvider ?? "cpu");
        if (string.Equals(provider, "cpu", StringComparison.OrdinalIgnoreCase))
        {
            DeviceEntry? cpu = devices.FirstOrDefault(d => d.Kind == DeviceKind.Cpu);
            return ("Cpu", cpu?.AdapterDescription ?? cpuModel, cpu?.DeviceIndex ?? 0, false);
        }

        List<DeviceEntry> candidates = devices
            .Where(d => d.Kind != DeviceKind.Cpu &&
                        d.SupportedProviders.Any(p => BenchmarkComparison.ProviderMatches(provider, p.ToString())))
            .ToList();

        if (candidates.Count > 1 &&
            (provider.Contains("cuda", StringComparison.OrdinalIgnoreCase) ||
             provider.Contains("tensorrt", StringComparison.OrdinalIgnoreCase)))
        {
            string? visible = Environment.GetEnvironmentVariable("CUDA_VISIBLE_DEVICES")?.Trim();
            if (int.TryParse(visible, out int visibleIdx) && visibleIdx >= 0)
            {
                DeviceEntry? pinned = candidates.FirstOrDefault(d => d.DeviceIndex == visibleIdx);
                if (pinned is not null)
                {
                    return (pinned.Kind.ToString(), pinned.AdapterDescription, pinned.DeviceIndex, false);
                }
            }
        }

        if (candidates.Count == 1)
        {
            DeviceEntry match = candidates[0];
            return (match.Kind.ToString(), match.AdapterDescription, match.DeviceIndex, false);
        }

        if (candidates.Count > 1)
        {
            return (null, null, null, true);
        }

        return (null, null, null, false);
    }

    private static string ResolveReportPath(string outputPath, Guid reportId)
    {
        string full = Path.GetFullPath(outputPath);
        if (full.EndsWith(".json", StringComparison.OrdinalIgnoreCase))
        {
            return full;
        }
        return Path.Join(full, $"asr-bench-{reportId:N}.json");
    }

    private static async Task<string> ComputeFileSha256Async(string path, CancellationToken cancellationToken)
    {
        await using FileStream stream = File.OpenRead(path);
        byte[] hash = await SHA256.HashDataAsync(stream, cancellationToken).ConfigureAwait(false);
        return Convert.ToHexString(hash).ToLowerInvariant();
    }

    private static async Task WriteReportAsync(string path, PortableBenchmarkReport report, CancellationToken cancellationToken)
    {
        string json = JsonSerializer.Serialize(report, PortableBenchmarkJson.Options);
        await File.WriteAllTextAsync(path, json, cancellationToken).ConfigureAwait(false);
    }

    private sealed class ScopedEnvVar : IDisposable
    {
        private readonly string _name;
        private readonly string _value;
        private readonly string? _previous;

        public ScopedEnvVar(string name, string value)
        {
            _name = name;
            _value = value;
            _previous = Environment.GetEnvironmentVariable(name);
            Environment.SetEnvironmentVariable(name, value);
        }

        public void Apply() => Environment.SetEnvironmentVariable(_name, _value);

        public void Dispose() => Environment.SetEnvironmentVariable(_name, _previous);
    }
}
