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

public sealed record PortableStageBenchmarkOptions
{
    public const string DefaultText =
        "The train leaves at noon. Please bring the blue bag. We will meet near the station.";

    public required string Stage { get; init; }
    public required string ModelAlias { get; init; }
    public string? Variant { get; init; }
    public string BackendId { get; init; } = RuntimeBackendIds.Onnx;
    public string Provider { get; init; } = "cpu";
    public string RequestedAcceleration { get; init; } = "automatic";
    public string? EvidenceClass { get; init; }
    public string? HostEligibility { get; init; }
    public double MaxCacheGb { get; init; } = AppleWorkerConstants.DefaultMaxCacheGb;
    public string? ReferenceRttmPath { get; init; }
    public IReadOnlyList<DiarizationTurn>? ReferenceTurns { get; init; }
    public string Profile { get; init; } = "quick";
    public int? WarmRuns { get; init; }
    public required string OutputPath { get; init; }
    public string? FixturePath { get; init; }
    public string? ExpectedFixtureSha256 { get; init; }
    public string? FixtureId { get; init; }
    public string? FixtureLicense { get; init; }
    public string? Text { get; init; }
    public string? ReferenceText { get; init; }
    public string? ReferenceAudioPath { get; init; }
    public string? VoiceId { get; init; }
    public string? SourceLanguage { get; init; }
    public string TargetLanguage { get; init; } = "es";
    public string? ModelDirectory { get; init; }
    public string? ModelCacheDirectory { get; init; }
    public string? EngineCacheDirectory { get; init; }
    public bool Acquire { get; init; }
    public int TimeoutSeconds { get; init; } = 600;
    public int? Threads { get; init; }
    public string? HostId { get; init; }
    public string? RunId { get; init; }
    public bool AcceptTrtRtxLicense { get; init; }
    public bool AllowNativeCudaWindows { get; init; }
    public bool GrantVoiceCloningConsent { get; init; }
    public bool EnableProcessWatchdog { get; init; }
    public bool ShowHelp { get; init; }

    private bool IsQwenCustomVoice => ModelAlias.Contains("customvoice", StringComparison.OrdinalIgnoreCase);

    internal string EffectiveVoiceId => VoiceId ?? (IsQwenCustomVoice ? "ryan" : "af_heart");

    /// <summary>Runtime default for text stages; fixture reports keep <see cref="SourceLanguage"/> unset unless CLI provided it.</summary>
    internal string TextStageSourceLanguage => SourceLanguage ?? "en";

    internal bool UsesVoiceCloneReference =>
        !IsQwenCustomVoice && !string.IsNullOrWhiteSpace(ReferenceAudioPath) && File.Exists(ReferenceAudioPath);

    internal string DubbedAudioPath => !string.IsNullOrWhiteSpace(ReferenceAudioPath)
        ? Path.GetFullPath(ReferenceAudioPath)
        : Path.Join(AppContext.BaseDirectory, "fixtures", "source.wav");

    public static readonly IReadOnlySet<string> SupportedStages =
        new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "translation",
            "separation",
            "tts",
            "vad",
            "diarization",
            "text-refinement",
            "speech-enhancement",
            "overlap-rescue",
            "forced-alignment",
            "face-detection",
            "face-landmarks",
            "lip-synthesis",
        };

    public const string Usage =
        "stage-bench --stage <translation|separation|tts|vad|diarization|text-refinement|speech-enhancement|overlap-rescue|forced-alignment|face-detection|face-landmarks|lip-synthesis> " +
        "--model <alias> --output <report.json|dir> [--variant <alias>] " +
        "[--provider <cpu|cuda|directml|...>] [--profile smoke|quick|full] [--warm-runs <n>] " +
        "[--fixture <path.wav|path.mp4>] [--sha256 <64-hex>] [--fixture-id <id>] [--fixture-license <str>] " +
        "[--text <str>] [--reference-text <str>] [--reference-audio <path.wav>] [--voice-id <id>] " +
        "[--source-language <code>] [--target-language <code>] " +
        "[--model-directory <dir>] [--model-cache-directory <dir>] [--engine-cache-directory <dir>] " +
        "[--acquire] [--timeout-seconds <n>] [--threads <n>] [--host-id <id>] [--run-id <id>] " +
        "[--accept-trt-rtx-license] [--allow-native-cuda-windows] [--grant-voice-cloning-consent]";

    public static bool TryParse(
        IReadOnlyList<string> args,
        TextWriter error,
        out PortableStageBenchmarkOptions? options)
    {
        options = null;
        if (args.Count == 0 || args[0] is "--help" or "-h")
        {
            options = new PortableStageBenchmarkOptions
            {
                Stage = string.Empty,
                ModelAlias = string.Empty,
                OutputPath = string.Empty,
                ShowHelp = true,
            };
            return args.Count > 0;
        }

        string? stage = null;
        string? modelAlias = null;
        string? variant = null;
        string backendId = RuntimeBackendIds.Onnx;
        string provider = "cpu";
        string requestedAcceleration = "automatic";
        string? evidenceClass = null;
        string? hostEligibility = null;
        double maxCacheGb = AppleWorkerConstants.DefaultMaxCacheGb;
        string? referenceRttmPath = null;
        string profile = "quick";
        int? warmRuns = null;
        string? outputPath = null;
        string? fixturePath = null;
        string? sha256 = null;
        string? fixtureId = null;
        string? fixtureLicense = null;
        string? text = null;
        string? referenceText = null;
        string? referenceAudio = null;
        string? voiceId = null;
        string? sourceLanguage = null;
        string targetLanguage = "es";
        string? modelDirectory = null;
        string? modelCacheDirectory = null;
        string? engineCacheDirectory = null;
        bool acquire = false;
        int timeoutSeconds = 600;
        int? threads = null;
        string? hostId = null;
        string? runId = null;
        bool acceptTrtRtxLicense = false;
        bool allowNativeCudaWindows = false;
        bool grantVoiceCloningConsent = false;

        for (int i = 0; i < args.Count; i++)
        {
            string arg = args[i];
            if (arg is "--help" or "-h")
            {
                options = new PortableStageBenchmarkOptions
                {
                    Stage = string.Empty,
                    ModelAlias = string.Empty,
                    OutputPath = string.Empty,
                    ShowHelp = true,
                };
                return true;
            }
            if (arg is "--acquire") { acquire = true; continue; }
            if (arg is "--accept-trt-rtx-license") { acceptTrtRtxLicense = true; continue; }
            if (arg is "--allow-native-cuda-windows") { allowNativeCudaWindows = true; continue; }
            if (arg is "--grant-voice-cloning-consent") { grantVoiceCloningConsent = true; continue; }
            if (i + 1 >= args.Count)
            {
                error.WriteLine($"Missing value for {arg}.");
                return false;
            }
            string value = args[++i];
            switch (arg)
            {
                case "--stage": stage = value.Trim().ToLowerInvariant(); break;
                case "--model": modelAlias = value.Trim(); break;
                case "--variant": variant = string.IsNullOrWhiteSpace(value) ? null : value.Trim(); break;
                case "--backend": backendId = value.Trim().ToLowerInvariant(); break;
                case "--provider": provider = value; break;
                case "--acceleration": requestedAcceleration = value.Trim().ToLowerInvariant(); break;
                case "--evidence-class": evidenceClass = value.Trim(); break;
                case "--host-eligibility": hostEligibility = value.Trim(); break;
                case "--max-cache-gb":
                    if (!double.TryParse(value, System.Globalization.CultureInfo.InvariantCulture, out maxCacheGb) || maxCacheGb <= 0)
                    {
                        error.WriteLine($"Invalid --max-cache-gb '{value}'.");
                        return false;
                    }
                    break;
                case "--reference-rttm": referenceRttmPath = value; break;
                case "--profile": profile = value.Trim().ToLowerInvariant(); break;
                case "--warm-runs":
                    if (!int.TryParse(value, out int pw) || pw < 0)
                    {
                        error.WriteLine($"Invalid --warm-runs '{value}'.");
                        return false;
                    }
                    warmRuns = pw;
                    break;
                case "--output": outputPath = value; break;
                case "--fixture": fixturePath = value; break;
                case "--sha256": sha256 = value; break;
                case "--fixture-id": fixtureId = value; break;
                case "--fixture-license": fixtureLicense = value; break;
                case "--text": text = value; break;
                case "--reference-text": referenceText = value; break;
                case "--reference-audio": referenceAudio = value; break;
                case "--voice-id": voiceId = value; break;
                case "--source-language": sourceLanguage = value; break;
                case "--target-language": targetLanguage = value; break;
                case "--model-directory": modelDirectory = value; break;
                case "--model-cache-directory": modelCacheDirectory = value; break;
                case "--engine-cache-directory": engineCacheDirectory = value; break;
                case "--timeout-seconds":
                    if (!int.TryParse(value, out timeoutSeconds) || timeoutSeconds <= 0)
                    {
                        error.WriteLine($"Invalid --timeout-seconds '{value}'.");
                        return false;
                    }
                    break;
                case "--threads":
                    if (!int.TryParse(value, out int pt) || pt <= 0)
                    {
                        error.WriteLine($"Invalid --threads '{value}'.");
                        return false;
                    }
                    threads = pt;
                    break;
                case "--host-id": hostId = value; break;
                case "--run-id": runId = value; break;
                default:
                    error.WriteLine($"Unknown option '{arg}'.");
                    return false;
            }
        }

        if (string.IsNullOrWhiteSpace(stage) || !SupportedStages.Contains(stage))
        {
            error.WriteLine($"--stage must be one of: {string.Join(", ", SupportedStages.Order())}.");
            return false;
        }
        if (string.IsNullOrWhiteSpace(modelAlias))
        {
            error.WriteLine("--model is required.");
            return false;
        }
        if (string.IsNullOrWhiteSpace(outputPath))
        {
            error.WriteLine("--output is required.");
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
        if (stage is "separation" or "vad" or "diarization" or "speech-enhancement" or "overlap-rescue"
            or "forced-alignment" or "face-detection" or "face-landmarks" or "lip-synthesis"
            && string.IsNullOrWhiteSpace(fixturePath))
        {
            error.WriteLine($"--fixture <path> is required for stage '{stage}'.");
            return false;
        }

        options = new PortableStageBenchmarkOptions
        {
            Stage = stage,
            ModelAlias = modelAlias,
            Variant = variant,
            BackendId = backendId,
            Provider = ExecutionProviderTokens.ToCanonicalTag(parsedProvider),
            RequestedAcceleration = requestedAcceleration,
            EvidenceClass = evidenceClass,
            HostEligibility = hostEligibility,
            MaxCacheGb = maxCacheGb,
            ReferenceRttmPath = referenceRttmPath,
            Profile = profile,
            WarmRuns = warmRuns,
            OutputPath = outputPath,
            FixturePath = fixturePath,
            ExpectedFixtureSha256 = sha256?.ToLowerInvariant(),
            FixtureId = fixtureId,
            FixtureLicense = fixtureLicense,
            Text = text,
            ReferenceText = referenceText,
            ReferenceAudioPath = referenceAudio,
            VoiceId = voiceId,
            SourceLanguage = sourceLanguage,
            TargetLanguage = targetLanguage,
            ModelDirectory = modelDirectory,
            ModelCacheDirectory = modelCacheDirectory,
            EngineCacheDirectory = engineCacheDirectory,
            Acquire = acquire,
            TimeoutSeconds = timeoutSeconds,
            Threads = threads,
            HostId = string.IsNullOrWhiteSpace(hostId) ? null : hostId.Trim(),
            RunId = string.IsNullOrWhiteSpace(runId) ? null : runId.Trim(),
            AcceptTrtRtxLicense = acceptTrtRtxLicense,
            AllowNativeCudaWindows = allowNativeCudaWindows,
            GrantVoiceCloningConsent = grantVoiceCloningConsent,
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

    public RuntimeStage? ToRuntimeStage() => Stage switch
    {
        "translation" => RuntimeStage.Translation,
        "separation" => RuntimeStage.Separation,
        "tts" => RuntimeStage.Tts,
        "vad" => RuntimeStage.Vad,
        "diarization" => RuntimeStage.Diarization,
        "text-refinement" => RuntimeStage.TextRefinement,
        "speech-enhancement" => RuntimeStage.SpeechEnhancement,
        "overlap-rescue" => RuntimeStage.OverlapRescue,
        "lip-synthesis" => RuntimeStage.LipSynthesis,
        "forced-alignment" or "face-detection" or "face-landmarks" => null,
        _ => throw new NotSupportedException($"Unsupported stage '{Stage}'."),
    };
}

/// <summary>
/// Portable multi-stage benchmark runner covering translation, separation (SAM-Audio / Spleeter),
/// TTS (Kokoro / CosyVoice / Chatterbox / Qwen3-TTS), VAD, diarization, and text refinement.
/// Emits canonical <see cref="PortableBenchmarkReport"/> JSON compatible with <see cref="CatalogMatrixGenerator"/>.
/// </summary>
public sealed partial class PortableStageBenchmarkRunner
{
    private readonly IAppleWorkerClient? _appleWorkerClient;

    public PortableStageBenchmarkRunner(IAppleWorkerClient? appleWorkerClient = null)
    {
        _appleWorkerClient = appleWorkerClient;
    }

    public static async Task<int> RunCliAsync(
        string[] args,
        TextWriter output,
        TextWriter error,
        CancellationToken cancellationToken)
    {
        if (!PortableStageBenchmarkOptions.TryParse(args, error, out PortableStageBenchmarkOptions? options) || options is null)
        {
            error.WriteLine(PortableStageBenchmarkOptions.Usage);
            return 1;
        }
        if (options.ShowHelp)
        {
            output.WriteLine(PortableStageBenchmarkOptions.Usage);
            return 0;
        }

        var runner = new PortableStageBenchmarkRunner();
        (PortableBenchmarkReport report, string reportPath, int exitCode) =
            await runner.RunAsync(options with { EnableProcessWatchdog = true }, output, cancellationToken).ConfigureAwait(false);

        output.WriteLine($"stage-bench [{report.Outcome}] {report.ModelIdentity.Stage}/{report.ModelIdentity.ModelAlias} ({report.HardwareRuntime.RequestedProvider} -> {report.HardwareRuntime.ActualProvider ?? "none"})");
        if (report.Performance.Summary.ColdMs.HasValue)
        {
            output.WriteLine($"  Cold: {report.Performance.Summary.ColdMs:F1} ms | Warm median: {report.Performance.Summary.MedianMs?.ToString("F1") ?? "n/a"} ms ({report.Performance.Summary.WarmSampleCount} warm) | P95: {report.Performance.Summary.P95Ms?.ToString("F1") ?? "null"} ms | RTF: {report.Performance.Summary.Rtf?.ToString("F3") ?? "n/a"}");
        }
        if (report.Quality.ChrF.HasValue)
        {
            output.WriteLine($"  chrF: {report.Quality.ChrF:F2}");
        }
        if (!string.IsNullOrWhiteSpace(report.FailureReason))
        {
            error.WriteLine($"  Reason: {report.FailureReason}");
        }
        output.WriteLine($"  Report written to: {reportPath}");
        return exitCode;
    }

    internal async Task<(PortableBenchmarkReport Report, string ReportPath, int ExitCode)> RunAsync(
        PortableStageBenchmarkOptions options,
        TextWriter output,
        CancellationToken cancellationToken)
    {
        Guid reportId = Guid.NewGuid();
        string reportPath = ResolveReportPath(options.OutputPath, reportId);
        string reportDir = Path.GetDirectoryName(reportPath)!;
        Directory.CreateDirectory(reportDir);

        using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        CancellationToken runToken = timeoutCts.Token;

        if (string.Equals(options.BackendId, RuntimeBackendIds.AppleNative, StringComparison.OrdinalIgnoreCase))
        {
            return await RunAppleNativeAsync(reportId, reportPath, options, runToken).ConfigureAwait(false);
        }

        if (string.Equals(options.BackendId, OpenVinoRuntimePlanContributor.Id, StringComparison.OrdinalIgnoreCase))
        {
            PortableBenchmarkReport unsupported = BuildMinimalFailure(reportId, options, null, string.Empty, null,
                PortableBenchmarkOutcomes.Unsupported, "Native OpenVINO stage evidence is currently available only through asr-bench.");
            await WriteReportAsync(reportPath, unsupported).ConfigureAwait(false);
            return (unsupported, reportPath, 1);
        }

        if (!BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? manifestError) || registry is null)
        {
            PortableBenchmarkReport fail = BuildMinimalFailure(reportId, options, null, string.Empty, null,
                PortableBenchmarkOutcomes.Failed, manifestError ?? "Bundled model manifest unavailable.");
            await WriteReportAsync(reportPath, fail).ConfigureAwait(false);
            return (fail, reportPath, 1);
        }

        BundledModelManifestEntry? entry = registry.TryResolve(options.ModelAlias, out BundledModelManifestResolution? res) && res is not null
            ? res.Entry
            : registry.Entries.FirstOrDefault(e => string.Equals(e.ModelId, options.ModelAlias, StringComparison.OrdinalIgnoreCase));
        if (entry is null)
        {
            PortableBenchmarkReport fail = BuildMinimalFailure(reportId, options, null, string.Empty, null,
                PortableBenchmarkOutcomes.Unsupported, $"Unknown model alias '{options.ModelAlias}' in bundled manifest.");
            await WriteReportAsync(reportPath, fail).ConfigureAwait(false);
            return (fail, reportPath, 1);
        }

        string fixtureSha;
        WavFixtureMetadata? wavMeta = null;
        string fixtureName;
        if (!string.IsNullOrWhiteSpace(options.FixturePath))
        {
            if (!File.Exists(options.FixturePath))
            {
                PortableBenchmarkReport fail = BuildMinimalFailure(reportId, options, entry, string.Empty, null,
                    PortableBenchmarkOutcomes.Failed, $"Fixture not found: {Path.GetFileName(options.FixturePath)}");
                await WriteReportAsync(reportPath, fail).ConfigureAwait(false);
                return (fail, reportPath, 1);
            }
            fixtureSha = await ComputeFileSha256Async(options.FixturePath, runToken).ConfigureAwait(false);
            fixtureName = Path.GetFileName(options.FixturePath);
            PortableWavHeaderReader.TryRead(options.FixturePath, out wavMeta);
            if (options.ExpectedFixtureSha256 is not null &&
                !fixtureSha.Equals(options.ExpectedFixtureSha256, StringComparison.OrdinalIgnoreCase))
            {
                PortableBenchmarkReport fail = BuildMinimalFailure(reportId, options, entry, fixtureSha, wavMeta,
                    PortableBenchmarkOutcomes.Failed,
                    $"Fixture SHA-256 mismatch: expected {options.ExpectedFixtureSha256}, actual {fixtureSha}.");
                await WriteReportAsync(reportPath, fail).ConfigureAwait(false);
                return (fail, reportPath, 1);
            }
        }
        else
        {
            string effectiveText = options.Text ?? PortableStageBenchmarkOptions.DefaultText;
            fixtureSha = Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(effectiveText))).ToLowerInvariant();
            fixtureName = "inline-text";
        }

        if (!ExecutionProviderTokens.TryParse(options.Provider, out ExecutionProviderKind requestedEp))
        {
            PortableBenchmarkReport fail = BuildMinimalFailure(reportId, options, entry, fixtureSha, wavMeta,
                PortableBenchmarkOutcomes.Unsupported, $"Unknown provider '{options.Provider}'.");
            await WriteReportAsync(reportPath, fail).ConfigureAwait(false);
            return (fail, reportPath, 1);
        }

        string effectiveEngineCache = options.EngineCacheDirectory
            ?? Environment.GetEnvironmentVariable(TrackdubStoragePathResolver.EngineCacheRootEnvironmentVariable)
            ?? Path.Join(reportDir, $"engine-cache-{reportId:N}");
        Directory.CreateDirectory(effectiveEngineCache);

        string tempOutDir = Path.Join(reportDir, $"stage-work-{reportId:N}");
        Directory.CreateDirectory(tempOutDir);

        using var envCacheScope = new ScopedEnvVar(TrackdubStoragePathResolver.EngineCacheRootEnvironmentVariable, effectiveEngineCache);
        using var envThreadScope = options.Threads.HasValue
            ? new ScopedEnvVar("OMP_NUM_THREADS", options.Threads.Value.ToString(System.Globalization.CultureInfo.InvariantCulture))
            : null;

        IReadOnlyList<DeviceEntry> devices = await PortableProbeRunner.EnumerateDevicesBestEffortAsync(runToken).ConfigureAwait(false);
        string? gpuDriverVersion = null;
        try
        {
            HardwareProfile profile = await new MachineHardwareProfileProvider().GetCurrentAsync(runToken).ConfigureAwait(false);
            gpuDriverVersion = profile.GpuDriverVersion;
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            // Optional diagnostic metadata.
        }

        int warmTarget = options.ResolveWarmRunCount();
        var caveats = new List<string>();
        if (options.Profile == "smoke")
        {
            caveats.Add("Smoke test verifies compatibility only, not optimal performance.");
        }
        else if (warmTarget < PortableBenchmarkJson.MinSamplesForPercentiles)
        {
            caveats.Add($"Warm sample count ({warmTarget}) is screening evidence; p95 is reported as null until >= {PortableBenchmarkJson.MinSamplesForPercentiles} warm samples are collected.");
        }

        double? downloadMs = null;
        long? preRunWs = null;
        long? peakWs = null;
        long? preRunGpu = null;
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
        double? qualityChrF = null;
        double? refDuration = wavMeta?.DurationSeconds;
        int errorCount = 0;
        string? generatedOutputText = null;

        IDisposable StartWatchdog() => PortableProcessWatchdog.Start(
            options.EnableProcessWatchdog,
            options.TimeoutSeconds,
            reportPath,
            options.Profile,
            options.Stage,
            options.ModelAlias,
            options.Variant,
            options.Provider);

        IDisposable? watchdog = null;
        using Trackdub.Inference.Onnx.Diagnostics.OrtPartitionProfileCollector? partitionProfiler =
            requestedEp is ExecutionProviderKind.Cpu
                ? null
                : Trackdub.Inference.Onnx.Diagnostics.OrtPartitionProfileCollector.BeginScope();

        HeadlessDubbingHost? host = null;
        IServiceScope? scope = null;
        IWorkingSetPeakMonitor? runPeakMonitor = null;
        GpuPeakMonitor? gpuPeakMonitor = null;
        var unavailableTelemetry = new List<string>();

        try
        {
            var pins = new Dictionary<string, ExecutionProviderKind>();
            if (options.ToRuntimeStage() is RuntimeStage runtimeStage)
            {
                pins[runtimeStage.ToString()] = requestedEp;
            }
            bool acceptTrtRtx = options.AcceptTrtRtxLicense ||
                string.Equals(Environment.GetEnvironmentVariable("TRACKDUB_ACCEPT_NVIDIA_TENSORRT_RTX_LICENSE"), "1", StringComparison.OrdinalIgnoreCase);
            // Host setup makes native GPU calls, so it needs its own hard deadline.
            watchdog = StartWatchdog();

            host = HeadlessDubbingHost.Create(new HeadlessTrackdubOptions
            {
                ModelDirectory = options.ModelDirectory,
                ModelCacheDirectory = options.ModelCacheDirectory,
                HardwareOverrides = pins,
                RequirePreferredExecutionProviders = true,
                NvidiaTensorRtRtxLicenseAccepted = acceptTrtRtx,
                AllowNativeCudaTensorRtOnWindows = options.AllowNativeCudaWindows,
            });
            scope = host.Services.CreateScope();
            _ = scope.ServiceProvider.GetService<Trackdub.Inference.Onnx.ExecutionProviders.IExecutionProviderBootstrapper>();
            var sampler = scope.ServiceProvider.GetRequiredService<IWorkingSetSampler>();
            var gpuReader = scope.ServiceProvider.GetService<IProcessGpuMemoryReader>();
            var downloader = scope.ServiceProvider.GetService<IModelDownloadOrchestrator>();

            if (options.Acquire && downloader is not null)
            {
                watchdog.Dispose();
                watchdog = null;
                using var downloadCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
                downloadCts.CancelAfter(TimeSpan.FromSeconds(Math.Max(1800, options.TimeoutSeconds * 6)));
                string? variantToAcquire = ResolvePreferredVariantForAcquire(options, entry, requestedEp);
                output.WriteLine($"Acquiring {entry.ModelId} (variant: {variantToAcquire ?? "default"})...");
                var dlClock = Stopwatch.StartNew();
                ModelDownloadResult dlResult = await downloader.DownloadAsync(
                    entry.ModelId,
                    variantToAcquire,
                    progress: null,
                    downloadCts.Token).ConfigureAwait(false);
                dlClock.Stop();
                downloadMs = dlClock.Elapsed.TotalMilliseconds;
                if (!dlResult.Success)
                {
                    outcome = PortableBenchmarkOutcomes.Failed;
                    failureReason = $"Model acquisition failed: {dlResult.FailureReason ?? dlResult.NewState.ToString()}";
                    errorCount++;
                }

                // face-landmarks delegates primary face detection to blaze-face-full-range.
                if (outcome == PortableBenchmarkOutcomes.Pass &&
                    string.Equals(options.Stage, "face-landmarks", StringComparison.OrdinalIgnoreCase))
                {
                    output.WriteLine("Acquiring prerequisite detector blaze-face-full-range...");
                    if (registry.TryResolve("blaze-face-full-range", out BundledModelManifestResolution? detRes) && detRes is not null)
                    {
                        ModelDownloadResult detDl = await downloader.DownloadAsync(
                            detRes.Entry.ModelId,
                            null,
                            progress: null,
                            downloadCts.Token).ConfigureAwait(false);
                        if (!detDl.Success)
                        {
                            outcome = PortableBenchmarkOutcomes.Failed;
                            failureReason = $"Prerequisite blaze-face-full-range download failed: {detDl.FailureReason ?? detDl.NewState.ToString()}";
                            errorCount++;
                        }
                    }
                }
            }

            // Bound model load + inference (not model acquisition) with --timeout-seconds and watchdog.
            timeoutCts.CancelAfter(TimeSpan.FromSeconds(Math.Max(1, options.TimeoutSeconds)));
            watchdog ??= StartWatchdog();

            async Task RunStageSamplesAsync()
            {
                if (outcome == PortableBenchmarkOutcomes.Pass)
                {
                    preRunWs = sampler.CaptureWorkingSetBytes();
                    preRunGpu = TryReadGpuBytes(gpuReader);
                    if (!preRunGpu.HasValue) unavailableTelemetry.Add("processGpuDedicatedBytes");
                    unavailableTelemetry.Add("sharedUmaMemoryBytes");
                    unavailableTelemetry.Add("npuMemoryBytes");
                    runPeakMonitor = new WorkingSetPeakMonitorFactory().Create(sampler, preRunWs);
                    if (gpuReader is not null) gpuPeakMonitor = new GpuPeakMonitor(gpuReader, preRunGpu);

                    (Func<CancellationToken, Task<(StageRuntimeExecutionSummary? Summary, string? OutputText, double? OutputDurationSec)>> runAction, double? inputDuration) =
                        BuildStageAction(scope.ServiceProvider, options, wavMeta, tempOutDir);
                    refDuration = inputDuration;

                    // Cold run
                    var coldClock = Stopwatch.StartNew();
                    (StageRuntimeExecutionSummary? summary, string? outputText, double? outDur) =
                        await runAction(runToken).ConfigureAwait(false);
                    generatedOutputText = outputText;
                    coldClock.Stop();
                    double coldMs = coldClock.Elapsed.TotalMilliseconds;
                    double? effectiveDur = refDuration ?? outDur;
                    actualProvider = summary?.SelectedProvider;
                    actualVariant = summary?.ModelVariant;
                    bootstrapDetail = summary?.BootstrapDetail;

                    coldRun = new PortableRunSample
                    {
                        RunIndex = 0,
                        IsCold = true,
                        WallMilliseconds = coldMs,
                        AudioDurationSeconds = effectiveDur,
                        Rtf = effectiveDur is > 0 ? coldMs / 1000.0 / effectiveDur.Value : null,
                        WorkingSetBeforeBytes = preRunWs,
                    };

                    if (string.IsNullOrWhiteSpace(actualProvider) ||
                        !BenchmarkComparison.ProviderMatches(options.Provider, actualProvider))
                    {
                        // On CPU-only requested runs without reporter summary, report honest fallback/missing telemetry.
                        outcome = PortableBenchmarkOutcomes.UnintendedFallback;
                        fallbackOccurred = true;
                        failureReason = string.IsNullOrWhiteSpace(actualProvider)
                            ? $"Actual execution provider was not reported for requested provider '{options.Provider}'."
                            : $"Requested provider '{options.Provider}', but actual provider was '{actualProvider}'.";
                    }
                    else
                    {
                        if (options.Stage == "translation" &&
                            !string.IsNullOrWhiteSpace(options.ReferenceText) &&
                            !string.IsNullOrWhiteSpace(outputText))
                        {
                            qualityChrF = ComputeChrF(outputText, options.ReferenceText);
                        }

                        for (int i = 1; i <= warmTarget; i++)
                        {
                            runToken.ThrowIfCancellationRequested();
                            var clock = Stopwatch.StartNew();
                            (_, outputText, outDur) = await runAction(runToken).ConfigureAwait(false);
                            generatedOutputText = outputText;
                            clock.Stop();
                            double ms = clock.Elapsed.TotalMilliseconds;
                            double? dur = refDuration ?? outDur;
                            warmRuns.Add(new PortableRunSample
                            {
                                RunIndex = i,
                                IsCold = false,
                                WallMilliseconds = ms,
                                AudioDurationSeconds = dur,
                                Rtf = dur is > 0 ? ms / 1000.0 / dur.Value : null,
                            });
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
                    }

                    long? endGpu = TryReadGpuBytes(gpuReader);
                    long? sampledGpuPeak = gpuPeakMonitor?.Stop();
                    gpuPeakMonitor = null;
                    peakGpu = sampledGpuPeak ?? (preRunGpu.HasValue && endGpu.HasValue ? Math.Max(preRunGpu.Value, endGpu.Value) : endGpu ?? preRunGpu);
                    peakWs = runPeakMonitor.Stop();
                }
            }
            await RunStageSamplesAsync().ConfigureAwait(false);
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
            if (gpuPeakMonitor is not null) peakGpu ??= gpuPeakMonitor.Stop();
            if (runPeakMonitor is not null && !peakWs.HasValue) peakWs = runPeakMonitor.Stop();
            scope?.Dispose();
            host?.Dispose();
            try { if (Directory.Exists(tempOutDir)) Directory.Delete(tempOutDir, recursive: true); } catch (IOException) { }
        }

        string cpuModel = BenchmarkHardwareInfo.GetCpuName();
        long totalRamMb = BenchmarkHardwareInfo.GetTotalMemoryMb();
        string osPlatform = PortableProbeRunner.ResolveOsPlatform();
        string arch = RuntimeInformation.ProcessArchitecture.ToString().ToLowerInvariant();
        string hostId = ResolveHostId(options.HostId, osPlatform, arch, cpuModel, totalRamMb, devices);
        string? runId = options.RunId ?? Environment.GetEnvironmentVariable("TRACKDUB_BENCHMARK_RUN_ID")?.Trim();

        Dictionary<string, string> runtimeVersions = BenchmarkRuntimeVersions.Capture();
        runtimeVersions.TryGetValue("Microsoft.ML.OnnxRuntime", out string? ortVersion);
        runtimeVersions.TryGetValue("Microsoft.ML.OnnxRuntimeGenAI", out string? genAiVersion);

        PortableLatencySummary summaryStats = BuildSummary(coldRun, warmRuns, refDuration, outcome == PortableBenchmarkOutcomes.Pass, errorCount);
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
                Stage = options.Stage,
                Family = entry.EngineFamily,
                ModelId = entry.ModelId,
                ModelAlias = options.ModelAlias,
                Revision = entry.Revision,
                ArtifactSha256 = ManifestBenchmarkEntrySelection.ResolveReportedArtifactSha256(
                    entry,
                    coldRun is null ? options.Variant ?? "default" : actualVariant),
                Variant = coldRun is null ? options.Variant ?? "default" : actualVariant ?? "unreported",
                RequestedVariant = options.Variant,
                Precision = null,
                Format = entry.EngineFamily.Contains("genai", StringComparison.OrdinalIgnoreCase) ? "onnx-genai" : "onnx",
                ProvenanceUrl = entry.SourceUrl,
                License = entry.License,
                CommercialAllowed = entry.CommercialAllowed,
                RedistributionAllowed = entry.RedistributionAllowed,
            },
            HardwareRuntime = new PortableHardwareRuntime
            {
                CpuModel = cpuModel,
                HostId = hostId,
                RunId = string.IsNullOrWhiteSpace(runId) ? null : runId,
                LogicalProcessors = Environment.ProcessorCount,
                ConfiguredThreads = options.Threads,
                TotalSystemRamMb = totalRamMb,
                OsDescription = RuntimeInformation.OSDescription,
                OsPlatform = osPlatform,
                Architecture = arch,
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
                ExecutionVerificationLevel = executionVerificationLevel ?? (string.IsNullOrWhiteSpace(actualProvider) ? null : ExecutionVerificationLevels.SelectedProviderOnly),
                BootstrapDetail = bootstrapDetail,
                PartitionCoverage = partitionCoverageJson,
                FallbackOccurred = fallbackOccurred,
            },
            FixtureIdentity = new PortableFixtureIdentity
            {
                FixtureId = options.FixtureId ?? fixtureName,
                FileName = fixtureName,
                Sha256 = fixtureSha,
                WorkloadSha256 = PortableWorkloadFingerprint.ForStage(options, fixtureSha),
                DurationSeconds = refDuration,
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
                ManagedAllocatedBytes = Math.Max(0, GC.GetTotalAllocatedBytes(precise: false) - allocStart),
                Gen0Collections = Math.Max(0, GC.CollectionCount(0) - gen0Start),
                Gen1Collections = Math.Max(0, GC.CollectionCount(1) - gen1Start),
                Gen2Collections = Math.Max(0, GC.CollectionCount(2) - gen2Start),
                PreRunGpuDedicatedBytes = preRunGpu,
                PeakGpuDedicatedBytes = peakGpu,
                IncrementalGpuDedicatedBytes = preRunGpu.HasValue && peakGpu.HasValue ? Math.Max(0, peakGpu.Value - preRunGpu.Value) : null,
                MeasurementScope = $"Process-wide working set and GC; isolated single-stage {options.Stage} process.",
                SamplingIntervalMs = 25,
                UnavailableTelemetry = unavailableTelemetry.Distinct(StringComparer.Ordinal).ToArray(),
            },
            Performance = new PortablePerformanceEvidence
            {
                DownloadMilliseconds = downloadMs,
                CacheMode = "isolated",
                ColdRun = coldRun,
                WarmRuns = warmRuns,
                Summary = summaryStats,
            },
            Quality = new PortableQualityEvidence
            {
                ChrF = qualityChrF,
                OutputText = options.Stage == "translation" ? generatedOutputText : null,
            },
        };

        await WriteReportAsync(reportPath, report).ConfigureAwait(false);
        int exitCode = outcome switch
        {
            PortableBenchmarkOutcomes.Pass => 0,
            PortableBenchmarkOutcomes.UnintendedFallback => 2,
            _ => 1,
        };
        return (report, reportPath, exitCode);
    }

    private static (Func<CancellationToken, Task<(StageRuntimeExecutionSummary? Summary, string? OutputText, double? OutputDurationSec)>>, double?) BuildStageAction(
        IServiceProvider sp,
        PortableStageBenchmarkOptions options,
        WavFixtureMetadata? wavMeta,
        string tempOutDir)
    {
        switch (options.Stage)
        {
            case "translation":
                {
                    var engine = sp.GetRequiredService<ITranslationEngine>();
                    string text = options.Text ?? PortableStageBenchmarkOptions.DefaultText;
                    var req = new TranslationRequest(
                        options.TextStageSourceLanguage,
                        options.TargetLanguage,
                        [new TranslationInputSegment(0, 0.0, 5.0, text)],
                        PreferredModelAlias: options.ModelAlias,
                        PreferredExecutionProvider: options.Provider,
                        RequirePreferredExecutionProvider: true,
                        PreferredModelVariantAlias: options.Variant);
                    return (async ct =>
                    {
                        IReadOnlyList<TranslatedTextSegment> segs = await engine.TranslateAsync(req, ct).ConfigureAwait(false);
                        var summary = (engine as IStageRuntimeExecutionReporter)?.LastExecutionSummary;
                        string joined = string.Join(' ', segs.Select(s => s.Text));
                        return (summary, joined, null);
                    }, null);
                }
            case "separation":
                {
                    var engine = sp.GetRequiredService<IStemSeparationEngine>();
                    string fullFixture = Path.GetFullPath(options.FixturePath!);
                    string vocals = Path.Join(tempOutDir, "vocals.wav");
                    string ambiance = Path.Join(tempOutDir, "ambiance.wav");
                    var req = new StemSeparationRequest(
                        fullFixture,
                        vocals,
                        ambiance,
                        PreferredModelAlias: options.ModelAlias,
                        PreferredExecutionProvider: options.Provider,
                        RequirePreferredExecutionProvider: true,
                        PreferredModelVariantAlias: options.Variant);
                    return (async ct =>
                    {
                        StemSeparationResult res = await engine.SeparateAsync(req, progress: null, ct).ConfigureAwait(false);
                        var summary = (engine as IStageRuntimeExecutionReporter)?.LastExecutionSummary;
                        return (summary, null, res.DurationSeconds);
                    }, wavMeta?.DurationSeconds);
                }
            case "tts":
                {
                    if (options.GrantVoiceCloningConsent)
                    {
                        sp.GetService<IConsentService>()?.GrantVoiceCloningConsent();
                    }

                    var engine = sp.GetRequiredService<ITtsEngine>();
                    string text = options.Text ?? PortableStageBenchmarkOptions.DefaultText;
                    var voice = new VoiceCatalogEntry(
                        options.EffectiveVoiceId,
                        options.TextStageSourceLanguage,
                        "neutral",
                        options.EffectiveVoiceId);
                    VoiceCloneReference? cloneRef = null;
                    if (options.UsesVoiceCloneReference)
                    {
                        PortableWavHeaderReader.TryRead(options.ReferenceAudioPath!, out WavFixtureMetadata? refWav);
                        double refDur = refWav?.DurationSeconds ?? 3.0;
                        cloneRef = new VoiceCloneReference(
                            Guid.NewGuid(),
                            Guid.NewGuid(),
                            Path.GetFullPath(options.ReferenceAudioPath!),
                            refDur,
                            refDur,
                            ReferenceTranscript: options.ReferenceText);
                    }
                    var req = new TtsSynthesisRequest(
                        text,
                        options.TextStageSourceLanguage,
                        voice,
                        Options: new InferenceRequestOptions(
                            PreferredModelAlias: options.ModelAlias,
                            RequirePreferredModelAlias: true,
                            PreferredModelVariantAlias: options.Variant,
                            PreferredExecutionProvider: options.Provider,
                            RequirePreferredExecutionProvider: true),
                        VoiceCloneReference: cloneRef);
                    return (async ct =>
                    {
                        if (engine is ITtsEngineWithExecutionSummary withSum)
                        {
                            (TtsSynthesisResult res, StageRuntimeExecutionSummary? sum) =
                                await withSum.SynthesizeWithSummaryAsync(req, ct).ConfigureAwait(false);
                            double dur = res.SampleRate > 0 ? res.DurationSamples / (double)res.SampleRate : 0.0;
                            return (sum, null, dur);
                        }
                        TtsSynthesisResult plain = await engine.SynthesizeAsync(req, ct).ConfigureAwait(false);
                        double plainDur = plain.SampleRate > 0 ? plain.DurationSamples / (double)plain.SampleRate : 0.0;
                        return ((engine as IStageRuntimeExecutionReporter)?.LastExecutionSummary, null, plainDur);
                    }, null);
                }
            case "vad":
                {
                    var engine = sp.GetRequiredService<ISpeechRegionDetector>();
                    string fullFixture = Path.GetFullPath(options.FixturePath!);
                    double dur = wavMeta?.DurationSeconds ?? 6.34;
                    var req = new SpeechRegionDetectionRequest(
                        fullFixture,
                        dur,
                        Options: new InferenceRequestOptions(
                            PreferredModelAlias: options.ModelAlias,
                            RequirePreferredModelAlias: true,
                            PreferredModelVariantAlias: options.Variant,
                            PreferredExecutionProvider: options.Provider,
                            RequirePreferredExecutionProvider: true));
                    return (async ct =>
                    {
                        _ = await engine.DetectAsync(req, ct).ConfigureAwait(false);
                        return ((engine as IStageRuntimeExecutionReporter)?.LastExecutionSummary, null, dur);
                    }, dur);
                }
            case "diarization":
                {
                    var engine = sp.GetRequiredService<ISpeakerDiarizationEngine>();
                    string fullFixture = Path.GetFullPath(options.FixturePath!);
                    double dur = wavMeta?.DurationSeconds ?? 6.34;
                    var req = new SpeakerDiarizationRequest(
                        fullFixture,
                        dur,
                        [new SpeechRegion(0, 0.0, dur)],
                        Options: new InferenceRequestOptions(
                            PreferredModelAlias: options.ModelAlias,
                            RequirePreferredModelAlias: true,
                            PreferredModelVariantAlias: options.Variant,
                            PreferredExecutionProvider: options.Provider,
                            RequirePreferredExecutionProvider: true));
                    return (async ct =>
                    {
                        _ = await engine.DiarizeAsync(req, ct).ConfigureAwait(false);
                        return ((engine as IStageRuntimeExecutionReporter)?.LastExecutionSummary, null, dur);
                    }, dur);
                }
            case "text-refinement":
                {
                    var engine = sp.GetRequiredService<ITextRefinementEngine>();
                    string text = options.Text ?? PortableStageBenchmarkOptions.DefaultText;
                    var req = new TextRefinementRequest(
                        [new TextRefinementInputSegment(0, 0.0, 5.0, text)],
                        SourceLanguage: options.TextStageSourceLanguage,
                        TargetLanguage: options.TargetLanguage,
                        PreferredModelAlias: options.ModelAlias,
                        PreferredExecutionProvider: options.Provider,
                        RequirePreferredExecutionProvider: true,
                        PreferredModelVariantAlias: options.Variant);
                    return (async ct =>
                    {
                        IReadOnlyList<RefinedTextSegment> refined = await engine.RefineAsync(req, ct).ConfigureAwait(false);
                        string joined = string.Join(' ', refined.Select(r => r.DisplayedText));
                        return ((engine as IStageRuntimeExecutionReporter)?.LastExecutionSummary, joined, null);
                    }, null);
                }
            case "speech-enhancement":
                {
                    ExecutionProviderTokens.TryParse(options.Provider, out ExecutionProviderKind enhProvider);
                    var registry = sp.GetRequiredService<BundledModelManifestRegistry>();
                    var modelInventory = sp.GetService<Trackdub.Inference.Runtime.Planning.IModelCacheInventory>();
                    string fullFixture = Path.GetFullPath(options.FixturePath!);
                    string destPath = Path.Join(tempOutDir, "enhanced.wav");
                    return (async ct =>
                    {
                        Trackdub.Inference.Onnx.DeepFilterNet.DeepFilterNetModelPaths? dfnPaths = modelInventory is not null
                            ? await Trackdub.Inference.Onnx.DeepFilterNet.DeepFilterNetModelPaths.TryResolveAsync(registry, modelInventory, ct).ConfigureAwait(false)
                            : Trackdub.Inference.Onnx.DeepFilterNet.DeepFilterNetModelPaths.TryResolve(registry);
                        if (dfnPaths is null || !dfnPaths.AllFilesExist())
                        {
                            throw new NotSupportedException("DeepFilterNet3 model files are not available in cache.");
                        }

                        var engine = new Trackdub.Composition.DeepFilterNet.DeepFilterNetEnhancementEngine(
                            dfnPaths,
                            provider: enhProvider,
                            requirePreferredProvider: true,
                            hasExplicitProviderPreference: true);
                        SpeechAudioEnhancementResult res = await engine.EnhanceAsync(
                            new SpeechAudioEnhancementRequest(
                                fullFixture,
                                destPath,
                                SpeechAudioEnhancementOptions.Default with
                                {
                                    PreferredExecutionProvider = enhProvider,
                                    RequirePreferredExecutionProvider = true,
                                }),
                            ct).ConfigureAwait(false);
                        var summary = new StageRuntimeExecutionSummary(
                            options.Provider,
                            res.SelectedExecutionProvider ?? options.Provider,
                            "Rikorose/DeepFilterNet3",
                            options.ModelAlias,
                            "default",
                            $"DeepFilterNet3 backend ({res.BackendProfile}).");
                        return (summary, null, res.DurationSeconds);
                    }, wavMeta?.DurationSeconds);
                }
            case "overlap-rescue":
                {
                    var engine = sp.GetRequiredService<IOverlapRescueEngine>();
                    string fullFixture = Path.GetFullPath(options.FixturePath!);
                    double dur = wavMeta?.DurationSeconds ?? 6.34;
                    string cand0 = Path.Join(tempOutDir, "speaker0.wav");
                    string cand1 = Path.Join(tempOutDir, "speaker1.wav");
                    var req = new OverlapRescueRequest(
                        fullFixture,
                        cand0,
                        cand1,
                        RegionStartSeconds: 0.0,
                        RegionEndSeconds: dur,
                        PreferredModelAlias: options.ModelAlias,
                        PreferredExecutionProvider: options.Provider,
                        RequirePreferredExecutionProvider: true,
                        PreferredModelVariantAlias: options.Variant);
                    return (async ct =>
                    {
                        OverlapRescueResult res = await engine.RescueAsync(req, progress: null, ct).ConfigureAwait(false);
                        return ((engine as IStageRuntimeExecutionReporter)?.LastExecutionSummary, null, res.DurationSeconds);
                    }, dur);
                }
            case "forced-alignment":
                {
                    if (!string.Equals(options.Provider, "cpu", StringComparison.OrdinalIgnoreCase))
                    {
                        throw new NotSupportedException(
                            $"Forced alignment model '{options.ModelAlias}' currently supports CPU execution only (requested '{options.Provider}').");
                    }

                    var aligner = sp.GetRequiredService<IForcedAligner>();
                    string fullFixture = Path.GetFullPath(options.FixturePath!);
                    string transcript = options.Text ?? PortableStageBenchmarkOptions.DefaultText;
                    var req = new ForcedAlignmentRequest(
                        fullFixture,
                        transcript,
                        options.TextStageSourceLanguage,
                        "bench-seg-0",
                        new ForcedAlignmentOptions(PreferredModelAlias: options.ModelAlias));
                    return (async ct =>
                    {
                        ForcedAlignmentResult res = await aligner.AlignAsync(req, ct).ConfigureAwait(false);
                        if (res.Status is ForcedAlignmentStatus.Skipped)
                        {
                            throw new NotSupportedException(res.SkipReason ?? $"Forced aligner '{options.ModelAlias}' skipped execution.");
                        }
                        if (res.Status is ForcedAlignmentStatus.Failed || res.Words.Count == 0)
                        {
                            throw new InvalidOperationException(res.SkipReason ?? $"Forced aligner '{options.ModelAlias}' returned status {res.Status} with {res.Words.Count} words.");
                        }
                        var summary = new StageRuntimeExecutionSummary(
                            options.Provider,
                            "cpu",
                            res.ModelId,
                            options.ModelAlias,
                            res.ModelVariant,
                            $"Aligned {res.Words.Count} word(s), {res.Phonemes.Count} phoneme(s).");
                        return (summary, null, wavMeta?.DurationSeconds);
                    }, wavMeta?.DurationSeconds);
                }
            case "face-detection":
                {
                    if (!string.Equals(options.Provider, "cpu", StringComparison.OrdinalIgnoreCase))
                    {
                        throw new NotSupportedException(
                            $"Face detector '{options.ModelAlias}' currently supports CPU execution only (requested '{options.Provider}').");
                    }

                    var detector = sp.GetRequiredService<IFaceDetector>();
                    if (!detector.IsAvailable)
                    {
                        throw new NotSupportedException($"Face detector '{options.ModelAlias}' is not available in cache.");
                    }

                    string fullFixture = Path.GetFullPath(options.FixturePath!);
                    var req = new FaceAnalysisRequest(fullFixture, TimeSpan.Zero, TimeSpan.FromSeconds(2), SpeakerId: null);
                    return (async ct =>
                    {
                        FaceDetectionResult res = await detector.DetectPrimaryFaceAsync(req, ct).ConfigureAwait(false);
                        var summary = new StageRuntimeExecutionSummary(
                            options.Provider,
                            "cpu",
                            options.ModelAlias,
                            options.ModelAlias,
                            "default",
                            $"FaceFound={res.FaceFound}, Confidence={res.Confidence:F3}.");
                        return (summary, null, 2.0);
                    }, 2.0);
                }
            case "face-landmarks":
                {
                    if (!string.Equals(options.Provider, "cpu", StringComparison.OrdinalIgnoreCase))
                    {
                        throw new NotSupportedException(
                            $"Face landmark provider '{options.ModelAlias}' currently supports CPU execution only (requested '{options.Provider}').");
                    }

                    var provider = sp.GetRequiredService<IFaceLandmarkProvider>();
                    if (!provider.IsAvailable)
                    {
                        throw new NotSupportedException($"Face landmark provider '{options.ModelAlias}' is not available in cache.");
                    }

                    string fullFixture = Path.GetFullPath(options.FixturePath!);
                    var req = new FaceAnalysisRequest(fullFixture, TimeSpan.Zero, TimeSpan.FromSeconds(2), SpeakerId: null);
                    return (async ct =>
                    {
                        FaceLandmarkResult res = await provider.DetectLandmarksAsync(req, ct).ConfigureAwait(false);
                        var summary = new StageRuntimeExecutionSummary(
                            options.Provider,
                            "cpu",
                            options.ModelAlias,
                            options.ModelAlias,
                            "default",
                            $"LandmarksFound={res.LandmarksFound}, Count={res.LandmarkCount}, Stable={res.IsStable}.");
                        return (summary, null, 2.0);
                    }, 2.0);
                }
            case "lip-synthesis":
                {
                    var engine = sp.GetRequiredService<ILipSynthesisEngine>();
                    if (!engine.IsAvailable)
                    {
                        throw new NotSupportedException($"Lip-synthesis engine '{options.ModelAlias}' is gated or unavailable on this host.");
                    }

                    string fullFixture = Path.GetFullPath(options.FixturePath!);
                    string dubbedAudio = options.DubbedAudioPath;
                    var req = new LipSynthesisRequest(
                        fullFixture,
                        dubbedAudio,
                        Guid.NewGuid(),
                        TimeSpan.Zero,
                        TimeSpan.FromSeconds(2),
                        SpeakerId: null,
                        new LipSynthesisOptions(),
                        PreferredModelAlias: options.ModelAlias,
                        PreferredExecutionProvider: options.Provider,
                        RequirePreferredExecutionProvider: true);
                    return (async ct =>
                    {
                        LipSynthesisResult res = await engine.SynthesizeTurnAsync(req, ct).ConfigureAwait(false);
                        if (res.Status == LipSynthesisEngineStatus.Skipped)
                        {
                            throw new NotSupportedException(res.SkipReason ?? "Lip-synthesis engine skipped execution.");
                        }
                        if (res.Status == LipSynthesisEngineStatus.Failed)
                        {
                            throw new InvalidOperationException(res.FailureReason ?? "Lip-synthesis failed.");
                        }
                        StageRuntimeExecutionSummary? sum = (engine as IStageRuntimeExecutionReporter)?.LastExecutionSummary;
                        return (sum, null, 2.0);
                    }, 2.0);
                }
            default:
                throw new NotSupportedException($"Unsupported stage '{options.Stage}'.");
        }
    }

    internal static string? ResolvePreferredVariantForAcquire(
        PortableStageBenchmarkOptions options,
        BundledModelManifestEntry entry,
        ExecutionProviderKind requestedEp)
    {
        if (!string.IsNullOrWhiteSpace(options.Variant))
        {
            return options.Variant;
        }

        if (entry.Variants.Count == 0)
        {
            return null;
        }

        bool isCpu = requestedEp is ExecutionProviderKind.Cpu;
        var available = entry.Variants.Select(static v => v.Alias).ToHashSet(StringComparer.OrdinalIgnoreCase);

        string[] preferred = isCpu
            ? ["cpu-int4", "int4-kv", "merged-decoder", "quantized", "int8", "uint8", "q4", "fp16", "default"]
            : ["gpu-int4", "trt-fp16", "int4-kv", "merged-decoder", "fp16", "q4f16", "default"];

        foreach (string candidate in preferred)
        {
            if (available.Contains(candidate))
            {
                return candidate;
            }
        }

        return entry.Variants[0].Alias;
    }

    internal static double ComputeChrF(string hypothesis, string reference, int maxN = 6, double beta = 2.0)
    {
        string hyp = new string(hypothesis.Where(c => !char.IsWhiteSpace(c)).ToArray());
        string refStr = new string(reference.Where(c => !char.IsWhiteSpace(c)).ToArray());
        if (hyp.Length == 0 || refStr.Length == 0) return 0.0;

        double sumP = 0.0, sumR = 0.0;
        int counted = 0;
        for (int n = 1; n <= maxN; n++)
        {
            if (hyp.Length < n || refStr.Length < n) continue;
            var hCounts = NgramCounts(hyp, n);
            var rCounts = NgramCounts(refStr, n);
            int overlap = 0;
            foreach ((string ng, int hc) in hCounts)
            {
                if (rCounts.TryGetValue(ng, out int rc)) overlap += Math.Min(hc, rc);
            }
            sumP += overlap / (double)(hyp.Length - n + 1);
            sumR += overlap / (double)(refStr.Length - n + 1);
            counted++;
        }
        if (counted == 0) return 0.0;
        double p = sumP / counted;
        double r = sumR / counted;
        double betaSq = beta * beta;
        double denom = (betaSq * p) + r;
        return denom > 0 ? Math.Round(100.0 * (1.0 + betaSq) * p * r / denom, 2) : 0.0;
    }

    private static Dictionary<string, int> NgramCounts(string s, int n)
    {
        var d = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int i = 0; i <= s.Length - n; i++)
        {
            string ng = s.Substring(i, n);
            d[ng] = d.GetValueOrDefault(ng) + 1;
        }
        return d;
    }

    private static PortableLatencySummary BuildSummary(
        PortableRunSample? coldRun,
        List<PortableRunSample> warmRuns,
        double? durationSeconds,
        bool pass,
        int errorCount)
    {
        double[] warmMs = warmRuns.Select(r => r.WallMilliseconds).OrderBy(x => x).ToArray();
        double? median = warmMs.Length > 0 ? Percentile(warmMs, 0.50) : null;
        double? p95 = warmMs.Length >= PortableBenchmarkJson.MinSamplesForPercentiles ? Percentile(warmMs, 0.95) : null;
        double? repMs = median ?? coldRun?.WallMilliseconds;
        double? rtf = repMs.HasValue && durationSeconds is > 0 ? repMs.Value / 1000.0 / durationSeconds.Value : null;
        double? throughput = repMs is > 0 && durationSeconds is > 0 ? durationSeconds.Value / (repMs.Value / 1000.0) : null;
        return new PortableLatencySummary
        {
            WarmSampleCount = warmMs.Length,
            ColdMs = coldRun?.WallMilliseconds,
            MedianMs = median,
            MinMs = warmMs.Length > 0 ? warmMs[0] : null,
            MaxMs = warmMs.Length > 0 ? warmMs[^1] : null,
            MeanMs = warmMs.Length > 0 ? warmMs.Average() : null,
            P50Ms = median,
            P95Ms = p95,
            Rtf = rtf,
            ThroughputAudioSecondsPerWallSecond = throughput,
            SuccessCount = pass ? 1 + warmMs.Length : 0,
            ErrorCount = errorCount,
        };
    }

    private static double Percentile(double[] sorted, double p)
    {
        if (sorted.Length == 1) return sorted[0];
        double rank = p * (sorted.Length - 1);
        int lo = (int)Math.Floor(rank);
        int hi = (int)Math.Ceiling(rank);
        return sorted[lo] + ((rank - lo) * (sorted[hi] - sorted[lo]));
    }

    private static string ResolveHostId(
        string? explicitHostId,
        string osPlatform,
        string arch,
        string cpuModel,
        long totalRamMb,
        IReadOnlyList<DeviceEntry> devices)
    {
        if (!string.IsNullOrWhiteSpace(explicitHostId)) return explicitHostId.Trim();
        string? env = Environment.GetEnvironmentVariable("TRACKDUB_BENCHMARK_HOST_ID");
        if (!string.IsNullOrWhiteSpace(env)) return env.Trim();
        string sortedDevices = string.Join(';', devices
            .Where(d => d.Kind != DeviceKind.Cpu)
            .OrderBy(d => d.Kind.ToString(), StringComparer.OrdinalIgnoreCase)
            .ThenBy(d => d.DeviceIndex)
            .Select(d => $"{d.Kind}:{d.AdapterDescription}"));
        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes($"{osPlatform}|{arch}|{Environment.MachineName}|{cpuModel}|{totalRamMb}|{sortedDevices}"));
        return Convert.ToHexString(hash)[..16].ToLowerInvariant();
    }

    private static string ResolveReportPath(string outputPath, Guid reportId)
    {
        string full = Path.GetFullPath(outputPath);
        if (Directory.Exists(full) || !full.EndsWith(".json", StringComparison.OrdinalIgnoreCase))
        {
            return Path.Join(full, $"stage-bench-{reportId:N}.json");
        }
        return full;
    }

    private static async Task<string> ComputeFileSha256Async(string path, CancellationToken ct)
    {
        await using FileStream stream = File.OpenRead(path);
        byte[] hash = await SHA256.HashDataAsync(stream, ct).ConfigureAwait(false);
        return Convert.ToHexString(hash).ToLowerInvariant();
    }

    private static long? TryReadGpuBytes(IProcessGpuMemoryReader? reader)
    {
        if (reader is null) return null;
        try { return reader.ReadDedicatedGpuMemoryBytes(); }
        catch (Exception) { return null; }
    }

    private static Task WriteReportAsync(string path, PortableBenchmarkReport report) =>
        File.WriteAllTextAsync(path, JsonSerializer.Serialize(report, PortableBenchmarkJson.Options), Encoding.UTF8);

    private static PortableBenchmarkReport BuildMinimalFailure(
        Guid reportId,
        PortableStageBenchmarkOptions options,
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
                Stage = options.Stage,
                Family = entry?.EngineFamily ?? "unknown",
                ModelId = entry?.ModelId ?? options.ModelAlias,
                ModelAlias = options.ModelAlias,
                Revision = entry?.Revision ?? "unknown",
                Variant = options.Variant ?? "default",
                RequestedVariant = options.Variant,
                Format = string.Equals(options.BackendId, RuntimeBackendIds.AppleNative, StringComparison.OrdinalIgnoreCase)
                    ? (string.Equals(options.Stage, "diarization", StringComparison.OrdinalIgnoreCase) ? "mlmodelc" : "apple-native")
                    : "onnx",
                ProvenanceUrl = entry?.SourceUrl ?? string.Empty,
                License = entry?.License ?? "unknown",
                CommercialAllowed = entry?.CommercialAllowed ?? false,
                RedistributionAllowed = entry?.RedistributionAllowed ?? false,
            },
            HardwareRuntime = new PortableHardwareRuntime
            {
                CpuModel = BenchmarkHardwareInfo.GetCpuName(),
                HostId = ResolveHostId(options.HostId, PortableProbeRunner.ResolveOsPlatform(),
                    RuntimeInformation.ProcessArchitecture.ToString().ToLowerInvariant(),
                    BenchmarkHardwareInfo.GetCpuName(), BenchmarkHardwareInfo.GetTotalMemoryMb(), []),
                LogicalProcessors = Environment.ProcessorCount,
                TotalSystemRamMb = BenchmarkHardwareInfo.GetTotalMemoryMb(),
                OsDescription = RuntimeInformation.OSDescription,
                OsPlatform = PortableProbeRunner.ResolveOsPlatform(),
                Architecture = RuntimeInformation.ProcessArchitecture.ToString().ToLowerInvariant(),
                DotNetVersion = Environment.Version.ToString(),
                BackendId = options.BackendId,
                RequestedProvider = options.Provider,
                FallbackOccurred = false,
            },
            FixtureIdentity = new PortableFixtureIdentity
            {
                FixtureId = options.FixtureId ?? "unknown",
                FileName = options.FixturePath is null ? "inline-text" : Path.GetFileName(options.FixturePath),
                Sha256 = fixtureSha,
                WorkloadSha256 = PortableWorkloadFingerprint.ForStage(options, fixtureSha),
                DurationSeconds = wavMeta?.DurationSeconds,
            },
            Memory = new PortableMemoryEvidence
            {
                MeasurementScope = $"isolated single-stage {options.Stage} process",
                SamplingIntervalMs = 25,
            },
            Performance = new PortablePerformanceEvidence
            {
                CacheMode = "isolated",
                Summary = new PortableLatencySummary { WarmSampleCount = 0, SuccessCount = 0, ErrorCount = 1 },
            },
            Quality = new PortableQualityEvidence(),
        };

    private sealed class ScopedEnvVar : IDisposable
    {
        private readonly string _name;
        private readonly string? _previous;
        public ScopedEnvVar(string name, string value)
        {
            _name = name;
            _previous = Environment.GetEnvironmentVariable(name);
            Environment.SetEnvironmentVariable(name, value);
        }
        public void Dispose() => Environment.SetEnvironmentVariable(_name, _previous);
    }

    private sealed class GpuPeakMonitor : IDisposable
    {
        private readonly IProcessGpuMemoryReader _reader;
        private readonly CancellationTokenSource _cts = new();
        private readonly Task _loop;
        private long _peakBytes;
        private bool _hasSample;

        public GpuPeakMonitor(IProcessGpuMemoryReader reader, long? initialBytes)
        {
            _reader = reader;
            if (initialBytes.HasValue) { _peakBytes = initialBytes.Value; _hasSample = true; }
            _loop = Task.Run(async () =>
            {
                while (!_cts.IsCancellationRequested)
                {
                    long? v = TryReadGpuBytes(_reader);
                    if (v.HasValue)
                    {
                        _hasSample = true;
                        long cur;
                        while (v.Value > (cur = Volatile.Read(ref _peakBytes)))
                        {
                            if (Interlocked.CompareExchange(ref _peakBytes, v.Value, cur) == cur) break;
                        }
                    }
                    try { await Task.Delay(25, _cts.Token).ConfigureAwait(false); }
                    catch (OperationCanceledException) { break; }
                }
            });
        }

        public long? Stop()
        {
            _cts.Cancel();
            try { _loop.Wait(TimeSpan.FromMilliseconds(500)); } catch (AggregateException) { }
            _cts.Dispose();
            return _hasSample ? Volatile.Read(ref _peakBytes) : null;
        }

        public void Dispose() => Stop();
    }
}
