using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Apple;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Benchmarks.Portable;

public sealed partial class PortableAsrBenchmarkRunner
{
    private async Task<(PortableBenchmarkReport Report, string ReportPath, int ExitCode)> RunAppleNativeSpeechAnalyzerAsync(
        Guid reportId,
        string reportPath,
        PortableAsrBenchmarkOptions options,
        string fixtureSha,
        WavFixtureMetadata? wavMeta,
        CancellationToken cancellationToken)
    {
        using var benchmarkTimeoutCts = options.TimeoutSeconds > 0
            ? CancellationTokenSource.CreateLinkedTokenSource(cancellationToken)
            : null;
        if (benchmarkTimeoutCts is not null)
        {
            benchmarkTimeoutCts.CancelAfter(TimeSpan.FromSeconds(options.TimeoutSeconds));
        }

        CancellationToken runToken = benchmarkTimeoutCts?.Token ?? cancellationToken;

        IAppleWorkerClient client = _appleWorkerClient ?? new AppleWorkerProcessClient();
        string locale = SpeechAnalyzerAudioTranscriptionEngine.NormalizeLocale(options.SourceLanguage);
        string evidenceClass = string.IsNullOrWhiteSpace(options.EvidenceClass)
            ? PortableEvidenceClasses.HardwareQualification
            : options.EvidenceClass;
        string hostEligibility = string.IsNullOrWhiteSpace(options.HostEligibility)
            ? PortableHostEligibilities.Unverified
            : options.HostEligibility;

        var caveats = new List<string>
        {
            "SpeechAnalyzer recognition executes in localspeechrecognition.xpc; client RSS and physical footprint exclude XPC model memory.",
        };

        int warmTarget = options.ResolveWarmRunCount();
        if (options.Profile == "smoke")
        {
            caveats.Add("Smoke test verifies compatibility only, not optimal performance.");
        }
        else if (warmTarget < PortableBenchmarkJson.MinSamplesForPercentiles)
        {
            caveats.Add($"Warm sample count ({warmTarget}) is screening evidence; p95 is reported as null until >= {PortableBenchmarkJson.MinSamplesForPercentiles} warm samples are collected.");
        }

        AppleWorkerResponse? probeResponse = null;
        AppleWorkerResponse? acquireResponse = null;
        double? downloadMs = null;
        AppleWorkerResponse? coldResponse = null;
        AppleWorkerResponse? lastResponse = null;
        double? coldMs = null;
        var warmSamples = new List<double>(warmTarget);
        IReadOnlyList<RecognizedTranscriptSegment> lastSegments = [];
        string? referenceTranscript = null;
        string? evalSetId = null;
        SpeechAnalyzerAudioTranscriptionEngine? engine = null;

        if (!IsSupportedSpeechAnalyzerAlias(options.ModelAlias))
        {
            string unsupportedReason =
                $"Apple native backend does not support model alias '{options.ModelAlias}'. Supported aliases: speech-analyzer, apple/speechanalyzer.";
            AppleWorkerResponse emptyProbe = new(
                Id: null,
                ProtocolVersion: AppleWorkerConstants.ProtocolVersion,
                WorkerVersion: AppleWorkerConstants.DefaultWorkerVersion,
                BackendId: RuntimeBackendIds.AppleNative,
                Ok: false,
                Error: new AppleWorkerError("unsupported_model_alias", unsupportedReason));
            PortableBenchmarkReport unsupportedModel = BuildAppleNativeReport(
                reportId,
                options,
                fixtureSha,
                wavMeta,
                outcome: PortableBenchmarkOutcomes.Unsupported,
                failureReason: unsupportedReason,
                probeResponse: emptyProbe,
                acquireResponse: null,
                coldResponse: null,
                lastResponse: emptyProbe,
                downloadMs: null,
                coldMs: null,
                warmSamples: [],
                lastSegments: [],
                referenceTranscript: null,
                evalSetId: null,
                evidenceClass: evidenceClass,
                hostEligibility: hostEligibility,
                caveats: caveats);
            await WriteReportAsync(reportPath, unsupportedModel, CancellationToken.None).ConfigureAwait(false);
            return (unsupportedModel, reportPath, 1);
        }

        try
        {
            probeResponse = await client.ProbeAsync(
                locale: locale,
                requestedAcceleration: options.RequestedAcceleration,
                cancellationToken: runToken).ConfigureAwait(false);
            lastResponse = probeResponse;

            if (!probeResponse.Ok || probeResponse.Probe is null || !probeResponse.Probe.Available)
            {
                string reason = probeResponse.Error?.Message
                    ?? probeResponse.Probe?.Reason
                    ?? "Apple native SpeechAnalyzer worker is unavailable on this host.";
                string probeOutcome = IsProbeInfrastructureFailure(probeResponse.Error?.Code)
                    ? PortableBenchmarkOutcomes.Failed
                    : PortableBenchmarkOutcomes.Unsupported;
                PortableBenchmarkReport unavailable = BuildAppleNativeReport(
                    reportId,
                    options,
                    fixtureSha,
                    wavMeta,
                    outcome: probeOutcome,
                    failureReason: reason,
                    probeResponse: probeResponse,
                    acquireResponse: null,
                    coldResponse: null,
                    lastResponse: probeResponse,
                    downloadMs: null,
                    coldMs: null,
                    warmSamples: [],
                    lastSegments: [],
                    referenceTranscript: null,
                    evalSetId: null,
                    evidenceClass: evidenceClass,
                    hostEligibility: hostEligibility,
                    caveats: caveats);
                await WriteReportAsync(reportPath, unavailable, CancellationToken.None).ConfigureAwait(false);
                return (unavailable, reportPath, 1);
            }

            if (options.Acquire)
            {
                acquireResponse = await client.AcquireAsync(
                    locale: locale,
                    timeoutSeconds: options.TimeoutSeconds,
                    maxCacheGb: options.MaxCacheGb,
                    cancellationToken: runToken).ConfigureAwait(false);
                lastResponse = acquireResponse;
                downloadMs = acquireResponse.Acquire?.Asset?.DownloadDurationMs;
                if (!acquireResponse.Ok || acquireResponse.Acquire?.Acquired != true)
                {
                    string reason = acquireResponse.Error?.Message ?? "Apple SpeechAnalyzer asset acquisition failed.";
                    PortableBenchmarkReport acquireFail = BuildAppleNativeReport(
                        reportId,
                        options,
                        fixtureSha,
                        wavMeta,
                        outcome: PortableBenchmarkOutcomes.Failed,
                        failureReason: reason,
                        probeResponse: probeResponse,
                        acquireResponse: acquireResponse,
                        coldResponse: null,
                        lastResponse: acquireResponse,
                        downloadMs: downloadMs,
                        coldMs: null,
                        warmSamples: [],
                        lastSegments: [],
                        referenceTranscript: null,
                        evalSetId: null,
                        evidenceClass: evidenceClass,
                        hostEligibility: hostEligibility,
                        caveats: caveats);
                    await WriteReportAsync(reportPath, acquireFail, CancellationToken.None).ConfigureAwait(false);
                    return (acquireFail, reportPath, 1);
                }
            }

            (referenceTranscript, evalSetId) = await ResolveReferenceTranscriptAsync(options, fixtureSha, runToken)
                .ConfigureAwait(false);

            engine = new SpeechAnalyzerAudioTranscriptionEngine(
                client,
                commandTimeoutSeconds: options.TimeoutSeconds > 0 ? options.TimeoutSeconds : null);
            var request = new AudioTranscriptionRequest(
                NormalizedAudioPath: options.FixturePath,
                Regions: wavMeta is { DurationSeconds: > 0 }
                    ? [new SpeechRegion(0, 0.0, wavMeta.DurationSeconds)]
                    : [],
                SourceLanguage: locale);
            var plan = new StageRuntimePlan
            {
                Stage = RuntimeStage.Asr,
                Status = StageRuntimePlanStatus.Ready,
                ModelId = AppleWorkerConstants.SpeechAnalyzerModelId,
                ModelAlias = options.ModelAlias,
                EngineFamily = AppleWorkerConstants.SpeechAnalyzerEngineFamily,
                ExecutionProvider = ExecutionProviderKind.Cpu,
                BackendId = RuntimeBackendIds.AppleNative,
                RequestedAcceleration = ParseAppleAcceleration(options.RequestedAcceleration),
                PlannedAcceleration = ParseAppleAcceleration(options.RequestedAcceleration),
            };

            int totalIterations = 1 + warmTarget;
            for (int iteration = 0; iteration < totalIterations; iteration++)
            {
                var sw = Stopwatch.StartNew();
                lastSegments = await engine.TranscribeAsync(
                    request,
                    plan,
                    runToken).ConfigureAwait(false);
                if (lastSegments.All(static segment => string.IsNullOrWhiteSpace(segment.Text)))
                {
                    throw new InvalidOperationException("SpeechAnalyzer returned an empty transcript for the benchmark fixture.");
                }

                sw.Stop();

                lastResponse = engine.LastWorkerResponse ?? lastResponse;
                double elapsedMs = sw.Elapsed.TotalMilliseconds;
                if (iteration == 0)
                {
                    coldMs = elapsedMs;
                    coldResponse = engine.LastWorkerResponse;
                }
                else
                {
                    warmSamples.Add(elapsedMs);
                }
            }
        }
        catch (OperationCanceledException) when (benchmarkTimeoutCts is not null && !cancellationToken.IsCancellationRequested)
        {
            AppleWorkerResponse fallbackResponse = CreateSyntheticTimeoutResponse(options.TimeoutSeconds);
            PortableBenchmarkReport timeoutFail = BuildAppleNativeReport(
                reportId,
                options,
                fixtureSha,
                wavMeta,
                outcome: PortableBenchmarkOutcomes.Failed,
                failureReason: $"Apple native SpeechAnalyzer benchmark timed out after {options.TimeoutSeconds}s.",
                probeResponse: probeResponse ?? fallbackResponse,
                acquireResponse: acquireResponse,
                coldResponse: coldResponse,
                lastResponse: engine?.LastWorkerResponse ?? lastResponse ?? fallbackResponse,
                downloadMs: downloadMs,
                coldMs: coldMs,
                warmSamples: warmSamples,
                lastSegments: lastSegments,
                referenceTranscript: referenceTranscript,
                evalSetId: evalSetId,
                evidenceClass: evidenceClass,
                hostEligibility: hostEligibility,
                caveats: caveats);
            await WriteReportAsync(reportPath, timeoutFail, CancellationToken.None).ConfigureAwait(false);
            return (timeoutFail, reportPath, 1);
        }
        catch (Exception ex) when (ex is not OperationCanceledException)
        {
            AppleWorkerResponse fallbackResponse = CreateSyntheticTimeoutResponse(options.TimeoutSeconds, ex.Message);
            PortableBenchmarkReport runFail = BuildAppleNativeReport(
                reportId,
                options,
                fixtureSha,
                wavMeta,
                outcome: PortableBenchmarkOutcomes.Failed,
                failureReason: ex.Message,
                probeResponse: probeResponse ?? fallbackResponse,
                acquireResponse: acquireResponse,
                coldResponse: coldResponse,
                lastResponse: engine?.LastWorkerResponse ?? lastResponse ?? fallbackResponse,
                downloadMs: downloadMs,
                coldMs: coldMs,
                warmSamples: warmSamples,
                lastSegments: lastSegments,
                referenceTranscript: referenceTranscript,
                evalSetId: evalSetId,
                evidenceClass: evidenceClass,
                hostEligibility: hostEligibility,
                caveats: caveats);
            await WriteReportAsync(reportPath, runFail, CancellationToken.None).ConfigureAwait(false);
            return (runFail, reportPath, 1);
        }

        if (!string.IsNullOrWhiteSpace(options.SaveTranscriptPath))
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

        PortableBenchmarkReport success = BuildAppleNativeReport(
            reportId,
            options,
            fixtureSha,
            wavMeta,
            outcome: PortableBenchmarkOutcomes.Pass,
            failureReason: null,
            probeResponse: probeResponse,
            acquireResponse: acquireResponse,
            coldResponse: coldResponse,
            lastResponse: lastResponse,
            downloadMs: downloadMs,
            coldMs: coldMs,
            warmSamples: warmSamples,
            lastSegments: lastSegments,
            referenceTranscript: referenceTranscript,
            evalSetId: evalSetId,
            evidenceClass: evidenceClass,
            hostEligibility: hostEligibility,
            caveats: caveats);
        await WriteReportAsync(reportPath, success, CancellationToken.None).ConfigureAwait(false);
        return (success, reportPath, 0);
    }

    private static PortableBenchmarkReport BuildAppleNativeReport(
        Guid reportId,
        PortableAsrBenchmarkOptions options,
        string fixtureSha,
        WavFixtureMetadata? wavMeta,
        string outcome,
        string? failureReason,
        AppleWorkerResponse probeResponse,
        AppleWorkerResponse? acquireResponse,
        AppleWorkerResponse? coldResponse,
        AppleWorkerResponse lastResponse,
        double? downloadMs,
        double? coldMs,
        List<double> warmSamples,
        IReadOnlyList<RecognizedTranscriptSegment> lastSegments,
        string? referenceTranscript,
        string? evalSetId,
        string evidenceClass,
        string hostEligibility,
        List<string> caveats)
    {
        AppleProbePayload? probe = probeResponse.Probe;
        AppleSpeechAssetMetadata? asset = acquireResponse?.Acquire?.Asset ?? lastResponse.Acquire?.Asset ?? probe?.Asset;
        AppleWorkerMemorySnapshot? mem = lastResponse.Memory ?? probeResponse.Memory;
        AppleWorkerAccelerationEvidence? accel = lastResponse.Acceleration ?? probeResponse.Acceleration;

        string verificationLevel = string.IsNullOrWhiteSpace(accel?.VerificationLevel)
            ? RuntimeExecutionVerificationLevels.Unverified
            : accel.VerificationLevel;
        string? verifiedAccel = RuntimeExecutionVerificationLevels.IsRuntimeVerified(verificationLevel)
            ? accel?.Verified
            : null;

        bool passed = outcome == PortableBenchmarkOutcomes.Pass;
        string? unavailableAcceleration = AppleNativeExecutionReporting.TryBuildUnavailableAccelerationCaveat(
            options.RequestedAcceleration,
            accel?.Planned,
            verificationLevel);
        if (unavailableAcceleration is not null)
        {
            caveats.Add(unavailableAcceleration);
        }

        PortableQualityEvidence quality = BuildQualityEvidence(lastSegments, referenceTranscript, evalSetId, passed);

        PortableRunSample? coldRun = coldMs.HasValue
            ? new PortableRunSample
            {
                RunIndex = 0,
                IsCold = true,
                WallMilliseconds = coldMs.Value,
                AudioDurationSeconds = wavMeta?.DurationSeconds,
                Rtf = wavMeta?.DurationSeconds > 0 ? (coldMs.Value / 1000.0) / wavMeta.DurationSeconds : null,
                PhaseMilliseconds = (coldResponse ?? lastResponse).Transcribe is { } tr
                    ? new PortablePhaseTimings
                    {
                        SessionInitMs = tr.PrepareToAnalyzeMs,
                        InferenceMs = tr.TotalInferenceMs,
                    }
                    : null,
            }
            : null;
        PortableRunSample[] warmRunSamples = warmSamples
            .Select((ms, index) => new PortableRunSample
            {
                RunIndex = index + 1,
                IsCold = false,
                WallMilliseconds = ms,
                AudioDurationSeconds = wavMeta?.DurationSeconds,
                Rtf = wavMeta?.DurationSeconds > 0 ? (ms / 1000.0) / wavMeta.DurationSeconds : null,
            })
            .ToArray();
        PortableLatencySummary summary = BuildLatencySummary(
            coldRun,
            warmRunSamples,
            wavMeta?.DurationSeconds,
            passed,
            passed ? 0 : 1);

        string cpuModel = probe?.ChipModel ?? BenchmarkHardwareInfo.GetCpuName();
        long totalRamMb = mem?.SystemUmaTotalBytes is ulong systemUmaTotalBytes
            ? (long)(systemUmaTotalBytes / (1024 * 1024))
            : BenchmarkHardwareInfo.GetTotalMemoryMb();
        string osPlatform = PortableProbeRunner.ResolveOsPlatform();
        string arch = RuntimeInformation.ProcessArchitecture.ToString().ToLowerInvariant();
        string hostId = ResolveHostId(options.HostId, osPlatform, arch, cpuModel, totalRamMb, []);
        string backendVersion = $"worker-{probeResponse.WorkerVersion};macos-{probe?.OsBuild ?? "unknown"};asset-{asset?.AssetVersion ?? "unknown"}";
        string[] unavailable = mem?.UnavailableTelemetry is { Count: > 0 } list
            ? list.Distinct(StringComparer.OrdinalIgnoreCase).ToArray()
            : [AppleWorkerConstants.XpcServiceName];

        return new PortableBenchmarkReport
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
                Family = AppleWorkerConstants.SpeechAnalyzerEngineFamily,
                ModelId = AppleWorkerConstants.SpeechAnalyzerModelId,
                ModelAlias = options.ModelAlias,
                Revision = asset?.AssetVersion ?? "unknown",
                ArtifactSha256 = null,
                Variant = options.Variant ?? "os-asset",
                RequestedVariant = options.Variant,
                Precision = "apple-native",
                Format = "apple-speech-asset",
                ArtifactTotalBytes = asset?.AssetSizeBytes is ulong assetSizeBytes ? (long)assetSizeBytes : null,
                ArtifactFileCount = null,
                ProvenanceUrl = "https://developer.apple.com/documentation/speech/speechanalyzer",
                License = "Apple OS-managed Speech framework API (commercial use; asset redistribution prohibited)",
                CommercialAllowed = true,
                RedistributionAllowed = false,
            },
            HardwareRuntime = new PortableHardwareRuntime
            {
                CpuModel = cpuModel,
                HostId = hostId,
                RunId = options.RunId,
                LogicalProcessors = Environment.ProcessorCount,
                ConfiguredThreads = options.Threads,
                TotalSystemRamMb = totalRamMb,
                OsDescription = RuntimeInformation.OSDescription,
                OsPlatform = osPlatform,
                Architecture = arch,
                DotNetVersion = Environment.Version.ToString(),
                Devices = [],
                BackendId = RuntimeBackendIds.AppleNative,
                BackendVersion = backendVersion,
                RequestedProvider = AppleNativeExecutionReporting.ResolveRequestedProvider(
                    options.Provider,
                    options.RequestedAcceleration),
                ActualProvider = AppleNativeExecutionReporting.ResolveActualProvider(
                    passed,
                    options.RequestedAcceleration,
                    accel),
                RequestedAcceleration = options.RequestedAcceleration,
                PlannedAcceleration = accel?.Planned,
                VerifiedAcceleration = verifiedAccel,
                ExecutionVerificationLevel = verificationLevel,
                EvidenceClass = evidenceClass,
                HostEligibility = hostEligibility,
                BootstrapDetail = accel?.Detail,
                FallbackOccurred = false,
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
                PeakWorkingSetBytes = mem?.ClientPhysicalFootprintBytes is ulong clientPhysicalFootprintBytes
                    ? (long)clientPhysicalFootprintBytes
                    : mem?.ClientRssBytes is ulong clientRssBytes ? (long)clientRssBytes : null,
                SharedUmaMemoryBytes = mem?.SystemUmaAvailableBytes is ulong sharedUmaAvailableBytes
                    ? (long)sharedUmaAvailableBytes
                    : null,
                AuxiliaryProcessMemoryBytes = null,
                SystemUmaTotalBytes = mem?.SystemUmaTotalBytes is ulong umaTotalBytes ? (long)umaTotalBytes : null,
                SystemUmaAvailableBytes = mem?.SystemUmaAvailableBytes is ulong umaAvailableBytes ? (long)umaAvailableBytes : null,
                MeasurementScope = mem?.MeasurementScope ?? "worker_process_and_system_uma_excluding_xpc",
                SamplingIntervalMs = mem?.SamplingIntervalMs ?? 0,
                UnavailableTelemetry = unavailable,
            },
            Performance = new PortablePerformanceEvidence
            {
                DownloadMilliseconds = downloadMs,
                CacheMode = options.ReuseEngineCache ? "reused" : "isolated",
                ColdRun = coldRun,
                Summary = summary,
            },
            Quality = quality,
        };
    }

    private static bool IsSupportedSpeechAnalyzerAlias(string modelAlias) =>
        modelAlias.Trim().ToLowerInvariant() is "speech-analyzer" or "apple/speechanalyzer";

    internal static bool IsProbeInfrastructureFailure(string? errorCode) =>
        errorCode is "worker_timeout" or "worker_start_failed" or "worker_broken_pipe" or "worker_empty_output" or "worker_invalid_json" or "worker_session_error";

    private static AppleWorkerResponse CreateSyntheticTimeoutResponse(int timeoutSeconds, string? message = null) =>
        new(
            Id: null,
            ProtocolVersion: AppleWorkerConstants.ProtocolVersion,
            WorkerVersion: AppleWorkerConstants.DefaultWorkerVersion,
            BackendId: RuntimeBackendIds.AppleNative,
            Ok: false,
            Error: new AppleWorkerError(
                "benchmark_timeout",
                message ?? $"Apple native SpeechAnalyzer benchmark timed out after {timeoutSeconds}s.",
                Retryable: true));

    private static RuntimeAccelerationKind ParseAppleAcceleration(string value) =>
        value.Trim().ToLowerInvariant() switch
        {
            "cpu" => RuntimeAccelerationKind.Cpu,
            "gpu" => RuntimeAccelerationKind.Gpu,
            "ane" => RuntimeAccelerationKind.Ane,
            "npu" => RuntimeAccelerationKind.Npu,
            _ => RuntimeAccelerationKind.Automatic,
        };
}
