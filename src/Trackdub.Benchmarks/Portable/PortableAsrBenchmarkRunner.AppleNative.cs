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
        double? downloadMs = null;
        AppleWorkerResponse? lastResponse = null;
        double? coldMs = null;
        var warmSamples = new List<double>(warmTarget);
        IReadOnlyList<RecognizedTranscriptSegment> lastSegments = [];
        string? referenceTranscript = null;
        string? evalSetId = null;
        SpeechAnalyzerAudioTranscriptionEngine? engine = null;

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
                PortableBenchmarkReport unavailable = BuildAppleNativeReport(
                    reportId,
                    options,
                    fixtureSha,
                    wavMeta,
                    outcome: PortableBenchmarkOutcomes.Unsupported,
                    failureReason: reason,
                    probeResponse: probeResponse,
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
                AppleWorkerResponse acquireResponse = await client.AcquireAsync(
                    locale: locale,
                    timeoutSeconds: options.TimeoutSeconds,
                    maxCacheGb: options.MaxCacheGb,
                    cancellationToken: runToken).ConfigureAwait(false);
                lastResponse = acquireResponse;
                downloadMs = acquireResponse.Acquire?.Asset.DownloadDurationMs;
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

            engine = new SpeechAnalyzerAudioTranscriptionEngine(client);
            var request = new AudioTranscriptionRequest(
                NormalizedAudioPath: options.FixturePath,
                Regions: [new SpeechRegion(0, 0.0, wavMeta?.DurationSeconds ?? 1.0)],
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
                sw.Stop();

                lastResponse = engine.LastWorkerResponse ?? lastResponse;
                double elapsedMs = sw.Elapsed.TotalMilliseconds;
                if (iteration == 0)
                {
                    coldMs = elapsedMs;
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
        AppleSpeechAssetMetadata? asset = lastResponse.Acquire?.Asset ?? probe?.Asset;
        AppleWorkerMemorySnapshot? mem = lastResponse.Memory ?? probeResponse.Memory;
        AppleWorkerAccelerationEvidence? accel = lastResponse.Acceleration ?? probeResponse.Acceleration;

        string verificationLevel = string.IsNullOrWhiteSpace(accel?.VerificationLevel)
            ? RuntimeExecutionVerificationLevels.Unverified
            : accel.VerificationLevel;
        string? verifiedAccel = RuntimeExecutionVerificationLevels.IsRuntimeVerified(verificationLevel)
            ? accel?.Verified
            : null;

        double? medianMs = null;
        double? p95Ms = null;
        double? rtf = null;
        if (warmSamples.Count > 0)
        {
            double[] sorted = warmSamples.OrderBy(static x => x).ToArray();
            medianMs = sorted[sorted.Length / 2];
            if (sorted.Length >= PortableBenchmarkJson.MinSamplesForPercentiles)
            {
                int p95Index = (int)Math.Ceiling(sorted.Length * 0.95) - 1;
                p95Ms = sorted[Math.Clamp(p95Index, 0, sorted.Length - 1)];
            }

            if (wavMeta?.DurationSeconds > 0)
            {
                rtf = (medianMs.Value / 1000.0) / wavMeta.DurationSeconds;
            }
        }
        else if (coldMs.HasValue && wavMeta?.DurationSeconds > 0)
        {
            rtf = (coldMs.Value / 1000.0) / wavMeta.DurationSeconds;
        }

        bool passed = outcome == PortableBenchmarkOutcomes.Pass;
        PortableQualityEvidence quality = BuildQualityEvidence(lastSegments, referenceTranscript, evalSetId, passed);

        string cpuModel = probe?.ChipModel ?? BenchmarkHardwareInfo.GetCpuName();
        long totalRamMb = mem?.SystemUmaTotalBytes.HasValue == true
            ? (long)(mem.SystemUmaTotalBytes.Value / (1024 * 1024))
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
                ArtifactTotalBytes = asset?.AssetSizeBytes.HasValue == true ? (long)asset.AssetSizeBytes.Value : null,
                ArtifactFileCount = null,
                ProvenanceUrl = "https://developer.apple.com/documentation/speech/speechanalyzer",
                License = "unknown",
                CommercialAllowed = false,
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
                RequestedProvider = options.Provider,
                ActualProvider = passed ? RuntimeBackendIds.AppleNative : null,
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
                PeakWorkingSetBytes = mem?.ClientPhysicalFootprintBytes.HasValue == true
                    ? (long)mem.ClientPhysicalFootprintBytes.Value
                    : mem?.ClientRssBytes.HasValue == true ? (long)mem.ClientRssBytes.Value : null,
                SharedUmaMemoryBytes = mem?.SystemUmaAvailableBytes.HasValue == true
                    ? (long)mem.SystemUmaAvailableBytes.Value
                    : null,
                AuxiliaryProcessMemoryBytes = null,
                SystemUmaTotalBytes = mem?.SystemUmaTotalBytes.HasValue == true ? (long)mem.SystemUmaTotalBytes.Value : null,
                SystemUmaAvailableBytes = mem?.SystemUmaAvailableBytes.HasValue == true ? (long)mem.SystemUmaAvailableBytes.Value : null,
                MeasurementScope = mem?.MeasurementScope ?? "worker_process_and_system_uma_excluding_xpc",
                SamplingIntervalMs = mem?.SamplingIntervalMs ?? 25,
                UnavailableTelemetry = unavailable,
            },
            Performance = new PortablePerformanceEvidence
            {
                DownloadMilliseconds = downloadMs,
                CacheMode = options.ReuseEngineCache ? "reused" : "isolated",
                ColdRun = coldMs.HasValue
                    ? new PortableRunSample
                    {
                        RunIndex = 0,
                        IsCold = true,
                        WallMilliseconds = coldMs.Value,
                        AudioDurationSeconds = wavMeta?.DurationSeconds,
                        Rtf = wavMeta?.DurationSeconds > 0 ? (coldMs.Value / 1000.0) / wavMeta.DurationSeconds : null,
                        PhaseMilliseconds = lastResponse.Transcribe is { } tr
                            ? new PortablePhaseTimings
                            {
                                SessionInitMs = tr.PrepareToAnalyzeMs,
                                InferenceMs = tr.TotalInferenceMs,
                            }
                            : null,
                    }
                    : null,
                Summary = new PortableLatencySummary
                {
                    ColdMs = coldMs,
                    MedianMs = medianMs,
                    P50Ms = medianMs,
                    P95Ms = p95Ms,
                    Rtf = rtf,
                    WarmSampleCount = warmSamples.Count,
                    SuccessCount = passed ? 1 + warmSamples.Count : 0,
                    ErrorCount = passed ? 0 : 1,
                },
            },
            Quality = quality,
        };
    }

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
