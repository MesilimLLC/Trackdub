using System.Diagnostics;
using System.Runtime.InteropServices;
using Trackdub.Benchmarks.Metrics;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Apple;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Benchmarks.Portable;

public sealed partial class PortableStageBenchmarkRunner
{
    private async Task<(PortableBenchmarkReport Report, string ReportPath, int ExitCode)> RunAppleNativeAsync(
        Guid reportId,
        string reportPath,
        PortableStageBenchmarkOptions options,
        CancellationToken cancellationToken)
    {
        if (!string.Equals(options.Stage, "diarization", StringComparison.OrdinalIgnoreCase) ||
            (!string.Equals(options.ModelAlias, AppleWorkerConstants.FluidAudioEngineFamily, StringComparison.OrdinalIgnoreCase) &&
             !string.Equals(options.ModelAlias, AppleWorkerConstants.FluidAudioModelId, StringComparison.OrdinalIgnoreCase)))
        {
            PortableBenchmarkReport unsupported = BuildMinimalFailure(
                reportId,
                options,
                entry: null,
                fixtureSha: string.Empty,
                wavMeta: null,
                outcome: PortableBenchmarkOutcomes.Unsupported,
                reason: $"Backend '{RuntimeBackendIds.AppleNative}' in stage-bench supports stage 'diarization' with model '{AppleWorkerConstants.FluidAudioEngineFamily}' only.");
            await WriteReportAsync(reportPath, unsupported).ConfigureAwait(false);
            return (unsupported, reportPath, 1);
        }

        if (string.IsNullOrWhiteSpace(options.FixturePath) || !File.Exists(options.FixturePath))
        {
            PortableBenchmarkReport missingFixture = BuildMinimalFailure(
                reportId,
                options,
                entry: null,
                fixtureSha: string.Empty,
                wavMeta: null,
                outcome: PortableBenchmarkOutcomes.Failed,
                reason: $"Fixture not found: {Path.GetFileName(options.FixturePath ?? string.Empty)}");
            await WriteReportAsync(reportPath, missingFixture).ConfigureAwait(false);
            return (missingFixture, reportPath, 1);
        }

        string fixtureSha = await ComputeFileSha256Async(options.FixturePath, cancellationToken).ConfigureAwait(false);
        PortableWavHeaderReader.TryRead(options.FixturePath, out WavFixtureMetadata? wavMeta);
        if (options.ExpectedFixtureSha256 is not null &&
            !fixtureSha.Equals(options.ExpectedFixtureSha256, StringComparison.OrdinalIgnoreCase))
        {
            PortableBenchmarkReport mismatch = BuildMinimalFailure(
                reportId,
                options,
                entry: null,
                fixtureSha: fixtureSha,
                wavMeta: wavMeta,
                outcome: PortableBenchmarkOutcomes.Failed,
                reason: $"Fixture SHA-256 mismatch: expected {options.ExpectedFixtureSha256}, actual {fixtureSha}.");
            await WriteReportAsync(reportPath, mismatch).ConfigureAwait(false);
            return (mismatch, reportPath, 1);
        }

        using var timeoutCts = options.TimeoutSeconds > 0
            ? CancellationTokenSource.CreateLinkedTokenSource(cancellationToken)
            : null;
        if (timeoutCts is not null)
        {
            timeoutCts.CancelAfter(TimeSpan.FromSeconds(options.TimeoutSeconds));
        }

        CancellationToken runToken = timeoutCts?.Token ?? cancellationToken;
        IAppleWorkerSession? ownedSession = _appleWorkerClient is null
            ? new AppleWorkerProcessClient().CreateSession()
            : null;
        IAppleWorkerClient client = ownedSession ?? _appleWorkerClient!;
        string evidenceClass = string.IsNullOrWhiteSpace(options.EvidenceClass)
            ? PortableEvidenceClasses.HardwareQualification
            : options.EvidenceClass;
        string hostEligibility = string.IsNullOrWhiteSpace(options.HostEligibility)
            ? PortableHostEligibilities.Unverified
            : options.HostEligibility;

        var caveats = new List<string>
        {
            "FluidAudio diarization excludes CampPlus (unknown license) and flags Sortformer CoreML vs ONNX license discrepancy as unverified for commercial use.",
            "MLComputePlan reports CompilePlanOnly device capability, not verified runtime ANE/GPU execution.",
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

        IReadOnlyList<DiarizationTurn> referenceTurns;
        try
        {
            referenceTurns = ResolveReferenceTurns(options);
        }
        catch (Exception ex) when (ex is FileNotFoundException or DirectoryNotFoundException or InvalidDataException or IOException)
        {
            PortableBenchmarkReport refFailure = BuildMinimalFailure(
                reportId,
                options,
                entry: null,
                fixtureSha: fixtureSha,
                wavMeta: wavMeta,
                outcome: PortableBenchmarkOutcomes.Failed,
                reason: ex.Message);
            await WriteReportAsync(reportPath, refFailure).ConfigureAwait(false);
            return (refFailure, reportPath, 1);
        }

        if (referenceTurns.Count == 0 || referenceTurns.Select(static t => t.SpeakerId).Distinct(StringComparer.Ordinal).Count() < 2)
        {
            caveats.Add("No multi-speaker reference diarization turns provided; treating quality output as single_speaker_limited_evidence.");
        }

        AppleWorkerResponse? probeResponse = null;
        AppleWorkerResponse? acquireResponse = null;
        AppleWorkerResponse? coldResponse = null;
        AppleWorkerResponse? lastResponse = null;
        double? downloadMs = null;
        double? coldMs = null;
        var warmSamples = new List<double>(warmTarget);
        IReadOnlyList<DiarizedSpeakerTurn> lastTurns = [];

        return await RunAppleWorkerBenchmarkAsync().ConfigureAwait(false);

        async Task<(PortableBenchmarkReport Report, string ReportPath, int ExitCode)> RunAppleWorkerBenchmarkAsync()
        {
            try
            {
                probeResponse = await client.ProbeEngineAsync(
                    engineFamily: AppleWorkerConstants.FluidAudioEngineFamily,
                    locale: options.SourceLanguage ?? string.Empty,
                    modelDirectory: options.ModelDirectory ?? options.ModelCacheDirectory,
                    requestedAcceleration: options.RequestedAcceleration,
                    cancellationToken: runToken).ConfigureAwait(false);
                lastResponse = probeResponse;

                if (!probeResponse.Ok || probeResponse.Probe is null || !probeResponse.Probe.Available)
                {
                    string reason = probeResponse.Error?.Message
                        ?? probeResponse.Probe?.Reason
                        ?? "Apple native FluidAudio worker is unavailable on this host.";
                    string outcome = PortableAsrBenchmarkRunner.IsProbeInfrastructureFailure(probeResponse.Error?.Code)
                        ? PortableBenchmarkOutcomes.Failed
                        : PortableBenchmarkOutcomes.Unsupported;
                    PortableBenchmarkReport unavailable = BuildAppleNativeFluidAudioReport(
                        reportId,
                        options,
                        fixtureSha,
                        wavMeta,
                        outcome,
                        reason,
                        probeResponse,
                        acquireResponse,
                        coldResponse,
                        probeResponse,
                        downloadMs: null,
                        coldMs: null,
                        warmSamples: [],
                        lastTurns: [],
                        referenceTurns: referenceTurns,
                        evidenceClass: evidenceClass,
                        hostEligibility: hostEligibility,
                        caveats: caveats);
                    await WriteReportAsync(reportPath, unavailable).ConfigureAwait(false);
                    return (unavailable, reportPath, 1);
                }

                if (options.Acquire)
                {
                    acquireResponse = await client.AcquireEngineAsync(
                        engineFamily: AppleWorkerConstants.FluidAudioEngineFamily,
                        locale: options.SourceLanguage ?? string.Empty,
                        modelDirectory: options.ModelDirectory ?? options.ModelCacheDirectory,
                        timeoutSeconds: options.TimeoutSeconds,
                        maxCacheGb: options.MaxCacheGb,
                        cancellationToken: runToken).ConfigureAwait(false);
                    lastResponse = acquireResponse;
                    downloadMs = acquireResponse.Acquire?.FluidAudioModels?.DownloadDurationMs;
                    if (!acquireResponse.Ok || acquireResponse.Acquire?.Acquired != true)
                    {
                        string reason = acquireResponse.Error?.Message ?? "FluidAudio model acquisition failed.";
                        PortableBenchmarkReport acquireFail = BuildAppleNativeFluidAudioReport(
                            reportId,
                            options,
                            fixtureSha,
                            wavMeta,
                            PortableBenchmarkOutcomes.Failed,
                            reason,
                            probeResponse,
                            acquireResponse,
                            coldResponse,
                            acquireResponse,
                            downloadMs,
                            coldMs: null,
                            warmSamples: [],
                            lastTurns: [],
                            referenceTurns: referenceTurns,
                            evidenceClass: evidenceClass,
                            hostEligibility: hostEligibility,
                            caveats: caveats);
                        await WriteReportAsync(reportPath, acquireFail).ConfigureAwait(false);
                        return (acquireFail, reportPath, 1);
                    }
                }

                var engine = new FluidAudioDiarizationEngine(
                    client,
                    modelDirectory: options.ModelDirectory ?? options.ModelCacheDirectory,
                    commandTimeoutSeconds: options.TimeoutSeconds > 0 ? options.TimeoutSeconds : null);
                double dur = wavMeta?.DurationSeconds ?? 1.0;
                var request = new SpeakerDiarizationRequest(
                    NormalizedAudioPath: Path.GetFullPath(options.FixturePath),
                    DurationSeconds: dur,
                    SpeechRegions: [new SpeechRegion(0, 0.0, dur)]);
                var plan = new StageRuntimePlan
                {
                    Stage = RuntimeStage.Diarization,
                    Status = StageRuntimePlanStatus.Ready,
                    ModelId = AppleWorkerConstants.FluidAudioModelId,
                    ModelAlias = options.ModelAlias,
                    EngineFamily = AppleWorkerConstants.FluidAudioEngineFamily,
                    ExecutionProvider = ExecutionProviderKind.Cpu,
                    BackendId = RuntimeBackendIds.AppleNative,
                    RequestedAcceleration = ParseAppleAcceleration(options.RequestedAcceleration),
                    PlannedAcceleration = ParseAppleAcceleration(options.RequestedAcceleration),
                };

                var coldClock = Stopwatch.StartNew();
                lastTurns = await engine.DiarizeAsync(request, plan, runToken).ConfigureAwait(false);
                coldClock.Stop();
                coldMs = coldClock.Elapsed.TotalMilliseconds;
                coldResponse = engine.LastWorkerResponse ?? lastResponse;
                lastResponse = coldResponse;

                for (int w = 0; w < warmTarget; w++)
                {
                    var warmClock = Stopwatch.StartNew();
                    lastTurns = await engine.DiarizeAsync(request, plan, runToken).ConfigureAwait(false);
                    warmClock.Stop();
                    warmSamples.Add(warmClock.Elapsed.TotalMilliseconds);
                    lastResponse = engine.LastWorkerResponse ?? lastResponse;
                }
            }
            catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
            {
                PortableBenchmarkReport timeoutReport = BuildAppleNativeFluidAudioReport(
                    reportId,
                    options,
                    fixtureSha,
                    wavMeta,
                    PortableBenchmarkOutcomes.Failed,
                    $"FluidAudio benchmark timed out after {options.TimeoutSeconds}s.",
                    probeResponse,
                    acquireResponse,
                    coldResponse,
                    lastResponse,
                    downloadMs,
                    coldMs,
                    warmSamples,
                    lastTurns,
                    referenceTurns,
                    evidenceClass,
                    hostEligibility,
                    caveats);
                await WriteReportAsync(reportPath, timeoutReport).ConfigureAwait(false);
                return (timeoutReport, reportPath, 1);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                PortableBenchmarkReport failReport = BuildAppleNativeFluidAudioReport(
                    reportId,
                    options,
                    fixtureSha,
                    wavMeta,
                    PortableBenchmarkOutcomes.Failed,
                    ex.Message,
                    probeResponse,
                    acquireResponse,
                    coldResponse,
                    lastResponse,
                    downloadMs,
                    coldMs,
                    warmSamples,
                    lastTurns,
                    referenceTurns,
                    evidenceClass,
                    hostEligibility,
                    caveats);
                await WriteReportAsync(reportPath, failReport).ConfigureAwait(false);
                return (failReport, reportPath, 1);
            }
            finally
            {
                if (ownedSession is not null)
                {
                    await ownedSession.DisposeAsync().ConfigureAwait(false);
                }
            }

            PortableBenchmarkReport success = BuildAppleNativeFluidAudioReport(
                reportId,
                options,
                fixtureSha,
                wavMeta,
                PortableBenchmarkOutcomes.Pass,
                failureReason: null,
                probeResponse,
                acquireResponse,
                coldResponse,
                lastResponse,
                downloadMs,
                coldMs,
                warmSamples,
                lastTurns,
                referenceTurns,
                evidenceClass,
                hostEligibility,
                caveats);
            await WriteReportAsync(reportPath, success).ConfigureAwait(false);
            return (success, reportPath, 0);
        }
    }

    private static IReadOnlyList<DiarizationTurn> ResolveReferenceTurns(PortableStageBenchmarkOptions options)
    {
        if (options.ReferenceTurns is { Count: > 0 })
        {
            return options.ReferenceTurns;
        }

        if (!string.IsNullOrWhiteSpace(options.ReferenceRttmPath))
        {
            if (!File.Exists(options.ReferenceRttmPath))
            {
                throw new FileNotFoundException(
                    $"Reference RTTM file not found: '{options.ReferenceRttmPath}'.",
                    options.ReferenceRttmPath);
            }

            return DiarizationErrorRate.ParseRttm(File.ReadAllText(options.ReferenceRttmPath));
        }

        return [];
    }

    private static PortableBenchmarkReport BuildAppleNativeFluidAudioReport(
        Guid reportId,
        PortableStageBenchmarkOptions options,
        string fixtureSha,
        WavFixtureMetadata? wavMeta,
        string outcome,
        string? failureReason,
        AppleWorkerResponse? probeResponse,
        AppleWorkerResponse? acquireResponse,
        AppleWorkerResponse? coldResponse,
        AppleWorkerResponse? lastResponse,
        double? downloadMs,
        double? coldMs,
        List<double> warmSamples,
        IReadOnlyList<DiarizedSpeakerTurn> lastTurns,
        IReadOnlyList<DiarizationTurn> referenceTurns,
        string evidenceClass,
        string hostEligibility,
        List<string> caveats)
    {
        AppleProbePayload? probe = probeResponse?.Probe;
        AppleFluidAudioModelMetadata? modelsMeta =
            acquireResponse?.Acquire?.FluidAudioModels
            ?? lastResponse?.Acquire?.FluidAudioModels
            ?? probe?.FluidAudioModels;
        AppleWorkerMemorySnapshot? mem = lastResponse?.Memory ?? probeResponse?.Memory;
        AppleWorkerAccelerationEvidence? accel = lastResponse?.Acceleration ?? probeResponse?.Acceleration;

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

        int speakerCount = lastTurns.Select(static t => t.NormalizedSpeakerKey).Distinct(StringComparer.Ordinal).Count();
        DiarizationEvaluationResult? eval = null;
        if (passed && referenceTurns.Any(static t => t.EndSeconds > t.StartSeconds && !string.IsNullOrWhiteSpace(t.SpeakerId)))
        {
            DiarizationTurn[] hypTurns = lastTurns
                .Select(static t => new DiarizationTurn(t.NormalizedSpeakerKey, t.StartSeconds, t.EndSeconds))
                .ToArray();
            eval = DiarizationErrorRate.Evaluate(referenceTurns, hypTurns);
        }

        PortableRunSample? coldRun = coldMs.HasValue
            ? new PortableRunSample
            {
                RunIndex = 0,
                IsCold = true,
                WallMilliseconds = coldMs.Value,
                AudioDurationSeconds = wavMeta?.DurationSeconds,
                Rtf = wavMeta?.DurationSeconds > 0 ? (coldMs.Value / 1000.0) / wavMeta.DurationSeconds : null,
                PhaseMilliseconds = (coldResponse ?? lastResponse)?.Diarize is { } dz
                    ? new PortablePhaseTimings
                    {
                        SessionInitMs = dz.ModelLoadMs + dz.ModelCompilationMs,
                        InferenceMs = dz.TotalInferenceMs,
                    }
                    : null,
            }
            : null;
        List<PortableRunSample> warmRunSamples = warmSamples
            .Select((ms, index) => new PortableRunSample
            {
                RunIndex = index + 1,
                IsCold = false,
                WallMilliseconds = ms,
                AudioDurationSeconds = wavMeta?.DurationSeconds,
                Rtf = wavMeta?.DurationSeconds > 0 ? (ms / 1000.0) / wavMeta.DurationSeconds : null,
            })
            .ToList();
        PortableLatencySummary summary = BuildSummary(
            coldRun,
            warmRunSamples,
            wavMeta?.DurationSeconds,
            passed,
            passed ? 0 : 1);

        string qualityScope = eval?.QualityEvidenceScope
            ?? (speakerCount >= 2 ? DiarizationErrorRate.SingleSpeakerLimitedScope : DiarizationErrorRate.SingleSpeakerLimitedScope);

        string cpuModel = probe?.ChipModel ?? BenchmarkHardwareInfo.GetCpuName();
        long totalRamMb = mem?.SystemUmaTotalBytes is ulong systemUmaTotalBytes
            ? (long)(systemUmaTotalBytes / (1024 * 1024))
            : BenchmarkHardwareInfo.GetTotalMemoryMb();
        string osPlatform = PortableProbeRunner.ResolveOsPlatform();
        string arch = RuntimeInformation.ProcessArchitecture.ToString().ToLowerInvariant();
        string hostId = ResolveHostId(options.HostId, osPlatform, arch, cpuModel, totalRamMb, []);
        string workerVer = lastResponse?.WorkerVersion ?? probeResponse?.WorkerVersion ?? AppleWorkerConstants.DefaultWorkerVersion;
        string backendVersion = $"worker-{workerVer};macos-{probe?.OsBuild ?? "unknown"};fluidaudio-{FluidAudioModelSpec.PackageRevision[..8]}";

        long? totalBundleBytes = modelsMeta?.Bundles is { Count: > 0 }
            ? modelsMeta.Bundles.Sum(static b => (long)b.TotalBytes)
            : null;
        int? totalBundleFiles = modelsMeta?.Bundles is { Count: > 0 }
            ? modelsMeta.Bundles.Sum(static b => b.FileCount)
            : null;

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
                Stage = "diarization",
                Family = AppleWorkerConstants.FluidAudioEngineFamily,
                ModelId = AppleWorkerConstants.FluidAudioModelId,
                ModelAlias = options.ModelAlias,
                Revision = modelsMeta?.ModelRevision ?? FluidAudioModelSpec.ModelRevision,
                ArtifactSha256 = null,
                Variant = options.Variant ?? "coreml",
                RequestedVariant = options.Variant,
                Precision = "coreml-fp16",
                Format = "mlmodelc",
                ArtifactTotalBytes = totalBundleBytes,
                ArtifactFileCount = totalBundleFiles,
                ProvenanceUrl = FluidAudioModelSpec.ProvenanceUrl,
                License = FluidAudioModelSpec.AggregateLicenseSummary,
                CommercialAllowed = FluidAudioModelSpec.IsCommercialAllowed,
                RedistributionAllowed = FluidAudioModelSpec.IsCommercialAllowed,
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
                    accel,
                    cpuOnlyConfigurationEnforced: string.Equals(
                        options.RequestedAcceleration,
                        "cpu",
                        StringComparison.OrdinalIgnoreCase)),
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
                FixtureId = options.FixtureId ?? Path.GetFileNameWithoutExtension(options.FixturePath!),
                FileName = Path.GetFileName(options.FixturePath!),
                Sha256 = fixtureSha,
                WorkloadSha256 = PortableWorkloadFingerprint.ForDiarization(fixtureSha, referenceTurns),
                DurationSeconds = wavMeta?.DurationSeconds,
                SampleRateHz = wavMeta?.SampleRateHz,
                Channels = wavMeta?.Channels,
                SourceLanguage = options.SourceLanguage,
                License = options.FixtureLicense,
            },
            Memory = new PortableMemoryEvidence
            {
                PeakWorkingSetBytes = mem?.ClientRssBytes is ulong rss ? (long)rss : null,
                SharedUmaMemoryBytes = mem?.SystemUmaAvailableBytes is ulong avail ? (long)avail : null,
                AuxiliaryProcessMemoryBytes = null,
                SystemUmaTotalBytes = mem?.SystemUmaTotalBytes is ulong umaTotal ? (long)umaTotal : null,
                SystemUmaAvailableBytes = mem?.SystemUmaAvailableBytes is ulong umaAvail ? (long)umaAvail : null,
                MeasurementScope = "worker_process_peak_rss_and_system_uma_snapshot",
                SamplingIntervalMs = mem?.SamplingIntervalMs ?? 0,
                UnavailableTelemetry = mem?.UnavailableTelemetry ?? [],
            },
            Performance = new PortablePerformanceEvidence
            {
                DownloadMilliseconds = downloadMs,
                CacheMode = "reused",
                ColdRun = coldRun,
                Summary = summary,
            },
            Quality = new PortableQualityEvidence
            {
                SegmentCount = passed ? lastTurns.Count : null,
                HasTimestamps = passed ? lastTurns.Count > 0 : null,
                SpeakerCount = passed ? speakerCount : null,
                DiarizationErrorRate = eval?.DiarizationErrorRate,
                QualityEvidenceScope = passed ? qualityScope : null,
            },
        };
    }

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
