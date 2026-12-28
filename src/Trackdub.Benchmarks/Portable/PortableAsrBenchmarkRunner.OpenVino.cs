using System.Diagnostics;
using Trackdub.Composition.Hardware;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.OpenVino;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Media.Extraction;

namespace Trackdub.Benchmarks.Portable;

public sealed partial class PortableAsrBenchmarkRunner
{
    private static async Task<(PortableBenchmarkReport Report, string ReportPath, int ExitCode)> RunOpenVinoAsync(
        Guid id, string reportPath, PortableAsrBenchmarkOptions options, string fixtureSha,
        WavFixtureMetadata? wav, CancellationToken cancellationToken)
    {
        using var deadline = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        deadline.CancelAfter(TimeSpan.FromSeconds(options.TimeoutSeconds));
        CancellationToken token = deadline.Token;
        string evidenceClass = string.IsNullOrWhiteSpace(options.EvidenceClass)
            ? PortableEvidenceClasses.HardwareQualification
            : options.EvidenceClass;
        string hostEligibility = string.IsNullOrWhiteSpace(options.HostEligibility)
            ? PortableHostEligibilities.Unverified
            : options.HostEligibility;
        var worker = new OpenVinoWorker();
        var planner = new OpenVinoRuntimePlanContributor(worker,
            options.ModelCacheDirectory ?? Environment.GetEnvironmentVariable("TRACKDUB_MODEL_CACHE") ??
            Path.Join(AppContext.BaseDirectory, "models"),
            Environment.GetEnvironmentVariable("TRACKDUB_OPENVINO_DEVICE"),
            HardwareTelemetrySampler.ReadAvailableMemoryBytes);
        StageRuntimePlan? plan = null;
        StageRuntimeExecutionSummary? execution = null;
        IReadOnlyList<RecognizedTranscriptSegment> segments = [];
        PortableRunSample? cold = null;
        string? reference = null;
        string? eval = null;
        string? failure = null;
        try
        {
            if (options.Profile != "smoke" || options.WarmRuns is > 0 || options.Acquire ||
                options.Provider != "cpu" || options.RequestedAcceleration is not ("automatic" or "cpu") ||
                options.ReuseEngineCache || options.EngineCacheDirectory is not null ||
                options.ModelDirectory is not null || options.Threads is not null || options.MaxCacheGb is not null)
            {
                throw new InvalidOperationException("Native OpenVINO currently supports a single CPU smoke iteration with the versioned model cache.");
            }

            if (wav is not { SampleRateHz: 16000, Channels: 1, BitsPerSample: 16, DurationSeconds: > 0 and <= 3600 })
            {
                throw new InvalidOperationException("Native OpenVINO requires a mono 16 kHz PCM16 WAV fixture at most one hour long.");
            }

            plan = await planner.TryPlanAsync(new StageRuntimePlanningRequest(RuntimeStage.Asr, options.ModelAlias,
                SourceLanguage: options.SourceLanguage, PreferredModelVariantAlias: options.Variant), token).ConfigureAwait(false);
            if (plan is null || !plan.IsRunnable())
            {
                throw new InvalidOperationException(plan?.Fallback?.Detail ?? "The requested native OpenVINO model is unavailable.");
            }

            (reference, eval) = await ResolveReferenceTranscriptAsync(options, fixtureSha, token).ConfigureAwait(false);
            var engine = new OpenVinoWhisperEngine(worker, planner, new Pcm16WaveClipExtractor());
            long started = Stopwatch.GetTimestamp();
            segments = await engine.TranscribeAsync(
                new AudioTranscriptionRequest(options.FixturePath, [new SpeechRegion(0, 0, wav.DurationSeconds)], SourceLanguage: options.SourceLanguage),
                plan, token).ConfigureAwait(false);
            double ms = Stopwatch.GetElapsedTime(started).TotalMilliseconds;
            execution = engine.LastExecutionSummary;
            cold = new PortableRunSample
            {
                RunIndex = 0,
                IsCold = true,
                WallMilliseconds = ms,
                AudioDurationSeconds = wav.DurationSeconds,
                Rtf = ms / 1000 / wav.DurationSeconds,
            };

            if (options.SaveTranscriptPath is { } output)
            {
                Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(output))!);
                await File.WriteAllTextAsync(output, string.Join(' ', segments.Select(item => item.Text)), token).ConfigureAwait(false);
            }
        }
        catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
        {
            failure = "Native OpenVINO smoke exceeded the benchmark timeout.";
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or InvalidOperationException or TimeoutException or UnauthorizedAccessException)
        {
            failure = ex.Message;
        }

        bool passed = failure is null;
        PortableBenchmarkReport baseline = BuildMinimalFailureReport(id, options, null, fixtureSha, wav,
            PortableBenchmarkOutcomes.Failed, failure ?? string.Empty);
        PortableBenchmarkReport report = baseline with
        {
            Outcome = passed ? PortableBenchmarkOutcomes.Pass : PortableBenchmarkOutcomes.Failed,
            FailureReason = failure,
            Caveats = ["Process-per-call CPU smoke. Accelerator execution and comparative performance are unqualified."],
            ModelIdentity = baseline.ModelIdentity with
            {
                Family = OpenVinoRuntimePlanContributor.WhisperFamily,
                ModelId = plan?.ModelId ?? options.ModelAlias,
                Revision = plan?.ModelRevisionHash ?? "unknown",
                Format = "openvino-ir",
                Precision = passed ? "int8" : null,
                License = passed ? "apache-2.0" : "unknown",
                CommercialAllowed = passed,
            },
            HardwareRuntime = baseline.HardwareRuntime with
            {
                BackendVersion = execution?.BackendVersion ?? plan?.BackendVersion,
                RequestedProvider = Environment.GetEnvironmentVariable("TRACKDUB_OPENVINO_DEVICE") ?? "unspecified",
                ActualProvider = execution?.SelectedProvider,
                ExecutionDeviceName = plan?.DeviceAdapterDescription,
                RequestedAcceleration = plan?.RequestedAcceleration?.ToString().ToLowerInvariant(),
                PlannedAcceleration = plan?.PlannedAcceleration?.ToString().ToLowerInvariant(),
                ExecutionVerificationLevel = execution?.ExecutionVerificationLevel ?? RuntimeExecutionVerificationLevels.Unverified,
                EvidenceClass = evidenceClass,
                HostEligibility = hostEligibility,
            },
            FixtureIdentity = baseline.FixtureIdentity with
            {
                WorkloadSha256 = PortableWorkloadFingerprint.ForAsr(options, fixtureSha, reference),
            },
            Memory = baseline.Memory with { MeasurementScope = "Native worker memory was not sampled." },
            Performance = new PortablePerformanceEvidence
            {
                CacheMode = "no-engine-cache",
                ColdRun = cold,
                Summary = BuildLatencySummary(cold, [], wav?.DurationSeconds, passed, passed ? 0 : 1),
            },
            Quality = BuildQualityEvidence(segments, reference, eval, passed),
        };
        await WriteReportAsync(reportPath, report, CancellationToken.None).ConfigureAwait(false);
        return (report, reportPath, passed ? 0 : 1);
    }
}
