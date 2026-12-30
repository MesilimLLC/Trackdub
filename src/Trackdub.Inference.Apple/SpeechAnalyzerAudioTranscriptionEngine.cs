using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Inference.Runtime.Routing;

namespace Trackdub.Inference.Apple;

/// <summary>
/// Neutral ASR adapter backed by Apple's native SpeechAnalyzer Swift worker.
/// Enforces honest readiness, explicit format/empty-output failure handling,
/// volatile-vs-final separation, and unverified runtime-acceleration semantics.
/// </summary>
public sealed class SpeechAnalyzerAudioTranscriptionEngine(
    IAppleWorkerClient workerClient,
    int? commandTimeoutSeconds = null)
    : IAudioTranscriptionEngineAdapter, IStageRuntimeExecutionReporter
{
    private readonly IAppleWorkerClient workerClient = workerClient ?? throw new ArgumentNullException(nameof(workerClient));

    public string EngineFamily => AppleWorkerConstants.SpeechAnalyzerEngineFamily;

    public StageRuntimeExecutionSummary? LastExecutionSummary { get; private set; }

    public IReadOnlyList<AppleTranscriptSegmentPayload> LastVolatileSegments { get; private set; } = [];

    public AppleWorkerMemorySnapshot? LastMemorySnapshot { get; private set; }

    public AppleWorkerResponse? LastWorkerResponse { get; private set; }

    public Task<IReadOnlyList<RecognizedTranscriptSegment>> TranscribeAsync(
        string normalizedAudioPath,
        IReadOnlyList<SpeechRegion> regions,
        CancellationToken cancellationToken) =>
        TranscribeAsync(
            new AudioTranscriptionRequest(normalizedAudioPath, regions),
            cancellationToken);

    public Task<IReadOnlyList<RecognizedTranscriptSegment>> TranscribeAsync(
        AudioTranscriptionRequest request,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        var defaultPlan = new StageRuntimePlan
        {
            Stage = RuntimeStage.Asr,
            Status = StageRuntimePlanStatus.Ready,
            ModelId = AppleWorkerConstants.SpeechAnalyzerModelId,
            ModelAlias = EngineFamily,
            EngineFamily = EngineFamily,
            ExecutionProvider = ExecutionProviderKind.Cpu,
            BackendId = RuntimeBackendIds.AppleNative,
            RequestedAcceleration = RuntimeAccelerationKind.Automatic,
            PlannedAcceleration = RuntimeAccelerationKind.Automatic,
        };
        return TranscribeAsync(request, defaultPlan, cancellationToken);
    }

    public async Task<IReadOnlyList<RecognizedTranscriptSegment>> TranscribeAsync(
        AudioTranscriptionRequest request,
        StageRuntimePlan plan,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(plan);
        cancellationToken.ThrowIfCancellationRequested();

        if (string.IsNullOrWhiteSpace(request.NormalizedAudioPath))
        {
            throw new ArgumentException("NormalizedAudioPath must be provided.", nameof(request));
        }

        if (!File.Exists(request.NormalizedAudioPath))
        {
            throw new FileNotFoundException(
                $"Audio file not found for SpeechAnalyzer transcription: '{request.NormalizedAudioPath}'.",
                request.NormalizedAudioPath);
        }

        string locale = NormalizeLocale(request.SourceLanguage);
        string requestedAcceleration = MapRequestedAcceleration(plan.PlannedAcceleration);
        bool expectSpeech = request.Regions is null || request.Regions.Count > 0;

        AppleWorkerResponse response = await workerClient.TranscribeAsync(
            audioPath: request.NormalizedAudioPath,
            locale: locale,
            requestedAcceleration: requestedAcceleration,
            includeVolatileResults: true,
            failOnEmptyFinal: expectSpeech,
            timeoutSeconds: commandTimeoutSeconds,
            cancellationToken: cancellationToken).ConfigureAwait(false);

        LastWorkerResponse = response;
        LastMemorySnapshot = response.Memory;

        if (!response.Ok)
        {
            AppleWorkerError error = response.Error ?? new AppleWorkerError("worker_error", "Apple worker returned an unspecified failure.");
            LastExecutionSummary = BuildExecutionSummary(plan, response, error.Message);
            throw new AppleWorkerException(error.Code, error.Message, error.Retryable, error.Detail);
        }

        AppleTranscribePayload payload = response.Transcribe
            ?? throw new AppleWorkerException("worker_invalid_payload", "Apple worker succeeded without a transcribe payload.");

        if (payload.Cancelled || cancellationToken.IsCancellationRequested)
        {
            LastExecutionSummary = BuildExecutionSummary(plan, response, "Transcription cancelled.");
            throw new OperationCanceledException("SpeechAnalyzer transcription was cancelled.", cancellationToken);
        }

        IReadOnlyList<AppleTranscriptSegmentPayload> finalPayloads = payload.FinalSegments
            .Where(static s => s.IsFinal && !string.IsNullOrWhiteSpace(s.Text))
            .ToArray();
        LastVolatileSegments = payload.VolatileSegments
            .Where(static s => !s.IsFinal)
            .ToArray();

        if (expectSpeech && finalPayloads.Count == 0)
        {
            LastExecutionSummary = BuildExecutionSummary(plan, response, "SpeechAnalyzer returned zero final transcript segments.");
            throw new AppleWorkerException(
                "empty_final_transcript",
                "SpeechAnalyzer completed with zero final transcript segments (possible audio format mismatch or missing asset).");
        }

        LastExecutionSummary = BuildExecutionSummary(plan, response, bootstrapDetail: null);

        SpeechRegion[] usableRegions = (request.Regions ?? [])
            .Where(static region => region.EndSeconds > region.StartSeconds)
            .OrderBy(static region => region.Index)
            .ToArray();
        if (usableRegions.Length > 0)
        {
            // The worker transcribes the whole file. Callers (VAD first pass, selective retranscription)
            // match results to regions by Index, so map the spans back onto the requested regions.
            return MapToRegions(finalPayloads, usableRegions, payload.Locale);
        }

        var segments = new List<RecognizedTranscriptSegment>(finalPayloads.Count);
        for (int i = 0; i < finalPayloads.Count; i++)
        {
            AppleTranscriptSegmentPayload item = finalPayloads[i];
            double start = Math.Max(0.0, item.StartSeconds);
            double end = Math.Max(start, item.EndSeconds);
            segments.Add(new RecognizedTranscriptSegment(
                Index: i,
                StartSeconds: start,
                EndSeconds: end,
                Text: item.Text.Trim(),
                DetectedLanguage: payload.Locale));
        }

        return segments;
    }

    private static List<RecognizedTranscriptSegment> MapToRegions(
        IReadOnlyList<AppleTranscriptSegmentPayload> finalPayloads,
        SpeechRegion[] regions,
        string? detectedLanguage)
    {
        var textByRegion = new List<string>[regions.Length];
        foreach (AppleTranscriptSegmentPayload item in finalPayloads)
        {
            double start = Math.Max(0.0, item.StartSeconds);
            double end = Math.Max(start, item.EndSeconds);
            int best = -1;
            bool bestContainsMidpoint = false;
            double bestOverlap = -1.0;
            double midpoint = (start + end) / 2.0;
            for (int r = 0; r < regions.Length; r++)
            {
                double overlap = Math.Min(end, regions[r].EndSeconds) - Math.Max(start, regions[r].StartSeconds);
                bool containsMidpoint = midpoint >= regions[r].StartSeconds && midpoint <= regions[r].EndSeconds;
                if (containsMidpoint)
                {
                    if (!bestContainsMidpoint || overlap > bestOverlap)
                    {
                        best = r;
                        bestContainsMidpoint = true;
                        bestOverlap = overlap;
                    }
                }
                else if (!bestContainsMidpoint && overlap > 0.0 && overlap > bestOverlap)
                {
                    best = r;
                    bestOverlap = overlap;
                }
            }

            if (best >= 0)
            {
                (textByRegion[best] ??= []).Add(item.Text.Trim());
            }
        }

        // Blank regions are kept so Index stays aligned for callers that map results by index.
        var mapped = new List<RecognizedTranscriptSegment>(regions.Length);
        for (int r = 0; r < regions.Length; r++)
        {
            mapped.Add(new RecognizedTranscriptSegment(
                Index: regions[r].Index,
                StartSeconds: regions[r].StartSeconds,
                EndSeconds: regions[r].EndSeconds,
                Text: textByRegion[r] is { } texts ? string.Join(' ', texts) : string.Empty,
                DetectedLanguage: detectedLanguage));
        }

        return mapped;
    }

    public static string? TryNormalizeLocale(string? sourceLanguage)
    {
        if (string.IsNullOrWhiteSpace(sourceLanguage))
        {
            return null;
        }

        return NormalizeLocale(sourceLanguage);
    }

    public static string NormalizeLocale(string? sourceLanguage)
    {
        if (string.IsNullOrWhiteSpace(sourceLanguage))
        {
            return "en_US";
        }

        string trimmed = sourceLanguage.Trim().Replace('-', '_');
        int underscoreIndex = trimmed.IndexOf('_', StringComparison.Ordinal);
        if (underscoreIndex > 0 && underscoreIndex < trimmed.Length - 1)
        {
            string language = trimmed[..underscoreIndex].ToLowerInvariant();
            string region = trimmed[(underscoreIndex + 1)..].ToUpperInvariant();
            return $"{language}_{region}";
        }

        return trimmed.ToLowerInvariant() switch
        {
            "en" => "en_US",
            "es" => "es_ES",
            "fr" => "fr_FR",
            "de" => "de_DE",
            "it" => "it_IT",
            "pt" => "pt_BR",
            "ja" => "ja_JP",
            "ko" => "ko_KR",
            "zh" => "zh_CN",
            _ => trimmed,
        };
    }

    private static string MapRequestedAcceleration(RuntimeAccelerationKind? acceleration) =>
        acceleration switch
        {
            RuntimeAccelerationKind.Cpu => "cpu",
            RuntimeAccelerationKind.Gpu => "gpu",
            RuntimeAccelerationKind.Ane => "ane",
            RuntimeAccelerationKind.Npu => "npu",
            _ => "automatic",
        };

    private static StageRuntimeExecutionSummary BuildExecutionSummary(
        StageRuntimePlan plan,
        AppleWorkerResponse response,
        string? bootstrapDetail)
    {
        AppleWorkerAccelerationEvidence? accel = response.Acceleration;
        string verificationLevel = string.IsNullOrWhiteSpace(accel?.VerificationLevel)
            ? RuntimeExecutionVerificationLevels.Unverified
            : accel.VerificationLevel;

        RuntimeAccelerationKind? planned = ParseAccelerationOrNull(accel?.Planned);
        // Never promote non-runtime-attested evidence into VerifiedAcceleration.
        RuntimeAccelerationKind? verified = RuntimeExecutionVerificationLevels.IsRuntimeVerified(verificationLevel)
            ? ParseAccelerationOrNull(accel?.Verified)
            : null;

        string requestedProvider = plan.ExecutionProvider?.ToString()
            ?? accel?.Requested
            ?? "automatic";

        return new StageRuntimeExecutionSummary(
            RequestedProvider: requestedProvider,
            SelectedProvider: RuntimeBackendIds.AppleNative,
            ModelId: plan.ModelId,
            ModelAlias: plan.ModelAlias ?? AppleWorkerConstants.SpeechAnalyzerEngineFamily,
            ModelVariant: plan.Variant,
            BootstrapDetail: bootstrapDetail ?? accel?.Detail,
            BackendId: RuntimeBackendIds.AppleNative,
            BackendVersion: $"worker-{response.WorkerVersion};protocol-{response.ProtocolVersion}",
            RequestedAcceleration: ParseAccelerationOrNull(accel?.Requested) ?? plan.RequestedAcceleration ?? RuntimeAccelerationKind.Automatic,
            PlannedAcceleration: planned,
            VerifiedAcceleration: verified,
            ExecutionVerificationLevel: verificationLevel);
    }

    private static RuntimeAccelerationKind? ParseAccelerationOrNull(string? value)
    {
        if (string.IsNullOrWhiteSpace(value))
        {
            return null;
        }

        string normalized = value.Trim().ToLowerInvariant();
        if (normalized.Contains("ane", StringComparison.Ordinal))
        {
            return RuntimeAccelerationKind.Ane;
        }

        if (normalized.Contains("npu", StringComparison.Ordinal))
        {
            return RuntimeAccelerationKind.Npu;
        }

        if (normalized.Contains("gpu", StringComparison.Ordinal))
        {
            return RuntimeAccelerationKind.Gpu;
        }

        if (normalized.Contains("cpu", StringComparison.Ordinal) || normalized.Contains("bnns", StringComparison.Ordinal))
        {
            return RuntimeAccelerationKind.Cpu;
        }

        if (normalized.Contains("auto", StringComparison.Ordinal))
        {
            return RuntimeAccelerationKind.Automatic;
        }

        return RuntimeAccelerationKind.Other;
    }
}
