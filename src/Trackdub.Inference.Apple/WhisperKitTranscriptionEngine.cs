using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Inference.Runtime.Routing;

namespace Trackdub.Inference.Apple;

/// <summary>
/// Apple-native ASR adapter backed by WhisperKit Core ML in <c>trackdub-apple-worker</c>.
/// Defaults to the palettized 632 MB <c>large-v3_turbo</c> variant (or explicit <c>small</c> / <c>base</c>)
/// so models fit M1/M-series ANE limits instead of falling back to the 3.05 GB unquantized FP16 bundle.
/// </summary>
public sealed class WhisperKitTranscriptionEngine(
    IAppleWorkerClient workerClient,
    string? defaultModelVariant = null,
    string? modelDirectory = null,
    bool allowUnquantizedTurbo = false,
    int? commandTimeoutSeconds = null)
    : IAudioTranscriptionEngineAdapter, IStageRuntimeExecutionReporter
{
    private readonly IAppleWorkerClient workerClient = workerClient ?? throw new ArgumentNullException(nameof(workerClient));
    private readonly string? modelDirectory = string.IsNullOrWhiteSpace(modelDirectory) ? null : modelDirectory;
    private readonly string resolvedDefaultVariant = AppleNativeNextWaveModelSpecs.ResolveWhisperKitVariant(
        defaultModelVariant,
        allowUnquantizedTurbo);

    public string EngineFamily => AppleWorkerConstants.WhisperKitEngineFamily;

    public string DefaultModelVariant => resolvedDefaultVariant;

    public StageRuntimeExecutionSummary? LastExecutionSummary { get; private set; }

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
            ModelId = AppleWorkerConstants.WhisperKitModelId,
            ModelAlias = EngineFamily,
            Variant = resolvedDefaultVariant,
            EngineFamily = EngineFamily,
            ExecutionProvider = ExecutionProviderKind.Cpu,
            BackendId = RuntimeBackendIds.AppleNative,
            RequestedAcceleration = RuntimeAccelerationKind.Automatic,
            PlannedAcceleration = RuntimeAccelerationKind.Ane,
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
                $"Audio file not found for WhisperKit transcription: '{request.NormalizedAudioPath}'.",
                request.NormalizedAudioPath);
        }

        string variant = AppleNativeNextWaveModelSpecs.ResolveWhisperKitVariant(
            plan.Variant ?? resolvedDefaultVariant,
            allowUnquantizedTurbo);
        string? sourceLanguage = SpeechAnalyzerAudioTranscriptionEngine.TryNormalizeLocale(request.SourceLanguage);
        string requestedAcceleration = AppleNativeNextWaveModelSpecs.MapRequestedAcceleration(plan.PlannedAcceleration);
        bool expectSpeech = request.Regions is null || request.Regions.Count > 0;

        AppleWorkerResponse response = await workerClient.TranscribeEngineAsync(
            engineFamily: EngineFamily,
            audioPath: request.NormalizedAudioPath,
            locale: null,
            sourceLanguage: sourceLanguage,
            modelVariant: variant,
            modelDirectory: modelDirectory,
            requestedAcceleration: requestedAcceleration,
            allowUnquantizedTurbo: allowUnquantizedTurbo,
            failOnEmptyFinal: expectSpeech,
            timeoutSeconds: commandTimeoutSeconds,
            cancellationToken: cancellationToken).ConfigureAwait(false);

        LastWorkerResponse = response;
        LastMemorySnapshot = response.Memory;

        if (!response.Ok)
        {
            AppleWorkerError error = response.Error ?? new AppleWorkerError("worker_error", "Apple worker returned an unspecified WhisperKit ASR failure.");
            LastExecutionSummary = BuildExecutionSummary(plan, variant, response, error.Message);
            throw new AppleWorkerException(error.Code, error.Message, error.Retryable, error.Detail);
        }

        AppleTranscribePayload payload = response.Transcribe
            ?? throw new AppleWorkerException("worker_invalid_payload", "Apple worker succeeded without a transcribe payload.");

        if (payload.Cancelled || cancellationToken.IsCancellationRequested)
        {
            LastExecutionSummary = BuildExecutionSummary(plan, variant, response, "WhisperKit transcription cancelled.");
            throw new OperationCanceledException("WhisperKit transcription was cancelled.", cancellationToken);
        }

        IReadOnlyList<AppleTranscriptSegmentPayload> finalPayloads = payload.FinalSegments
            .Where(static s => s.IsFinal && !string.IsNullOrWhiteSpace(s.Text))
            .ToArray();

        if (expectSpeech && finalPayloads.Count == 0)
        {
            LastExecutionSummary = BuildExecutionSummary(plan, variant, response, "WhisperKit returned zero final transcript segments.");
            throw new AppleWorkerException("empty_final_transcript", "WhisperKit completed with zero final transcript segments.");
        }

        LastExecutionSummary = BuildExecutionSummary(plan, variant, response, bootstrapDetail: null);

        var segments = new List<RecognizedTranscriptSegment>(finalPayloads.Count);
        for (int i = 0; i < finalPayloads.Count; i++)
        {
            AppleTranscriptSegmentPayload item = finalPayloads[i];
            double start = Math.Max(0.0, item.StartSeconds);
            double end = Math.Max(start, item.EndSeconds);
            string text = StripSpecialTokens(item.Text);
            if (string.IsNullOrWhiteSpace(text))
            {
                continue;
            }

            segments.Add(new RecognizedTranscriptSegment(
                Index: segments.Count,
                StartSeconds: start,
                EndSeconds: end,
                Text: text,
                DetectedLanguage: payload.Locale ?? sourceLanguage));
        }

        if (expectSpeech && segments.Count == 0)
        {
            LastExecutionSummary = BuildExecutionSummary(plan, variant, response, "WhisperKit returned zero final transcript segments.");
            throw new AppleWorkerException("empty_final_transcript", "WhisperKit completed with zero final transcript segments.");
        }

        return segments;
    }

    private StageRuntimeExecutionSummary BuildExecutionSummary(
        StageRuntimePlan plan,
        string resolvedVariant,
        AppleWorkerResponse response,
        string? bootstrapDetail)
    {
        AppleWorkerAccelerationEvidence? accel = response.Acceleration;
        string verificationLevel = string.IsNullOrWhiteSpace(accel?.VerificationLevel)
            ? RuntimeExecutionVerificationLevels.Unverified
            : accel.VerificationLevel;

        RuntimeAccelerationKind? planned = AppleNativeNextWaveModelSpecs.ParsePlannedAcceleration(accel?.Planned)
            ?? plan.PlannedAcceleration;
        RuntimeAccelerationKind? verified = RuntimeExecutionVerificationLevels.IsRuntimeVerified(verificationLevel)
            ? AppleNativeNextWaveModelSpecs.ParsePlannedAcceleration(accel?.Verified)
            : null;

        string requestedAcceleration = accel?.Requested
            ?? AppleNativeNextWaveModelSpecs.MapRequestedAcceleration(plan.PlannedAcceleration);
        string? selectedProvider = AppleNativeExecutionReporting.ResolveActualProvider(
            inferenceSucceeded: response.Ok,
            requestedAcceleration: requestedAcceleration,
            accel: accel,
            cpuOnlyConfigurationEnforced: string.Equals(requestedAcceleration, "cpu", StringComparison.OrdinalIgnoreCase));

        return new StageRuntimeExecutionSummary(
            RequestedProvider: accel?.Requested ?? "automatic",
            SelectedProvider: selectedProvider ?? "automatic",
            ModelId: plan.ModelId ?? AppleWorkerConstants.WhisperKitModelId,
            ModelAlias: plan.ModelAlias ?? EngineFamily,
            ModelVariant: resolvedVariant,
            BootstrapDetail: bootstrapDetail ?? accel?.Detail,
            BackendId: RuntimeBackendIds.AppleNative,
            BackendVersion: $"worker-{response.WorkerVersion};protocol-{response.ProtocolVersion}",
            RequestedAcceleration: plan.RequestedAcceleration ?? RuntimeAccelerationKind.Automatic,
            PlannedAcceleration: planned,
            VerifiedAcceleration: verified,
            ExecutionVerificationLevel: verificationLevel);
    }

    internal static string StripSpecialTokens(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
        {
            return string.Empty;
        }

        var builder = new System.Text.StringBuilder(text.Length);
        int index = 0;
        while (index < text.Length)
        {
            if (index + 1 < text.Length && text[index] == '<' && text[index + 1] == '|')
            {
                int close = text.IndexOf("|>", index + 2, StringComparison.Ordinal);
                if (close >= 0)
                {
                    index = close + 2;
                    continue;
                }
            }

            builder.Append(text[index]);
            index++;
        }

        return string.Join(' ', builder.ToString().Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries));
    }
}
