using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Inference.Runtime.Routing;

namespace Trackdub.Inference.Apple;

/// <summary>
/// Apple-native ASR adapter backed by FluidAudio Parakeet TDT 0.6B v3 Core ML in <c>trackdub-apple-worker</c>.
/// Enforces honest readiness (never silently fakes missing Core ML bundles) and reports
/// <c>CompilePlanOnly</c> acceleration with <c>aned</c> daemon memory-scope attribution.
/// </summary>
public sealed class FluidAudioParakeetTranscriptionEngine(
    IAppleWorkerClient workerClient,
    string? modelDirectory = null,
    int? commandTimeoutSeconds = null)
    : IAudioTranscriptionEngineAdapter, IStageRuntimeExecutionReporter
{
    private readonly IAppleWorkerClient workerClient = workerClient ?? throw new ArgumentNullException(nameof(workerClient));
    private readonly string? modelDirectory = string.IsNullOrWhiteSpace(modelDirectory) ? null : modelDirectory;

    public string EngineFamily => AppleWorkerConstants.FluidAudioParakeetEngineFamily;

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
            ModelId = AppleWorkerConstants.FluidAudioParakeetModelId,
            ModelAlias = EngineFamily,
            Variant = AppleWorkerConstants.FluidAudioParakeetModelRevision,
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
                $"Audio file not found for FluidAudio Parakeet transcription: '{request.NormalizedAudioPath}'.",
                request.NormalizedAudioPath);
        }

        string locale = SpeechAnalyzerAudioTranscriptionEngine.NormalizeLocale(request.SourceLanguage);
        string requestedAcceleration = AppleNativeNextWaveModelSpecs.MapRequestedAcceleration(plan.PlannedAcceleration);
        bool expectSpeech = request.Regions is null || request.Regions.Count > 0;

        AppleWorkerResponse response = await workerClient.TranscribeEngineAsync(
            engineFamily: EngineFamily,
            audioPath: request.NormalizedAudioPath,
            locale: locale,
            modelVariant: AppleWorkerConstants.FluidAudioParakeetModelRevision,
            modelDirectory: modelDirectory,
            requestedAcceleration: requestedAcceleration,
            allowUnquantizedTurbo: false,
            failOnEmptyFinal: expectSpeech,
            timeoutSeconds: commandTimeoutSeconds,
            cancellationToken: cancellationToken).ConfigureAwait(false);

        LastWorkerResponse = response;
        LastMemorySnapshot = response.Memory;

        if (!response.Ok)
        {
            AppleWorkerError error = response.Error ?? new AppleWorkerError("worker_error", "Apple worker returned an unspecified Parakeet ASR failure.");
            LastExecutionSummary = BuildExecutionSummary(plan, response, error.Message);
            throw new AppleWorkerException(error.Code, error.Message, error.Retryable, error.Detail);
        }

        AppleTranscribePayload payload = response.Transcribe
            ?? throw new AppleWorkerException("worker_invalid_payload", "Apple worker succeeded without a transcribe payload.");

        if (payload.Cancelled || cancellationToken.IsCancellationRequested)
        {
            LastExecutionSummary = BuildExecutionSummary(plan, response, "FluidAudio Parakeet transcription cancelled.");
            throw new OperationCanceledException("FluidAudio Parakeet transcription was cancelled.", cancellationToken);
        }

        IReadOnlyList<AppleTranscriptSegmentPayload> finalPayloads = payload.FinalSegments
            .Where(static s => s.IsFinal && !string.IsNullOrWhiteSpace(s.Text))
            .ToArray();

        if (expectSpeech && finalPayloads.Count == 0)
        {
            LastExecutionSummary = BuildExecutionSummary(plan, response, "FluidAudio Parakeet returned zero final transcript segments.");
            throw new AppleWorkerException("empty_final_transcript", "FluidAudio Parakeet completed with zero final transcript segments.");
        }

        LastExecutionSummary = BuildExecutionSummary(plan, response, bootstrapDetail: null);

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

    private StageRuntimeExecutionSummary BuildExecutionSummary(
        StageRuntimePlan plan,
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

        return new StageRuntimeExecutionSummary(
            RequestedProvider: accel?.Requested ?? "automatic",
            SelectedProvider: RuntimeBackendIds.AppleNative,
            ModelId: plan.ModelId ?? AppleWorkerConstants.FluidAudioParakeetModelId,
            ModelAlias: plan.ModelAlias ?? EngineFamily,
            ModelVariant: plan.Variant ?? AppleWorkerConstants.FluidAudioParakeetModelRevision,
            BootstrapDetail: bootstrapDetail ?? accel?.Detail,
            BackendId: RuntimeBackendIds.AppleNative,
            BackendVersion: $"worker-{response.WorkerVersion};protocol-{response.ProtocolVersion}",
            RequestedAcceleration: plan.RequestedAcceleration ?? RuntimeAccelerationKind.Automatic,
            PlannedAcceleration: planned,
            VerifiedAcceleration: verified,
            ExecutionVerificationLevel: verificationLevel);
    }
}
