using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Inference.Runtime.Routing;

namespace Trackdub.Inference.Apple;

/// <summary>
/// Apple-native Metal MLX TTS adapter backed by pinned 8-bit <c>Qwen3-TTS-12Hz-0.6B-CustomVoice</c>
/// in <c>trackdub-apple-worker</c>. Supports Qwen3 CustomVoice preset voices (<c>qwen3:*</c>) and
/// reference-clip voice cloning while clearing MLX's Metal buffer cache after each request. Clone requests require
/// session voice-clone consent (<see cref="IConsentService"/>) and a reference transcript; the pinned
/// engine exposes no speaking-rate control, so non-1.0 speeds are rejected rather than ignored.
/// </summary>
public sealed class MlxQwen3TtsEngine(
    IAppleWorkerClient workerClient,
    IConsentService? consentService = null,
    string? modelDirectory = null,
    int? commandTimeoutSeconds = null)
    : ITtsEngineAdapter, ITtsEngineWithExecutionSummary, IStageRuntimeExecutionReporter
{
    private readonly IAppleWorkerClient workerClient = workerClient ?? throw new ArgumentNullException(nameof(workerClient));
    private readonly IConsentService? consentService = consentService;
    private readonly string? modelDirectory = string.IsNullOrWhiteSpace(modelDirectory) ? null : modelDirectory;

    public string EngineFamily => AppleWorkerConstants.MlxQwen3TtsEngineFamily;

    public StageRuntimeExecutionSummary? LastExecutionSummary { get; private set; }

    public AppleWorkerMemorySnapshot? LastMemorySnapshot { get; private set; }

    public AppleWorkerResponse? LastWorkerResponse { get; private set; }

    public Task<TtsSynthesisResult> SynthesizeAsync(
        TtsSynthesisRequest request,
        CancellationToken cancellationToken) =>
        SynthesizeAsync(request, CreateDefaultPlan(), cancellationToken);

    public async Task<TtsSynthesisResult> SynthesizeAsync(
        TtsSynthesisRequest request,
        StageRuntimePlan plan,
        CancellationToken cancellationToken)
    {
        (TtsSynthesisResult result, StageRuntimeExecutionSummary? summary) = await SynthesizeCoreAsync(request, plan, cancellationToken).ConfigureAwait(false);
        LastExecutionSummary = summary;
        return result;
    }

    public async Task<(TtsSynthesisResult Result, StageRuntimeExecutionSummary? Summary)> SynthesizeWithSummaryAsync(
        TtsSynthesisRequest request,
        CancellationToken cancellationToken)
    {
        // The summary travels with the call result instead of being read back from the shared
        // LastExecutionSummary property, so concurrent calls cannot receive each other's summary.
        (TtsSynthesisResult result, StageRuntimeExecutionSummary? summary) = await SynthesizeCoreAsync(request, CreateDefaultPlan(), cancellationToken).ConfigureAwait(false);
        LastExecutionSummary = summary;
        return (result, summary);
    }

    private async Task<(TtsSynthesisResult Result, StageRuntimeExecutionSummary? Summary)> SynthesizeCoreAsync(
        TtsSynthesisRequest request,
        StageRuntimePlan plan,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(plan);
        cancellationToken.ThrowIfCancellationRequested();

        if (string.IsNullOrWhiteSpace(request.Text))
        {
            throw new ArgumentException("Synthesis text must not be empty.", nameof(request));
        }

        if (request.VoiceCloneReference is not null)
        {
            // Fail closed: a clone request without verifiable session consent is rejected,
            // including when no consent service is wired into this adapter. Cloud-egress
            // consent is a separate gate and is not a substitute for voice-clone consent.
            if (consentService?.IsVoiceCloningConsentGranted != true)
            {
                throw new ConsentRequiredException();
            }

            if (string.IsNullOrWhiteSpace(request.VoiceCloneReference.ReferenceTranscript))
            {
                throw new TtsReferenceTextRequiredException();
            }
        }

        if (request.Speed != 1.0f)
        {
            throw new NotSupportedException(
                $"MLX Qwen3-TTS does not support speaking-rate adjustment (requested speed {request.Speed}); " +
                "the pinned mlx-audio engine exposes no speed control. Use speed 1.0 or select an engine that supports speed.");
        }

        string? referenceAudioPath = request.VoiceCloneReference?.ReferenceClipPath;
        if (!string.IsNullOrWhiteSpace(referenceAudioPath) && !File.Exists(referenceAudioPath))
        {
            throw new FileNotFoundException(
                $"Voice-clone reference audio file not found: '{referenceAudioPath}'.",
                referenceAudioPath);
        }

        string voiceId = string.IsNullOrWhiteSpace(request.Voice?.VoiceId)
            ? AppleWorkerConstants.MlxQwen3TtsDefaultVoiceId
            : request.Voice.VoiceId;
        string requestedAcceleration = AppleNativeNextWaveModelSpecs.MapRequestedAcceleration(plan.PlannedAcceleration, defaultValue: "gpu");
        string tempWavPath = Path.Join(Path.GetTempPath(), $"trackdub-mlx-qwen3-tts-{Guid.NewGuid():N}.wav");

        try
        {
            AppleWorkerResponse response = await workerClient.SynthesizeAsync(
                engineFamily: EngineFamily,
                text: request.Text,
                outputAudioPath: tempWavPath,
                targetLanguage: request.LanguageCode,
                voiceId: voiceId,
                speed: request.Speed,
                referenceAudioPath: referenceAudioPath,
                referenceText: request.VoiceCloneReference?.ReferenceTranscript,
                modelDirectory: modelDirectory,
                requestedAcceleration: requestedAcceleration,
                timeoutSeconds: commandTimeoutSeconds,
                cancellationToken: cancellationToken).ConfigureAwait(false);

            LastWorkerResponse = response;
            LastMemorySnapshot = response.Memory;

            if (!response.Ok)
            {
                AppleWorkerError error = response.Error ?? new AppleWorkerError("worker_error", "Apple worker returned an unspecified MLX Qwen3-TTS failure.");
                LastExecutionSummary = BuildExecutionSummary(plan, response, error.Message);
                throw new AppleWorkerException(error.Code, error.Message, error.Retryable, error.Detail);
            }

            AppleSynthesizePayload payload = response.Synthesize
                ?? throw new AppleWorkerException("worker_invalid_payload", "Apple worker succeeded without a synthesize payload.");

            if (payload.Cancelled || cancellationToken.IsCancellationRequested)
            {
                LastExecutionSummary = BuildExecutionSummary(plan, response, "MLX Qwen3-TTS synthesis cancelled.");
                throw new OperationCanceledException("MLX Qwen3-TTS synthesis was cancelled.", cancellationToken);
            }

            string wavFile = File.Exists(payload.OutputAudioPath) ? payload.OutputAudioPath : tempWavPath;
            if (!File.Exists(wavFile))
            {
                throw new AppleWorkerException("missing_synthesized_audio", $"MLX Qwen3-TTS did not write WAV output at '{wavFile}'.");
            }

            byte[] wavBytes = await File.ReadAllBytesAsync(wavFile, cancellationToken).ConfigureAwait(false);
            if (wavBytes.Length <= 44 || payload.DurationSamples <= 0 || payload.SampleRateHz <= 0)
            {
                throw new AppleWorkerException("empty_synthesized_audio", "MLX Qwen3-TTS returned an empty WAV payload.");
            }

            StageRuntimeExecutionSummary summary = BuildExecutionSummary(plan, response, bootstrapDetail: null);
            return (new TtsSynthesisResult(
                WavBytes: wavBytes,
                DurationSamples: payload.DurationSamples,
                SampleRate: payload.SampleRateHz,
                ModelId: plan.ModelId ?? AppleWorkerConstants.MlxQwen3TtsModelId,
                VoiceId: payload.VoiceId,
                Provider: RuntimeBackendIds.AppleNative), summary);
        }
        finally
        {
            TryDeleteFile(tempWavPath);
        }
    }

    private StageRuntimePlan CreateDefaultPlan() =>
        new()
        {
            Stage = RuntimeStage.Tts,
            Status = StageRuntimePlanStatus.Ready,
            ModelId = AppleWorkerConstants.MlxQwen3TtsModelId,
            ModelAlias = EngineFamily,
            Variant = "0.6B-8bit",
            EngineFamily = EngineFamily,
            ExecutionProvider = ExecutionProviderKind.Cpu,
            BackendId = RuntimeBackendIds.AppleNative,
            RequestedAcceleration = RuntimeAccelerationKind.Gpu,
            PlannedAcceleration = RuntimeAccelerationKind.Gpu,
        };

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
            RequestedProvider: accel?.Requested ?? "gpu",
            SelectedProvider: RuntimeBackendIds.AppleNative,
            ModelId: plan.ModelId ?? AppleWorkerConstants.MlxQwen3TtsModelId,
            ModelAlias: plan.ModelAlias ?? EngineFamily,
            ModelVariant: plan.Variant ?? "0.6B-8bit",
            BootstrapDetail: bootstrapDetail ?? accel?.Detail,
            BackendId: RuntimeBackendIds.AppleNative,
            BackendVersion: $"worker-{response.WorkerVersion};protocol-{response.ProtocolVersion};mlx-{AppleWorkerConstants.MlxSwiftVersion}",
            RequestedAcceleration: plan.RequestedAcceleration ?? RuntimeAccelerationKind.Gpu,
            PlannedAcceleration: planned,
            VerifiedAcceleration: verified,
            ExecutionVerificationLevel: verificationLevel);
    }

    private static void TryDeleteFile(string path)
    {
        try
        {
            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }
        catch (IOException ex)
        {
            // Intentional best-effort cleanup: a failed temp-file delete must not fail synthesis.
            System.Diagnostics.Trace.TraceWarning($"Could not delete temporary file '{path}': {ex.Message}");
        }
        catch (UnauthorizedAccessException ex)
        {
            // Intentional best-effort cleanup: insufficient permissions must not fail synthesis.
            System.Diagnostics.Trace.TraceWarning($"Could not delete temporary file '{path}': {ex.Message}");
        }
    }
}
