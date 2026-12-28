using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Inference.Runtime.Routing;

namespace Trackdub.Inference.Apple;

/// <summary>
/// Apple-native TTS adapter backed by FluidAudio Kokoro 82M Core ML v3 in <c>trackdub-apple-worker</c>.
/// Uses OS-safe Core ML compute routing (avoiding macOS 27 MPSGraph and PostAlbert 48-token pitfalls).
/// </summary>
public sealed class FluidAudioKokoroTtsEngine(
    IAppleWorkerClient workerClient,
    string? modelDirectory = null,
    int? commandTimeoutSeconds = null)
    : ITtsEngineAdapter, ITtsEngineWithExecutionSummary, IStageRuntimeExecutionReporter
{
    private readonly IAppleWorkerClient workerClient = workerClient ?? throw new ArgumentNullException(nameof(workerClient));
    private readonly string? modelDirectory = string.IsNullOrWhiteSpace(modelDirectory) ? null : modelDirectory;

    public string EngineFamily => AppleWorkerConstants.FluidAudioKokoroEngineFamily;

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

        string voiceId = string.IsNullOrWhiteSpace(request.Voice?.VoiceId)
            ? AppleWorkerConstants.FluidAudioKokoroDefaultVoiceId
            : request.Voice.VoiceId;
        string requestedAcceleration = AppleNativeNextWaveModelSpecs.MapRequestedAcceleration(plan.PlannedAcceleration);
        string tempWavPath = Path.Join(Path.GetTempPath(), $"trackdub-kokoro-coreml-{Guid.NewGuid():N}.wav");

        try
        {
            AppleWorkerResponse response = await workerClient.SynthesizeAsync(
                engineFamily: EngineFamily,
                text: request.Text,
                outputAudioPath: tempWavPath,
                targetLanguage: request.LanguageCode,
                voiceId: voiceId,
                speed: request.Speed,
                modelDirectory: modelDirectory,
                requestedAcceleration: requestedAcceleration,
                timeoutSeconds: commandTimeoutSeconds,
                cancellationToken: cancellationToken).ConfigureAwait(false);

            LastWorkerResponse = response;
            LastMemorySnapshot = response.Memory;

            if (!response.Ok)
            {
                AppleWorkerError error = response.Error ?? new AppleWorkerError("worker_error", "Apple worker returned an unspecified Kokoro TTS failure.");
                LastExecutionSummary = BuildExecutionSummary(plan, response, error.Message);
                throw new AppleWorkerException(error.Code, error.Message, error.Retryable, error.Detail);
            }

            AppleSynthesizePayload payload = response.Synthesize
                ?? throw new AppleWorkerException("worker_invalid_payload", "Apple worker succeeded without a synthesize payload.");

            if (payload.Cancelled || cancellationToken.IsCancellationRequested)
            {
                LastExecutionSummary = BuildExecutionSummary(plan, response, "FluidAudio Kokoro synthesis cancelled.");
                throw new OperationCanceledException("FluidAudio Kokoro synthesis was cancelled.", cancellationToken);
            }

            string wavFile = File.Exists(payload.OutputAudioPath) ? payload.OutputAudioPath : tempWavPath;
            if (!File.Exists(wavFile))
            {
                throw new AppleWorkerException("missing_synthesized_audio", $"FluidAudio Kokoro did not write WAV output at '{wavFile}'.");
            }

            byte[] wavBytes = await File.ReadAllBytesAsync(wavFile, cancellationToken).ConfigureAwait(false);
            if (wavBytes.Length <= 44 || payload.DurationSamples <= 0 || payload.SampleRateHz <= 0)
            {
                throw new AppleWorkerException("empty_synthesized_audio", "FluidAudio Kokoro returned an empty WAV payload.");
            }

            StageRuntimeExecutionSummary summary = BuildExecutionSummary(plan, response, bootstrapDetail: null);
            return (new TtsSynthesisResult(
                WavBytes: wavBytes,
                DurationSamples: payload.DurationSamples,
                SampleRate: payload.SampleRateHz,
                ModelId: plan.ModelId ?? AppleWorkerConstants.FluidAudioKokoroModelId,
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
            ModelId = AppleWorkerConstants.FluidAudioKokoroModelId,
            ModelAlias = EngineFamily,
            Variant = AppleWorkerConstants.FluidAudioKokoroModelRevision,
            EngineFamily = EngineFamily,
            ExecutionProvider = ExecutionProviderKind.Cpu,
            BackendId = RuntimeBackendIds.AppleNative,
            RequestedAcceleration = RuntimeAccelerationKind.Automatic,
            PlannedAcceleration = RuntimeAccelerationKind.Ane,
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
            RequestedProvider: accel?.Requested ?? "automatic",
            SelectedProvider: RuntimeBackendIds.AppleNative,
            ModelId: plan.ModelId ?? AppleWorkerConstants.FluidAudioKokoroModelId,
            ModelAlias: plan.ModelAlias ?? EngineFamily,
            ModelVariant: plan.Variant ?? AppleWorkerConstants.FluidAudioKokoroModelRevision,
            BootstrapDetail: bootstrapDetail ?? accel?.Detail,
            BackendId: RuntimeBackendIds.AppleNative,
            BackendVersion: $"worker-{response.WorkerVersion};protocol-{response.ProtocolVersion}",
            RequestedAcceleration: plan.RequestedAcceleration ?? RuntimeAccelerationKind.Automatic,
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
