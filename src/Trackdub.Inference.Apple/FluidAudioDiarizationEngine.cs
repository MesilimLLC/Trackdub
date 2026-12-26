using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Inference.Runtime.Routing;

namespace Trackdub.Inference.Apple;

/// <summary>
/// Neutral speaker-diarization adapter backed by FluidAudio in the Apple native Swift worker.
/// Enforces pinned CoreML model governance, CampPlus exclusion, and CompilePlanOnly vs
/// unverified runtime acceleration reporting.
/// </summary>
public sealed class FluidAudioDiarizationEngine(
    IAppleWorkerClient workerClient,
    string? modelDirectory = null,
    int? commandTimeoutSeconds = null)
    : ISpeakerDiarizationEngineAdapter, IStageRuntimeExecutionReporter
{
    private readonly IAppleWorkerClient workerClient = workerClient ?? throw new ArgumentNullException(nameof(workerClient));
    private readonly string? modelDirectory = string.IsNullOrWhiteSpace(modelDirectory) ? null : modelDirectory;

    public string EngineFamily => AppleWorkerConstants.FluidAudioEngineFamily;

    public StageRuntimeExecutionSummary? LastExecutionSummary { get; private set; }

    public AppleWorkerMemorySnapshot? LastMemorySnapshot { get; private set; }

    public AppleWorkerResponse? LastWorkerResponse { get; private set; }

    public Task<IReadOnlyList<DiarizedSpeakerTurn>> DiarizeAsync(
        string normalizedAudioPath,
        double durationSeconds,
        IReadOnlyList<SpeechRegion> speechRegions,
        CancellationToken cancellationToken) =>
        DiarizeAsync(
            new SpeakerDiarizationRequest(normalizedAudioPath, durationSeconds, speechRegions),
            cancellationToken);

    public Task<IReadOnlyList<DiarizedSpeakerTurn>> DiarizeAsync(
        SpeakerDiarizationRequest request,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        var defaultPlan = new StageRuntimePlan
        {
            Stage = RuntimeStage.Diarization,
            Status = StageRuntimePlanStatus.Ready,
            ModelId = AppleWorkerConstants.FluidAudioModelId,
            ModelAlias = EngineFamily,
            EngineFamily = EngineFamily,
            ExecutionProvider = ExecutionProviderKind.Cpu,
            BackendId = RuntimeBackendIds.AppleNative,
            RequestedAcceleration = RuntimeAccelerationKind.Automatic,
            PlannedAcceleration = RuntimeAccelerationKind.Automatic,
        };
        return DiarizeAsync(request, defaultPlan, cancellationToken);
    }

    public async Task<IReadOnlyList<DiarizedSpeakerTurn>> DiarizeAsync(
        SpeakerDiarizationRequest request,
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
                $"Audio file not found for FluidAudio diarization: '{request.NormalizedAudioPath}'.",
                request.NormalizedAudioPath);
        }

        string requestedAcceleration = MapRequestedAcceleration(plan.RequestedAcceleration ?? plan.PlannedAcceleration);
        AppleWorkerResponse response = await workerClient.DiarizeAsync(
            audioPath: request.NormalizedAudioPath,
            modelDirectory: modelDirectory,
            requestedAcceleration: requestedAcceleration,
            timeoutSeconds: commandTimeoutSeconds,
            cancellationToken: cancellationToken).ConfigureAwait(false);

        LastWorkerResponse = response;
        LastMemorySnapshot = response.Memory;

        if (!response.Ok)
        {
            AppleWorkerError error = response.Error ?? new AppleWorkerError("worker_error", "Apple worker returned an unspecified diarization failure.");
            LastExecutionSummary = BuildExecutionSummary(plan, response, error.Message);
            throw new AppleWorkerException(error.Code, error.Message, error.Retryable, error.Detail);
        }

        AppleDiarizePayload payload = response.Diarize
            ?? throw new AppleWorkerException("worker_invalid_payload", "Apple worker succeeded without a diarize payload.");

        if (payload.Cancelled || cancellationToken.IsCancellationRequested)
        {
            LastExecutionSummary = BuildExecutionSummary(plan, response, "Diarization cancelled.");
            throw new OperationCanceledException("FluidAudio diarization was cancelled.", cancellationToken);
        }

        LastExecutionSummary = BuildExecutionSummary(plan, response, bootstrapDetail: null);

        var turns = new List<DiarizedSpeakerTurn>(payload.Turns.Count);
        foreach (AppleDiarizedTurnPayload item in payload.Turns)
        {
            double start = Math.Max(0.0, item.StartSeconds);
            double end = Math.Max(start, item.EndSeconds);
            turns.Add(new DiarizedSpeakerTurn(
                SpeakerKey: string.IsNullOrWhiteSpace(item.SpeakerId) ? "speaker-unknown" : item.SpeakerId.Trim(),
                StartSeconds: start,
                EndSeconds: end,
                Confidence: item.QualityScore > 0 ? Math.Clamp(item.QualityScore, 0.0, 1.0) : null,
                HasOverlap: false));
        }

        return turns;
    }

    internal static string MapRequestedAcceleration(RuntimeAccelerationKind? acceleration) =>
        acceleration switch
        {
            RuntimeAccelerationKind.Cpu => "cpu",
            RuntimeAccelerationKind.Gpu => "gpu",
            RuntimeAccelerationKind.Ane => "ane",
            RuntimeAccelerationKind.Npu => "ane",
            _ => "automatic",
        };

    private StageRuntimeExecutionSummary BuildExecutionSummary(
        StageRuntimePlan plan,
        AppleWorkerResponse response,
        string? bootstrapDetail)
    {
        string requested = FluidAudioModelSpec.NormalizeComputeUnits(
            response.Acceleration?.Requested ?? MapRequestedAcceleration(plan.RequestedAcceleration));
        string verificationLevel = string.IsNullOrWhiteSpace(response.Acceleration?.VerificationLevel)
            ? RuntimeExecutionVerificationLevels.Unverified
            : response.Acceleration.VerificationLevel;

        RuntimeAccelerationKind? verified = RuntimeExecutionVerificationLevels.IsRuntimeVerified(verificationLevel)
            ? ParsePlannedAcceleration(response.Acceleration?.Verified)
            : null;
        RuntimeAccelerationKind? planned = ParsePlannedAcceleration(response.Acceleration?.Planned)
            ?? plan.PlannedAcceleration;

        return new StageRuntimeExecutionSummary(
            RequestedProvider: requested,
            SelectedProvider: RuntimeBackendIds.AppleNative,
            ModelId: plan.ModelId ?? AppleWorkerConstants.FluidAudioModelId,
            ModelAlias: plan.ModelAlias ?? EngineFamily,
            ModelVariant: AppleWorkerConstants.FluidAudioModelRevision,
            BootstrapDetail: bootstrapDetail ?? response.Acceleration?.Detail,
            BackendId: RuntimeBackendIds.AppleNative,
            BackendVersion: $"worker-{response.WorkerVersion};protocol-{response.ProtocolVersion}",
            RequestedAcceleration: plan.RequestedAcceleration ?? RuntimeAccelerationKind.Automatic,
            PlannedAcceleration: planned,
            VerifiedAcceleration: verified,
            ExecutionVerificationLevel: verificationLevel);
    }

    private static RuntimeAccelerationKind? ParsePlannedAcceleration(string? planned)
    {
        if (string.IsNullOrWhiteSpace(planned))
        {
            return null;
        }

        if (planned.Contains("ane", StringComparison.OrdinalIgnoreCase))
        {
            return RuntimeAccelerationKind.Ane;
        }

        if (planned.Contains("gpu", StringComparison.OrdinalIgnoreCase))
        {
            return RuntimeAccelerationKind.Gpu;
        }

        if (planned.Contains("cpu", StringComparison.OrdinalIgnoreCase))
        {
            return RuntimeAccelerationKind.Cpu;
        }

        return RuntimeAccelerationKind.Automatic;
    }
}
