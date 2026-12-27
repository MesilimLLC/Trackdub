using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Inference.Runtime.Routing;

namespace Trackdub.Inference.Apple;

/// <summary>
/// Apple-native Metal MLX translation adapter backed by pinned 4-bit <c>Qwen3-4B-Instruct-2507</c>
/// in <c>trackdub-apple-worker</c>. Provides deterministic (<c>temperature = 0</c>) local translation
/// that works headlessly over SSH/CLI without Apple's GUI-gated <c>TranslationSession</c> XPC daemon.
/// </summary>
public sealed class MlxQwen3TranslationEngine(
    IAppleWorkerClient workerClient,
    string? modelDirectory = null,
    int? commandTimeoutSeconds = null)
    : ITranslationEngineAdapter, IStageRuntimeExecutionReporter
{
    private readonly IAppleWorkerClient workerClient = workerClient ?? throw new ArgumentNullException(nameof(workerClient));
    private readonly string? modelDirectory = string.IsNullOrWhiteSpace(modelDirectory) ? null : modelDirectory;

    public string EngineFamily => AppleWorkerConstants.MlxQwen3TranslationEngineFamily;

    public StageRuntimeExecutionSummary? LastExecutionSummary { get; private set; }

    public AppleWorkerMemorySnapshot? LastMemorySnapshot { get; private set; }

    public AppleWorkerResponse? LastWorkerResponse { get; private set; }

    public async Task<IReadOnlyList<TranslatedTextSegment>> TranslateAsync(
        TranslationRequest request,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        cancellationToken.ThrowIfCancellationRequested();

        if (string.IsNullOrWhiteSpace(request.SourceLanguage))
        {
            throw new ArgumentException("SourceLanguage must be provided.", nameof(request));
        }

        if (string.IsNullOrWhiteSpace(request.TargetLanguage))
        {
            throw new ArgumentException("TargetLanguage must be provided.", nameof(request));
        }

        if (request.Segments is null || request.Segments.Count == 0)
        {
            return [];
        }

        var inputSegments = new List<AppleTranslationSegmentInputPayload>(request.Segments.Count);
        foreach (TranslationInputSegment seg in request.Segments)
        {
            inputSegments.Add(new AppleTranslationSegmentInputPayload(
                Index: seg.Index,
                StartSeconds: seg.StartSeconds,
                EndSeconds: seg.EndSeconds,
                Text: seg.Text ?? string.Empty));
        }

        string effectiveDirectory = !string.IsNullOrWhiteSpace(request.ResolvedModelEntryPath)
            ? request.ResolvedModelEntryPath
            : modelDirectory ?? string.Empty;

        AppleWorkerResponse response = await workerClient.TranslateAsync(
            engineFamily: EngineFamily,
            sourceLanguage: request.SourceLanguage,
            targetLanguage: request.TargetLanguage,
            segments: inputSegments,
            modelDirectory: string.IsNullOrWhiteSpace(effectiveDirectory) ? null : effectiveDirectory,
            requestedAcceleration: "gpu",
            timeoutSeconds: commandTimeoutSeconds,
            cancellationToken: cancellationToken).ConfigureAwait(false);

        LastWorkerResponse = response;
        LastMemorySnapshot = response.Memory;

        if (!response.Ok)
        {
            AppleWorkerError error = response.Error ?? new AppleWorkerError("worker_error", "Apple worker returned an unspecified MLX translation failure.");
            LastExecutionSummary = BuildExecutionSummary(response, error.Message);
            throw new AppleWorkerException(error.Code, error.Message, error.Retryable, error.Detail);
        }

        AppleTranslatePayload payload = response.Translate
            ?? throw new AppleWorkerException("worker_invalid_payload", "Apple worker succeeded without a translate payload.");

        if (payload.Cancelled || cancellationToken.IsCancellationRequested)
        {
            LastExecutionSummary = BuildExecutionSummary(response, "MLX Qwen3-4B translation cancelled.");
            throw new OperationCanceledException("MLX Qwen3-4B translation was cancelled.", cancellationToken);
        }

        if (payload.Segments.Count != request.Segments.Count)
        {
            throw new AppleWorkerException(
                "segment_count_mismatch",
                $"MLX Qwen3-4B returned {payload.Segments.Count} translated segments for {request.Segments.Count} input segments.");
        }

        LastExecutionSummary = BuildExecutionSummary(response, bootstrapDetail: null);

        var translated = new List<TranslatedTextSegment>(payload.Segments.Count);
        foreach (AppleTranslatedSegmentOutputPayload seg in payload.Segments)
        {
            translated.Add(new TranslatedTextSegment(
                Index: seg.Index,
                StartSeconds: seg.StartSeconds,
                EndSeconds: seg.EndSeconds,
                Text: seg.Text));
        }

        return translated;
    }

    private StageRuntimeExecutionSummary BuildExecutionSummary(
        AppleWorkerResponse response,
        string? bootstrapDetail)
    {
        AppleWorkerAccelerationEvidence? accel = response.Acceleration;
        string verificationLevel = string.IsNullOrWhiteSpace(accel?.VerificationLevel)
            ? RuntimeExecutionVerificationLevels.Unverified
            : accel.VerificationLevel;

        RuntimeAccelerationKind? planned = AppleNativeNextWaveModelSpecs.ParsePlannedAcceleration(accel?.Planned)
            ?? RuntimeAccelerationKind.Gpu;
        RuntimeAccelerationKind? verified = RuntimeExecutionVerificationLevels.IsRuntimeVerified(verificationLevel)
            ? AppleNativeNextWaveModelSpecs.ParsePlannedAcceleration(accel?.Verified)
            : null;

        return new StageRuntimeExecutionSummary(
            RequestedProvider: accel?.Requested ?? "gpu",
            SelectedProvider: RuntimeBackendIds.AppleNative,
            ModelId: AppleWorkerConstants.MlxQwen3TranslationModelId,
            ModelAlias: EngineFamily,
            ModelVariant: "4bit",
            BootstrapDetail: bootstrapDetail ?? accel?.Detail,
            BackendId: RuntimeBackendIds.AppleNative,
            BackendVersion: $"worker-{response.WorkerVersion};protocol-{response.ProtocolVersion};mlx-{AppleWorkerConstants.MlxSwiftVersion}",
            RequestedAcceleration: RuntimeAccelerationKind.Gpu,
            PlannedAcceleration: planned,
            VerifiedAcceleration: verified,
            ExecutionVerificationLevel: verificationLevel);
    }
}
