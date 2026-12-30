using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Ggml.Audio;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Inference.Runtime.Routing;

namespace Trackdub.Inference.Ggml.Whisper;

/// <summary>
/// ASR adapter for the explicit whisper.cpp Vulkan lane. It preserves caller region indices, uses the
/// pipeline-normalized PCM WAV directly, and reports selected-device evidence without claiming per-operator
/// GPU execution that the whisper.cpp API cannot attest.
/// </summary>
public sealed class WhisperCppAudioTranscriptionEngine
    : IAudioTranscriptionEngineAdapter, IStageRuntimeExecutionReporter
{
    public const string EngineFamilyName = "whisper-cpp";

    private readonly IRuntimePlanner runtimePlanner;
    private readonly IRuntimePlanningPreferences? runtimePlanningPreferences;
    private readonly IWhisperCppRuntime runtime;
    private readonly WhisperCppTranscriber transcriber;

    public WhisperCppAudioTranscriptionEngine(
        IRuntimePlanner runtimePlanner,
        IWhisperCppRuntime runtime,
        IRuntimePlanningPreferences? runtimePlanningPreferences = null)
        : this(runtimePlanner, runtime, runtimePlanningPreferences, null)
    {
    }

    internal WhisperCppAudioTranscriptionEngine(
        IRuntimePlanner runtimePlanner,
        IWhisperCppRuntime runtime,
        IRuntimePlanningPreferences? runtimePlanningPreferences,
        WhisperCppTranscriber? transcriber)
    {
        this.runtimePlanner = runtimePlanner ?? throw new ArgumentNullException(nameof(runtimePlanner));
        this.runtime = runtime ?? throw new ArgumentNullException(nameof(runtime));
        this.runtimePlanningPreferences = runtimePlanningPreferences;
        this.transcriber = transcriber ?? new WhisperCppTranscriber(runtime);
    }

    public string EngineFamily => EngineFamilyName;

    public StageRuntimeExecutionSummary? LastExecutionSummary { get; private set; }

    public async Task<IReadOnlyList<RecognizedTranscriptSegment>> TranscribeAsync(
        string normalizedAudioPath,
        IReadOnlyList<SpeechRegion> regions,
        CancellationToken cancellationToken) =>
        await TranscribeAsync(
            new AudioTranscriptionRequest(normalizedAudioPath, regions),
            cancellationToken).ConfigureAwait(false);

    public async Task<IReadOnlyList<RecognizedTranscriptSegment>> TranscribeAsync(
        AudioTranscriptionRequest request,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        StageRuntimePlan plan = await PlanStageAsync(request, cancellationToken).ConfigureAwait(false);
        return await TranscribeAsync(request, plan, cancellationToken).ConfigureAwait(false);
    }

    public async Task<IReadOnlyList<RecognizedTranscriptSegment>> TranscribeAsync(
        AudioTranscriptionRequest request,
        StageRuntimePlan plan,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(request.Regions);
        EnsurePlanReady(plan);

        string modelPath = ResolvePlannedModelPath(plan);
        double durationSeconds = Pcm16WavFile.GetDurationSeconds(request.NormalizedAudioPath);
        IReadOnlyList<SpeechRegion> effectiveRegions = request.Regions;
        if (effectiveRegions.Count == 0)
        {
            if (durationSeconds >= 30.0)
            {
                LastExecutionSummary = CreatePlannedOnlySummary(plan,
                    $"ASR skipped: VAD detected no speech regions in {durationSeconds:F1}s audio.");
                return [];
            }

            effectiveRegions = [new SpeechRegion(0, 0.0, durationSeconds)];
        }

        IReadOnlyList<SpeechRegion> transcriptionRegions = effectiveRegions
            .Where(static region => region.EndSeconds > region.StartSeconds)
            .OrderBy(static region => region.Index)
            .ToArray();
        if (transcriptionRegions.Count == 0)
        {
            LastExecutionSummary = CreatePlannedOnlySummary(plan, "ASR skipped: every speech region was empty.");
            return [];
        }

        cancellationToken.ThrowIfCancellationRequested();
        IEnumerable<WhisperCppAudioRegion> audioRegions = ReadAudioRegions(
            request.NormalizedAudioPath,
            transcriptionRegions,
            cancellationToken);

        int threads = Math.Max(1, Math.Min(4, Environment.ProcessorCount));
        WhisperCppTranscriptionResult result = await transcriber.TranscribeAsync(
            modelPath,
            plan.DeviceIndex,
            plan.StrictAdmission,
            threads,
            request.SourceLanguage,
            translateToEnglish: false,
            audioRegions,
            cancellationToken).ConfigureAwait(false);

        LastExecutionSummary = CreateExecutionSummary(plan, result);
        return result.Segments;
    }

    private static IEnumerable<WhisperCppAudioRegion> ReadAudioRegions(
        string normalizedAudioPath,
        IEnumerable<SpeechRegion> regions,
        CancellationToken cancellationToken)
    {
        foreach (SpeechRegion region in regions)
        {
            cancellationToken.ThrowIfCancellationRequested();
            yield return new WhisperCppAudioRegion(
                region.Index,
                region.StartSeconds,
                region.EndSeconds,
                Pcm16WavFile.ReadRegionMono16K(
                    normalizedAudioPath,
                    region.StartSeconds,
                    region.EndSeconds));
        }
    }

    private async Task<StageRuntimePlan> PlanStageAsync(
        AudioTranscriptionRequest request,
        CancellationToken cancellationToken)
    {
        InferenceRequestOptions options = request.Options ?? InferenceRequestOptions.Default;
        return await runtimePlanner.PlanAsync(
            await StageRuntimePlanningRequestFactory.ApplyPreferredModelTierAsync(
                new StageRuntimePlanningRequest(
                    RuntimeStage.Asr,
                    options.NormalizedPreferredModelAlias,
                    SourceLanguage: request.SourceLanguage,
                    RequirePreferredModelAlias: options.RequirePreferredModelAlias,
                    PreferredExecutionProvider: ExecutionProviderRequest.ParsePreferredExecutionProvider(
                        options.PreferredExecutionProvider,
                        options.RequirePreferredExecutionProvider),
                    RequirePreferredExecutionProvider: options.RequirePreferredExecutionProvider,
                    PreferredModelVariantAlias: options.NormalizedPreferredModelVariantAlias),
                runtimePlanningPreferences,
                cancellationToken),
            cancellationToken).ConfigureAwait(false);
    }

    private static void EnsurePlanReady(StageRuntimePlan plan)
    {
        if (plan.IsRunnable() &&
            plan.Stage == RuntimeStage.Asr &&
            plan.ExecutionProvider is ExecutionProviderKind.Vulkan &&
            string.Equals(plan.EngineFamily, EngineFamilyName, StringComparison.OrdinalIgnoreCase) &&
            RuntimeBackendIds.IsGgml(plan.BackendId) &&
            !string.IsNullOrWhiteSpace(plan.ModelAlias))
        {
            return;
        }

        throw new InvalidOperationException(
            plan.Fallback?.Detail ??
            "whisper.cpp requires a ready explicit GGML/Vulkan ASR plan.");
    }

    private static string ResolvePlannedModelPath(StageRuntimePlan plan)
    {
        if (!string.IsNullOrWhiteSpace(plan.ModelEntryPath) && File.Exists(plan.ModelEntryPath))
        {
            return Path.GetFullPath(plan.ModelEntryPath);
        }

        if (!string.IsNullOrWhiteSpace(plan.ModelRootPath) && !string.IsNullOrWhiteSpace(plan.ModelEntryRelativePath))
        {
            string path = Path.GetFullPath(Path.Join(plan.ModelRootPath, plan.ModelEntryRelativePath));
            if (File.Exists(path))
            {
                return path;
            }
        }

        throw new FileNotFoundException(
            $"The whisper.cpp model entry for '{plan.ModelAlias}' is not present in the local cache.",
            plan.ModelEntryPath ?? plan.ModelEntryRelativePath);
    }

    private static StageRuntimeExecutionSummary CreateExecutionSummary(
        StageRuntimePlan plan,
        WhisperCppTranscriptionResult result)
    {
        string provider = ExecutionProviderTokens.ToCanonicalTag(plan.ExecutionProvider ?? ExecutionProviderKind.Vulkan);
        string detail = result.LibraryVersion is null
            ? "whisper.cpp did not open the model because no audio region required transcription."
            : $"whisper.cpp {result.LibraryVersion} initialized '{result.DeviceDescription}' (ggml device {result.DeviceIndex}). " +
              "Acceleration evidence is selected-device initialization only; per-operator GPU execution is not attested.";
        return new StageRuntimeExecutionSummary(
            provider,
            provider,
            plan.ModelId,
            plan.ModelAlias,
            plan.Variant,
            detail,
            RuntimeBackendIds.Ggml,
            result.LibraryVersion,
            RuntimeAccelerationKind.Gpu,
            RuntimeAccelerationKind.Gpu,
            VerifiedAcceleration: null,
            RuntimeExecutionVerificationLevels.SelectedProviderOnly);
    }

    private static StageRuntimeExecutionSummary CreatePlannedOnlySummary(StageRuntimePlan plan, string bootstrapDetail) =>
        new(
            ExecutionProviderTokens.ToCanonicalTag(plan.ExecutionProvider ?? ExecutionProviderKind.Vulkan),
            "not-run",
            plan.ModelId,
            plan.ModelAlias,
            plan.Variant,
            bootstrapDetail,
            RuntimeBackendIds.Ggml,
            plan.BackendVersion,
            RuntimeAccelerationKind.Gpu,
            RuntimeAccelerationKind.Gpu,
            VerifiedAcceleration: null,
            RuntimeExecutionVerificationLevels.SelectedProviderOnly);
}
