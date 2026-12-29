using System.Diagnostics;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Worker;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.LipSynthesis;

/// <summary>Trackdub's conservative temporal face repair adapter. Native CUDA phases
/// execute in a dedicated worker; unsupported inputs and unqualified assets preserve
/// original footage instead of falling through to the legacy single-frame graph.</summary>
public sealed class LatentSyncOnnxLipSynthesisEngine(
    IRuntimePlanner runtimePlanner,
    BenchmarkModelPathResolver modelPathResolver,
    IVideoFrameExtractor frameExtractor,
    IVideoFrameAssembler frameAssembler,
    IAudioSegmentExtractor audioExtractor,
    BundledModelManifestRegistry manifestRegistry,
    LatentSyncDedicatedWorkerClient? worker = null)
    : ILipSynthesisEngine, IStageRuntimeExecutionReporter
{
    public StageRuntimeExecutionSummary? LastExecutionSummary { get; private set; }

    public bool SupportsApprovedFaceAnchor(string? preferredModelAlias) => true;

    public bool IsAvailable
    {
        get
        {
            if (!HasValidatedRepairPipeline() || worker?.IsInstalled != true ||
                frameExtractor is not IFixedRateVideoFrameExtractor || !OperatingSystem.IsWindows())
                return false;
            try
            {
                if (!manifestRegistry.TryResolve($"{LatentSyncTemporalBundle.ModelId}@{LatentSyncTemporalBundle.Variant}", out var entry) ||
                    entry is null || !entry.Entry.CommercialAllowed || !entry.Entry.CommercialSafeMode)
                    return false;
                BenchmarkModelResolutionResult discovery = modelPathResolver.Discover(LatentSyncTemporalBundle.ModelId);
                return string.IsNullOrWhiteSpace(discovery.Error) && discovery.Candidates.Any(candidate =>
                    string.Equals(candidate.VariantAlias, LatentSyncTemporalBundle.Variant, StringComparison.OrdinalIgnoreCase) &&
                    candidate.RootDirectory is { } root && LatentSyncTemporalBundle.RequiredFiles.All(file =>
                        entry.Entry.DownloadFileHashes.ContainsKey(file) && File.Exists(Path.Join(root, file))));
            }
            catch
            {
                return false;
            }
        }
    }

    public bool IsExperimental => !HasValidatedRepairPipeline() ||
        !manifestRegistry.TryResolve($"{LatentSyncTemporalBundle.ModelId}@{LatentSyncTemporalBundle.Variant}", out var entry) ||
        entry is null || IsExperimentalFromEntry(entry.Entry);

    public string ProviderId => "latentsync-onnx";
    // Preserve the pre-release catalog's identity until the new governed profile can be selected.
    public string ModelId => HasValidatedRepairPipeline() ? LatentSyncTemporalBundle.ModelId : LatentSyncModelPaths.ModelId;

    public async Task<LipSynthesisResult> SynthesizeTurnAsync(LipSynthesisRequest request, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        cancellationToken.ThrowIfCancellationRequested();
        LastExecutionSummary = new StageRuntimeExecutionSummary(request.PreferredExecutionProvider ?? "auto",
            "not-run", ModelId, request.PreferredModelAlias, null);

        // This gate protects both the application and worker. Never flip it to make
        // a model download or synthetic graph result look like production support.
        if (!HasValidatedRepairPipeline())
            return Skipped(request, "LatentSync temporal repair is not release-qualified.");
        if (!OperatingSystem.IsWindows() || worker?.IsInstalled != true ||
            frameExtractor is not IFixedRateVideoFrameExtractor fixedRate)
            return Skipped(request, "A dedicated native CUDA worker and fixed-rate video extractor are required.");
        if (request.TurnStart < TimeSpan.Zero || request.TurnEnd <= request.TurnStart ||
            (request.TurnEnd - request.TurnStart).TotalSeconds > LatentSyncTemporalTurnRunner.MaxFrames / 25d)
            return Skipped(request, "The requested repair window is invalid or exceeds the bounded turn duration.");

        ExecutionProviderKind? preferred = ExecutionProviderRequest.ParsePreferredExecutionProvider(
            request.PreferredExecutionProvider, request.RequirePreferredExecutionProvider);
        if (preferred is not null && preferred != ExecutionProviderKind.Cuda)
            return Skipped(request, "The validated temporal profile requires native CUDA.");
        StageRuntimePlan plan = await runtimePlanner.PlanAsync(new StageRuntimePlanningRequest(
            RuntimeStage.LipSynthesis,
            PreferredModelAlias: request.PreferredModelAlias ?? LatentSyncTemporalBundle.ModelId,
            RequirePreferredModelAlias: true,
            PreferredExecutionProvider: ExecutionProviderKind.Cuda,
            RequirePreferredExecutionProvider: true,
            PreferredModelVariantAlias: LatentSyncTemporalBundle.Variant), cancellationToken).ConfigureAwait(false);
        LastExecutionSummary = new StageRuntimeExecutionSummary("cuda", "not-run", plan.ModelId, plan.ModelAlias,
            plan.Variant, "LatentSync dedicated worker pending.");
        if (!plan.IsRunnable() || plan.ExecutionProvider != ExecutionProviderKind.Cuda ||
            plan.ModelIntegrityStatus != RuntimeModelIntegrityStatus.Verified ||
            !string.Equals(plan.ModelId, LatentSyncTemporalBundle.ModelId, StringComparison.OrdinalIgnoreCase) ||
            !string.Equals(plan.Variant, LatentSyncTemporalBundle.Variant, StringComparison.OrdinalIgnoreCase))
            return Skipped(request, plan.Fallback?.Detail ?? "No verified temporal CUDA model plan is available.");

        // Own a fresh private directory for every run. A worker can never overwrite
        // a prior turn's frames or publish a partially repaired clip.
        string temp = Path.Join(Path.GetTempPath(), $"trackdub-latentsync-{Guid.NewGuid():N}");
        string sourceFrames = Path.Join(temp, "source");
        string stagedFrames = Path.Join(temp, "repaired");
        string audio = Path.Join(temp, "dubbed.wav");
        string assembled = Path.Join(temp, "patch.mp4");
        Directory.CreateDirectory(temp);
        try
        {
            FrameExtractionResult frames = await fixedRate.ExtractTurnFramesAtRateAsync(
                request.OriginalVideoPath, request.TurnStart.TotalSeconds, request.TurnEnd.TotalSeconds,
                sourceFrames, LatentSyncTemporalTurnRunner.FrameRate, cancellationToken).ConfigureAwait(false);
            double duration = (request.TurnEnd - request.TurnStart).TotalSeconds;
            if (frames.FrameCount is < 1 or > LatentSyncTemporalTurnRunner.MaxFrames ||
                !LatentSyncTemporalTurnRunner.IsFixedFrameRate(frames.FrameRate) ||
                Math.Abs(((double)frames.FrameCount / LatentSyncTemporalTurnRunner.FrameRate) - duration) > (1d / LatentSyncTemporalTurnRunner.FrameRate) + 1e-6)
                return Skipped(request, "The decoded turn cannot preserve requested timing at 25 fps.");
            await audioExtractor.ExtractSegmentAsync(request.DubbedAudioPath, request.TurnStart,
                request.TurnEnd, audio, cancellationToken).ConfigureAwait(false);

            WorkerLatentSyncResult result = await worker.RepairAsync(frames, audio, stagedFrames,
                plan, cancellationToken, request.ApprovedFaceAnchor, request.Options).ConfigureAwait(false);
            if (!result.Completed)
                return Skipped(request, result.SkipReason ?? "The face track was not safe to repair.");
            if (result.Frames != frames.FrameCount || result.ExecutionSummary?.SelectedProvider != "cuda" ||
                !Directory.Exists(stagedFrames) ||
                Directory.EnumerateFiles(stagedFrames, "frame_*.rgba").Count() != frames.FrameCount)
                return Failed(request, "LatentSync worker returned an incomplete or unverified result.");
            LastExecutionSummary = result.ExecutionSummary;

            await frameAssembler.AssembleFramesAsync(stagedFrames, assembled, frames.FrameWidth,
                frames.FrameHeight, LatentSyncTemporalTurnRunner.FrameRate, cancellationToken).ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();
            if (!File.Exists(assembled) || new FileInfo(assembled).Length == 0)
                return Failed(request, "The repaired clip was not assembled.");
            string final = Path.Join(Path.GetTempPath(), $"trackdub-latentsync-patched-{Guid.NewGuid():N}.mp4");
            File.Move(assembled, final);
            return new LipSynthesisResult(request.SegmentId, LipSynthesisEngineStatus.Synthesized,
                final, null, null, ProviderId, plan.ModelId);
        }
        catch (OperationCanceledException)
        {
            throw;
        }
        catch (Exception ex) when (ex is IOException or InvalidOperationException or NotSupportedException)
        {
            return Failed(request, $"LatentSync repair failed: {ex.Message}");
        }
        finally
        {
            // RepairAsync waits until native execution has stopped even on cancellation.
            try
            {
                Directory.Delete(temp, recursive: true);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                // Avoid logging user media paths; the type and code identify cleanup faults.
                Trace.TraceWarning("LatentSync private staging cleanup failed: {0} (0x{1:X8}).",
                    ex.GetType().Name, ex.HResult);
            }
        }
    }

    public static bool IsReleaseQualified => HasValidatedRepairPipeline();

    internal static bool HasValidatedRepairPipeline()
    {
        // Qualified numerical pilot and app wiring are not release approval. Keep
        // disabled until model governance, diverse real-video sync and app preview/export pass.
        return false;
    }

    private LipSynthesisResult Skipped(LipSynthesisRequest request, string reason)
    {
        LastExecutionSummary = LastExecutionSummary! with { SelectedProvider = "not-run", BootstrapDetail = reason };
        return new(request.SegmentId, LipSynthesisEngineStatus.Skipped,
            PatchedClipPath: null, SkipReason: reason, FailureReason: null, ProviderId, ModelId);
    }

    private LipSynthesisResult Failed(LipSynthesisRequest request, string reason) =>
        new(request.SegmentId, LipSynthesisEngineStatus.Failed,
            PatchedClipPath: null, SkipReason: null, FailureReason: reason, ProviderId, ModelId);

    internal static bool IsExperimentalFromManifest(BundledModelManifestRegistry registry)
    {
        if (!registry.TryResolve(LatentSyncModelPaths.ManifestAlias, out BundledModelManifestResolution? resolution) ||
            resolution is null)
            return true;
        return IsExperimentalFromEntry(resolution.Entry);
    }

    internal static bool IsExperimentalFromEntry(BundledModelManifestEntry entry) => entry.Lane != ModelLane.Commercial
        || !entry.CommercialSafeMode || !entry.CommercialAllowed;
}
