using System.Security.Cryptography;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.ML.OnnxRuntime;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Onnx;
using Trackdub.Inference.Onnx.FaceAnalysis;
using Trackdub.Inference.Onnx.LipSynthesis;
using Trackdub.Inference.Onnx.Runtime;
using Trackdub.Inference.Onnx.Worker;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

/// <summary>Dedicated stock-ORT worker. No arbitrary graph command is exposed: the
/// currently approved temporal profile, manifest integrity and rollout gate are required.</summary>
internal static class LatentSyncWorkerHost
{
    private static readonly SemaphoreSlim Admission = new(1, 1);

    internal static async Task<WorkerLatentSyncResult> RunAsync(WorkerLatentSyncRequest request,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (!LatentSyncOnnxLipSynthesisEngine.HasValidatedRepairPipeline())
            return new WorkerLatentSyncResult(false, 0, "LatentSync temporal repair is not release-qualified.", null, null);

        await Admission.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            return await RunQualifiedAsync(request, cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            Admission.Release();
        }
    }

    private static async Task<WorkerLatentSyncResult> RunQualifiedAsync(WorkerLatentSyncRequest request,
        CancellationToken cancellationToken)
    {
        StageRuntimePlan plan = request.Plan.ToStageRuntimePlan();
        if (!BundledModelManifestRegistry.TryLoadDefault(out var registry, out string? error) || registry is null)
            throw new InvalidOperationException(error ?? "Could not verify the worker's bundled model manifest.");
        LatentSyncTemporalBundle bundle = LatentSyncTemporalBundle.Resolve(plan, registry, cancellationToken);

        // Limit the initial rollout to an unambiguously selected NVIDIA device. An inventory
        // index is not a CUDA ordinal, so never pass it as device_id. Multi-GPU hardware needs
        // a separately proven CUDA/DXGI physical identity bridge.
        var enumerator = new WindowsDeviceEnumerator(new NullOpenVinoAvailabilityProvider(),
            NullLogger<WindowsDeviceEnumerator>.Instance);
        var devices = await enumerator.GetDevicesAsync(cancellationToken).ConfigureAwait(false);
        var cudaDevices = devices.Where(d => d.HardwareVendorId == 0x10de &&
            d.SupportedProviders.Contains(ExecutionProviderKind.Cuda)).ToArray();
        if (cudaDevices.Length != 1 || plan.AdapterLuid is not { } luid ||
            cudaDevices[0].AdapterLuid != luid || cudaDevices[0].DedicatedVramMb < 10240 ||
            Environment.GetEnvironmentVariable("CUDA_VISIBLE_DEVICES") is { Length: > 0 } visible && visible != "0")
            throw new InvalidOperationException("The qualified CUDA repair device cannot be bound unambiguously.");

        void RequireHeadroom(long minimumMb)
        {
            cancellationToken.ThrowIfCancellationRequested();
            long? availableMb = WindowsDeviceEnumerator.QueryAvailableVramMb(luid);
            if (availableMb is null || availableMb < minimumMb)
                throw new InvalidOperationException($"LatentSync requires {minimumMb} MiB available adapter budget.");
        }
        RequireHeadroom(9216);
        var resolver = BenchmarkModelPathResolver.CreateDefault();
        var noExtractor = new AlreadyExtractedFrames();
        string detectorPath = RequirePinnedCompanion(registry, FaceAnalysisModelPaths.DetectorModelId,
            FaceAnalysisModelPaths.DetectorFileName, FaceAnalysisModelPaths.ResolveDetector(resolver));
        string landmarksPath = RequirePinnedCompanion(registry, FaceAnalysisModelPaths.LandmarkModelId,
            FaceAnalysisModelPaths.LandmarkFileName, FaceAnalysisModelPaths.ResolveLandmarks(resolver));
        cancellationToken.ThrowIfCancellationRequested();
        var detector = new BlazeFaceOnnxFaceDetector(noExtractor, () => detectorPath, null);
        var landmarks = new MediaPipeFaceLandmarkProvider(detector, noExtractor, () => landmarksPath, null);
        float[] pcm = LatentSyncWavAudioReader.ReadMono16Khz(
            await File.ReadAllBytesAsync(request.AudioPath, cancellationToken).ConfigureAwait(false));
        float[] mask = File.ReadAllBytes(bundle.KeepMask).Select(x => x / 255f).ToArray();

        var run = await LatentSyncVideoTurnPipeline.RunAsync(request.Frames, pcm, mask,
            LatentSyncTemporalBundle.Resolution, LatentSyncTemporalBundle.FixedFrames, detector, landmarks,
            () =>
            {
                using var options = new SessionOptions { IntraOpNumThreads = 2, InterOpNumThreads = 1 };
                return new InferenceSession(bundle.Whisper, options);
            },
            phase =>
            {
                // The previously disposed phase and the OS must actually release its budget.
                RequireHeadroom(phase == LatentSyncTemporalTurnRunner.Phase.Denoiser ? 9216 : 5120);
                string path = phase switch
                {
                    LatentSyncTemporalTurnRunner.Phase.Encoder => bundle.Encoder,
                    LatentSyncTemporalTurnRunner.Phase.Denoiser => bundle.Unet,
                    LatentSyncTemporalTurnRunner.Phase.Decoder => bundle.Decoder,
                    _ => throw new ArgumentOutOfRangeException(nameof(phase))
                };
                return LatentSyncNativeCudaSessions.Open(path, phase, deviceIndex: 0);
            }, request.StagedFramesDirectory, audioStartFrame: 0, seed: 2026, cancellationToken, request.ApprovedFaceAnchor, request.Options).ConfigureAwait(false);

        if (!run.Completed)
            return new WorkerLatentSyncResult(false, 0, run.SkipReason, null, null);
        var timing = run.Synthesis!;
        string detail = FormattableString.Invariant(
            $"CUDA VAE/U-Net/VAE (strict no CPU fallback), CPU face/Whisper; {run.Frames} frames in {timing.Groups} groups. Tracking {run.TrackingSeconds:F2}s; Whisper {run.WhisperSeconds:F2}s; VAE encode {timing.EncodeSeconds:F2}s; denoise {timing.DenoiseSeconds:F2}s; decode {timing.DecodeSeconds:F2}s.");
        return new WorkerLatentSyncResult(true, run.Frames, null, detail,
            new StageRuntimeExecutionSummary("cuda", "cuda", plan.ModelId, plan.ModelAlias, plan.Variant, detail, "onnx"));
    }

    private static string RequirePinnedCompanion(BundledModelManifestRegistry registry, string modelId,
        string fileName, string? path)
    {
        if (path is null || !registry.TryResolve(modelId, out var resolved) || resolved is null ||
            !resolved.Entry.CommercialAllowed || !resolved.Entry.CommercialSafeMode ||
            !resolved.Entry.DownloadFileHashes.TryGetValue(fileName, out string? expected))
            throw new InvalidOperationException($"The approved MediaPipe companion is unavailable: {modelId}.");
        using var stream = File.OpenRead(path);
        if (!Convert.ToHexString(SHA256.HashData(stream)).Equals(expected, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException($"The MediaPipe companion SHA-256 does not match its manifest: {modelId}.");
        return path;
    }
    private sealed class AlreadyExtractedFrames : IVideoFrameExtractor
    {
        public Task<FrameExtractionResult> ExtractTurnFramesAsync(string videoPath, double startSeconds,
            double endSeconds, string outputDirectory, CancellationToken cancellationToken) =>
            throw new InvalidOperationException("The repair worker consumes already extracted frames.");
    }
}
