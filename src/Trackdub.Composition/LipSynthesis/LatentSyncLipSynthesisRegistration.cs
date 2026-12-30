using Trackdub.Infrastructure.Components;
using System.Diagnostics;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Trackdub.Contracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Onnx;
using Trackdub.Inference.Onnx.FaceAnalysis;
using Trackdub.Inference.Onnx.LipSynthesis;
using Trackdub.Inference.Onnx.Worker;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Media.Extraction;
using Trackdub.Media.LipSynthesis.NvidiaMaxine;

namespace Trackdub.Composition.LipSynthesis;

internal static class LatentSyncLipSynthesisRegistration
{
    /// <summary>
    /// Settings first, then environment variables. Settings that cannot be read fall back to the
    /// environment so a damaged settings file never stops a configured install from working.
    /// </summary>
    internal static NvidiaMaxineLipSyncOptions ResolveMaxineOptions(
        IStudioSettingsService? settingsService,
        ComponentStore? componentStore = null)
    {
        StudioSettings? settings = null;
        if (settingsService is not null)
        {
            try
            {
                // Off the caller's context: IsAvailable and the status line read this synchronously, and a UI-thread
                // continuation inside LoadAsync could otherwise deadlock against the blocked caller.
                settings = Task.Run(() => settingsService.LoadAsync(CancellationToken.None)).GetAwaiter().GetResult();
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or System.Text.Json.JsonException)
            {
                settings = null;
            }
        }

        (string? fallbackRoot, string? fallbackHost) = ResolveInstalledComponent(componentStore);
        return NvidiaMaxineLipSyncOptions.Resolve(
            settings?.MaxineLipSyncHostPath,
            settings?.MaxineLipSyncArSdkRoot,
            settings?.MaxineLipSyncLanguage,
            fallbackArSdkRoot: fallbackRoot,
            fallbackHostPath: fallbackHost);
    }

    /// <summary>Component id the catalog installs the LipSync AR SDK bundle under.</summary>
    internal const string MaxineComponentId = "maxine-arsdk-lipsync";

    private static (string? Root, string? Host) ResolveInstalledComponent(ComponentStore? componentStore)
    {
        string? root = componentStore?.GetInstallPath(MaxineComponentId);
        if (root is null || !Directory.Exists(NvidiaMaxineArSdkLayout.ModelDirectory(root, OperatingSystem.IsWindows())))
        {
            return (null, null);
        }

        string hostPath = Path.Join(
            root,
            OperatingSystem.IsWindows() ? "trackdub-maxine-lipsync-host.exe" : "trackdub-maxine-lipsync-host");
        return (root, File.Exists(hostPath) ? hostPath : null);
    }

    /// <summary>
    /// Availability checks hit the options on every probe, so a settings load and the file checks behind
    /// it run at most once per interval. Settings changes still apply within seconds.
    /// </summary>
    private static Func<NvidiaMaxineLipSyncOptions> CacheBriefly(Func<NvidiaMaxineLipSyncOptions> load)
    {
        var gate = new object();
        NvidiaMaxineLipSyncOptions? cached = null;
        long loadedAt = 0;
        return () =>
        {
            lock (gate)
            {
                if (cached is null || Stopwatch.GetElapsedTime(loadedAt) > OptionsCacheLifetime)
                {
                    cached = load();
                    loadedAt = Stopwatch.GetTimestamp();
                }

                return cached;
            }
        };
    }

    private static readonly TimeSpan OptionsCacheLifetime = TimeSpan.FromSeconds(2);

    internal static void Register(IServiceCollection services)
    {
        services.TryAddSingleton<FfmpegVideoFrameExtractor>();
        services.TryAddSingleton<IVideoFrameExtractor>(
            sp => sp.GetRequiredService<FfmpegVideoFrameExtractor>());
        services.TryAddSingleton<IVideoFrameAssembler>(
            sp => sp.GetRequiredService<FfmpegVideoFrameExtractor>());

        services.TryAddSingleton<IAudioSegmentExtractor, FfmpegAudioSegmentExtractor>();
        services.TryAddSingleton<LatentSyncDedicatedWorkerClient>();

        services.TryAddSingleton(sp =>
            new LatentSyncOnnxLipSynthesisEngine(
                sp.GetRequiredService<IRuntimePlanner>(),
                sp.GetRequiredService<BenchmarkModelPathResolver>(),
                sp.GetRequiredService<IVideoFrameExtractor>(),
                sp.GetRequiredService<IVideoFrameAssembler>(),
                sp.GetRequiredService<IAudioSegmentExtractor>(),
                sp.GetRequiredService<BundledModelManifestRegistry>(),
                sp.GetRequiredService<LatentSyncDedicatedWorkerClient>()));
        services.TryAddSingleton(sp =>
        {
            IStudioSettingsService? settingsService = sp.GetService<IStudioSettingsService>();
            ComponentStore? componentStore = sp.GetService<ComponentStore>();
            return new NvidiaMaxineLipSynthesisEngine(CacheBriefly(() => ResolveMaxineOptions(settingsService, componentStore)));
        });

        // Maxine first: it runs whenever a local AR SDK is configured; LatentSync stays the fallback.
        services.TryAddSingleton<ILipSynthesisEngine>(sp =>
            new PreferredLipSynthesisEngine(
            [
                sp.GetRequiredService<NvidiaMaxineLipSynthesisEngine>(),
                sp.GetRequiredService<LatentSyncOnnxLipSynthesisEngine>(),
            ]));

        // InsightFace weights are for non-commercial research only, so nothing here may load them,
        // even from a cache an earlier version filled.
        services.TryAddSingleton<Trackdub.Contracts.VisualTracking.ISourceFaceCandidateDetector, PinnedSourceFaceCandidateDetector>();
        services.TryAddSingleton<Trackdub.Contracts.VisualTracking.ITrackedMouthCropProvider, PinnedTrackedMouthCropProvider>();
        services.TryAddSingleton<Trackdub.Contracts.VisualTracking.ITrackedAsdFaceCropProvider, TrackedAsdFaceCropProvider>();
        services.TryAddSingleton<IFaceDetector>(sp =>
            new BlazeFaceOnnxFaceDetector(
                sp.GetRequiredService<BenchmarkModelPathResolver>(),
                sp.GetRequiredService<IVideoFrameExtractor>()));
        services.TryAddSingleton<ILipSynthesisFaceTargetDiscovery>(sp =>
            new LatentSyncFaceTargetDiscovery(sp.GetRequiredService<IVideoFrameExtractor>(),
                sp.GetRequiredService<BenchmarkModelPathResolver>(),
                sp.GetRequiredService<BundledModelManifestRegistry>()));
        services.TryAddSingleton<IFaceLandmarkProvider>(sp =>
            new MediaPipeFaceLandmarkProvider(
                sp.GetRequiredService<IFaceDetector>(),
                sp.GetRequiredService<IVideoFrameExtractor>(),
                sp.GetRequiredService<BenchmarkModelPathResolver>()));
        services.TryAddSingleton<IFacePoseEstimator>(sp =>
            new PoseFromFaceMeshEstimator(sp.GetRequiredService<IFaceLandmarkProvider>()));
    }
}
