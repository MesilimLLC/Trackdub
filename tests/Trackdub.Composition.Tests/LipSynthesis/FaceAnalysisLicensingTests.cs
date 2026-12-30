using Microsoft.Extensions.DependencyInjection;
using Trackdub.Application.LipSynthesis;
using Trackdub.Composition.LipSynthesis;
using Trackdub.Composition.Runtime;
using Trackdub.Composition.StarterPacks;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Onnx;
using Trackdub.Inference.Onnx.FaceAnalysis;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Media.Extraction;

namespace Trackdub.Composition.Tests.LipSynthesis;

public sealed class FaceAnalysisLicensingTests
{
    [Fact]
    public void Register_UsesOnlyMediaPipeModels()
    {
        using var cache = new TemporaryModelCache();
        // Files an earlier version left in the model cache must not enable anything.
        cache.AddFile("InsightFace/scrfd-500m/scrfd_500m.onnx");
        cache.AddFile("InsightFace/2d106det/2d106det.onnx");
        using ServiceProvider provider = BuildProvider(cache.Path);

        Assert.IsType<BlazeFaceOnnxFaceDetector>(provider.GetRequiredService<IFaceDetector>());
        Assert.IsType<MediaPipeFaceLandmarkProvider>(provider.GetRequiredService<IFaceLandmarkProvider>());
        Assert.IsType<PoseFromFaceMeshEstimator>(provider.GetRequiredService<IFacePoseEstimator>());
        AssertAvailability(provider, detector: false, landmarks: false);

        cache.AddFile("MediaPipe/blaze-face-full-range/blaze_face_full_range.onnx");
        AssertAvailability(provider, detector: true, landmarks: false);

        cache.AddFile("MediaPipe/face-landmarks-detector/face_landmarks_detector.onnx");
        AssertAvailability(provider, detector: true, landmarks: true);
    }

    [Fact]
    public void Register_exposes_local_explicit_face_target_discovery()
    {
        using var cache = new TemporaryModelCache();
        using var provider = BuildProvider(cache.Path);
        Assert.IsType<Trackdub.Inference.Onnx.LipSynthesis.LatentSyncFaceTargetDiscovery>(
            provider.GetRequiredService<ILipSynthesisFaceTargetDiscovery>());
    }

    [Fact]
    public void Register_ResolvesReviewWithoutLoadingModels()
    {
        using var cache = new TemporaryModelCache();
        using var provider = BuildProvider(cache.Path);
        Assert.NotNull(provider.GetRequiredService<Trackdub.Application.VisualTracking.SpeakerSynchronyReview>());
    }

    private static ServiceProvider BuildProvider(string modelCache)
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error), error);
        var services = new ServiceCollection();
        services.AddSingleton(registry!);
        services.AddSingleton(new BenchmarkModelPathResolver(registry, modelCache));
        services.AddSingleton<IVideoFrameExtractor, FfmpegVideoFrameExtractor>();
        LatentSyncLipSynthesisRegistration.Register(services);
        return services.BuildServiceProvider();
    }

    private static void AssertAvailability(IServiceProvider provider, bool detector, bool landmarks)
    {
        Assert.Equal(detector, provider.GetRequiredService<IFaceDetector>().IsAvailable);
        Assert.Equal(landmarks, provider.GetRequiredService<IFaceLandmarkProvider>().IsAvailable);
        Assert.Equal(landmarks, provider.GetRequiredService<IFacePoseEstimator>().IsAvailable);
    }

    private sealed class TemporaryModelCache : IDisposable
    {
        public string Path { get; } = Directory.CreateTempSubdirectory("trackdub-face-cache-").FullName;

        public void AddFile(string relativePath)
        {
            string file = System.IO.Path.Join(Path, relativePath);
            Directory.CreateDirectory(System.IO.Path.GetDirectoryName(file)!);
            File.WriteAllBytes(file, [0]);
        }

        public void Dispose() => Directory.Delete(Path, recursive: true);
    }

    [Fact]
    public void LipSynthesisCompanionModels_AreAllBundledAndNoneIsInsightFace()
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error), error);

        // An alias the manifest cannot resolve would leave the setup prompt stuck on a model nobody can get.
        Assert.Equal(2, LipSynthesisModelRequirements.CompanionManifestAliases.Count);
        Assert.All(LipSynthesisModelRequirements.CompanionManifestAliases, alias =>
        {
            Assert.DoesNotContain("InsightFace", alias, StringComparison.OrdinalIgnoreCase);
            Assert.True(registry!.TryResolve(alias, out _), alias);
        });
    }

    [Theory]
    [InlineData(
        LipSynthesisModelRequirements.FaceDetectorManifestAlias,
        "blaze_face_full_range.onnx",
        "https://huggingface.co/spacedrive/spacedrive-models/resolve/da0ee1af007f12b788310d4ea8df2cf00f04fe44/blazeface-full-range/blaze_face_full_range.onnx")]
    [InlineData(
        LipSynthesisModelRequirements.FaceLandmarksManifestAlias,
        "face_landmarks_detector.onnx",
        "https://huggingface.co/senty-au/face_landmarks_detector-ONNX/resolve/337d58218b5b1cc597ca3c67360880b920f6ce7b/onnx/model.onnx")]
    public void FaceModels_DownloadFromThePinnedUrlIntoTheFolderTheResolverReads(string alias, string fileName, string url)
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error), error);
        Assert.True(registry!.TryResolve(alias, out BundledModelManifestResolution? resolution));
        BundledModelManifestEntry entry = resolution!.Entry;
        using var cache = new TemporaryModelCache();

        Assert.True(ModelDownloadManifestFiles.CanAutoDownloadAll(entry));
        Assert.Equal(fileName, Assert.Single(ModelDownloadManifestFiles.ResolveRequiredFiles(entry)));
        ModelDownloadManifestFiles.ModelDownloadCandidate candidate = Assert.Single(
            ModelDownloadManifestFiles.ResolveDownloadCandidates(entry, fileName, entry.Sha256, disableMirrors: true));
        Assert.Equal(url, candidate.SourceUri?.AbsoluteUri);

        string installFolder = ModelDownloadPathGuard.ResolveConfiguredModelRootDirectory(entry.ModelId, cache.Path);
        cache.AddFile(Path.GetRelativePath(cache.Path, Path.Join(installFolder, fileName)));
        using ServiceProvider provider = BuildProvider(cache.Path);
        Assert.True(alias == LipSynthesisModelRequirements.FaceDetectorManifestAlias
            ? provider.GetRequiredService<IFaceDetector>().IsAvailable
            : provider.GetRequiredService<IFaceLandmarkProvider>().IsAvailable);
    }

    [Fact]
    public void SmokeTargets_NeverNameInsightFaceModels()
    {
        foreach (ExecutionProviderKind provider in Enum.GetValues<ExecutionProviderKind>())
        {
            Assert.DoesNotContain(
                TrtRtxSmokeCatalog.TargetsForProvider(provider),
                target => target.ModelReference.StartsWith("InsightFace/", StringComparison.OrdinalIgnoreCase));
        }
    }
}
