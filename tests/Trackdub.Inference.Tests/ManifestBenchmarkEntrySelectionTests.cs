using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Tests;

public sealed class ManifestBenchmarkEntrySelectionTests
{
    [Fact]
    public void ShouldRequireDefaultBenchmarkEntry_is_false_when_benchmark_onnx_is_not_published()
    {
        string root = Path.GetFullPath(Path.Join(Path.GetTempPath(), $"trackdub-manifest-{Guid.NewGuid():N}"));
        BundledModelManifestEntry unpublishedDefault = new(
            ModelId: "example/kokoro-legacy",
            Task: "tts",
            EngineFamily: "kokoro",
            Capabilities: ["tts"],
            LanguageCoverage: new ModelLanguageCoverage([], ["en"], []),
            Tier: "balanced",
            Lane: ModelLane.Commercial,
            License: "Apache-2.0",
            CommercialAllowed: true,
            RedistributionAllowed: true,
            RequiresAttribution: false,
            RequiresUserConsent: false,
            VoiceCloning: false,
            CommercialUseVerified: true,
            SourceUrl: "https://huggingface.co/example/model",
            Revision: "main",
            Sha256: "8fbea51ea711f2af382e88c833d9e288c6dc82ce5e98421ea61c058ce21a34cb",
            DownloadFiles: ["tokenizer.json"],
            DownloadFileSources: new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
            {
                ["onnx/model_fp16.onnx"] = "https://example.test/onnx/model_fp16.onnx",
            },
            DownloadFileHashes: new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase)
            {
                ["onnx/model_fp16.onnx"] = "ba4527a874b42b21e35f468c10d326fdff3c7fc8cac1f85e9eb6c0dfc35c334a",
            },
            Aliases: ["kokoro-legacy"],
            RootDirectory: root,
            DefaultBenchmarkEntryPath: Path.Join(root, "onnx", "model.onnx"),
            Variants:
            [
                new BundledModelManifestVariant(
                    "default",
                    Path.Join(root, "onnx", "model_fp16.onnx"),
                    [],
                    IsDefault: true),
                new BundledModelManifestVariant("fp16", Path.Join(root, "onnx", "model_fp16.onnx"), []),
            ]);

        Assert.False(ManifestBenchmarkEntrySelection.ShouldRequireDefaultBenchmarkEntry(unpublishedDefault));
    }

    [Fact]
    public void ShouldRequireDefaultBenchmarkEntry_is_true_for_bundled_silero_default()
    {
        BundledModelManifestRegistry registry = LoadDefaultManifestRegistry();
        BundledModelManifestEntry silero = registry.Entries.Single(entry =>
            entry.ModelId.Equals("onnx-community/silero-vad", StringComparison.OrdinalIgnoreCase));

        Assert.True(ManifestBenchmarkEntrySelection.ShouldRequireDefaultBenchmarkEntry(silero));
    }

    [Fact]
    public void ResolveCacheIdentitySha256_for_kokoro_default_onnx_matches_manifest_hash()
    {
        BundledModelManifestRegistry registry = LoadDefaultManifestRegistry();
        BundledModelManifestEntry kokoro = registry.Entries.Single(entry =>
            entry.ModelId.Equals("onnx-community/Kokoro-82M-v1.0-ONNX", StringComparison.OrdinalIgnoreCase));

        Assert.Equal(
            kokoro.Sha256,
            ManifestBenchmarkEntrySelection.ResolveCacheIdentitySha256(kokoro));
    }

    [Fact]
    public void TryResolveInstalledBenchmarkRelativePath_prefers_published_variant_when_default_onnx_missing()
    {
        string tempRoot = Path.Join(Path.GetTempPath(), $"trackdub-selection-{Guid.NewGuid():N}");
        string modelRoot = Path.Join(tempRoot, "onnx-community", "Kokoro-82M-v1.0-ONNX");
        Directory.CreateDirectory(Path.Join(modelRoot, "onnx"));
        File.WriteAllBytes(Path.Join(modelRoot, "onnx", "model_fp16.onnx"), []);

        try
        {
            BundledModelManifestRegistry registry = LoadDefaultManifestRegistry();
            BundledModelManifestEntry kokoro = registry.Entries.Single(entry =>
                entry.ModelId.Equals("onnx-community/Kokoro-82M-v1.0-ONNX", StringComparison.OrdinalIgnoreCase));

            string? relativePath = ManifestBenchmarkEntrySelection.TryResolveInstalledBenchmarkRelativePath(kokoro, modelRoot);
            Assert.Equal("onnx/model_fp16.onnx", relativePath);
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                Directory.Delete(tempRoot, recursive: true);
            }
        }
    }

    [Fact]
    public void TryResolveInstalledBenchmarkRelativePath_ignores_unpinned_silero_q4()
    {
        string tempRoot = Path.Join(Path.GetTempPath(), $"trackdub-silero-q4-{Guid.NewGuid():N}");
        string modelRoot = Path.Join(tempRoot, "onnx-community", "silero-vad");
        Directory.CreateDirectory(Path.Join(modelRoot, "onnx"));
        File.WriteAllBytes(Path.Join(modelRoot, "onnx", "model_q4.onnx"), [0x4F, 0x4E, 0x4E, 0x58]);

        try
        {
            BundledModelManifestRegistry registry = LoadDefaultManifestRegistry();
            BundledModelManifestEntry silero = registry.Entries.Single(entry =>
                entry.ModelId.Equals("onnx-community/silero-vad", StringComparison.OrdinalIgnoreCase));

            string? relativePath = ManifestBenchmarkEntrySelection.TryResolveInstalledBenchmarkRelativePath(silero, modelRoot);
            Assert.Null(relativePath);
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                Directory.Delete(tempRoot, recursive: true);
            }
        }
    }

    [Fact]
    public void ResolveReportedArtifactSha256_names_explicit_variant_digest()
    {
        BundledModelManifestRegistry registry = LoadDefaultManifestRegistry();
        BundledModelManifestEntry silero = registry.Entries.Single(entry =>
            entry.ModelId.Equals("onnx-community/silero-vad", StringComparison.OrdinalIgnoreCase));

        string? reported = ManifestBenchmarkEntrySelection.ResolveReportedArtifactSha256(silero, "int8");
        Assert.Equal("90b026c95f054d59d7bf79387b0ed93c8950f35a4d8b741cd78d4bb23a7d2776", reported);
    }

    [Fact]
    public void ResolveReportedArtifactSha256_without_default_onnx_reports_installed_variant_hash()
    {
        string tempRoot = Path.Join(Path.GetTempPath(), $"trackdub-silero-{Guid.NewGuid():N}");
        string modelRoot = Path.Join(tempRoot, "onnx-community", "silero-vad", "onnx");
        Directory.CreateDirectory(modelRoot);
        File.WriteAllBytes(Path.Join(modelRoot, "model_fp16.onnx"), []);
        File.WriteAllBytes(Path.Join(modelRoot, "model_int8.onnx"), []);

        try
        {
            BundledModelManifestRegistry registry = LoadDefaultManifestRegistry();
            BundledModelManifestEntry silero = registry.Entries.Single(entry =>
                entry.ModelId.Equals("onnx-community/silero-vad", StringComparison.OrdinalIgnoreCase));
            string installedRoot = Path.GetDirectoryName(modelRoot)!;

            string? reported = ManifestBenchmarkEntrySelection.ResolveReportedArtifactSha256(
                silero,
                resolvedVariantAlias: null,
                installedModelRootDirectory: installedRoot);
            Assert.Equal("7ed49c2c170aefe81e7e91b472a761d922ef3c064b6051068c2dc0ccc98bd53b", reported);
            Assert.NotEqual(silero.Sha256, reported);
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                Directory.Delete(tempRoot, recursive: true);
            }
        }
    }

    private static BundledModelManifestRegistry LoadDefaultManifestRegistry()
    {
        Assert.True(
            BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error),
            error ?? "Bundled model manifest was not found.");
        return registry!;
    }
}
