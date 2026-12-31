using Trackdub.Inference.Onnx;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class BenchmarkModelPathResolverTests
{
    [Theory]
    [InlineData("model_fp16.onnx", "fp16", true)]
    [InlineData("encoder_model_quantized.onnx", "quantized", true)]
    [InlineData("language_model_fp16.onnx", "fp16", true)]
    [InlineData("model.onnx", "fp16", false)]
    public void ResolveSingle_MatchesManifestVariantAliasesFromCachedFilenames(
        string fileName,
        string requestedVariant,
        bool shouldResolve)
    {
        string cacheRoot = Path.Join(Path.GetTempPath(), $"trackdub-resolver-{Guid.NewGuid():N}");
        string modelDirectory = Path.Join(cacheRoot, "onnx-community", "silero-vad", "onnx");
        Directory.CreateDirectory(modelDirectory);
        File.WriteAllBytes(Path.Join(modelDirectory, fileName), []);
        string modelScope = Path.Join(cacheRoot, "onnx-community", "silero-vad");

        try
        {
            var resolver = new BenchmarkModelPathResolver(modelCacheDirectory: cacheRoot);
            if (shouldResolve)
            {
                BenchmarkModelCandidate candidate = resolver.ResolveSingle(modelScope, requestedVariant);
                Assert.EndsWith(fileName, candidate.ModelPath, StringComparison.OrdinalIgnoreCase);
            }
            else
            {
                Assert.Throws<FileNotFoundException>(() =>
                    resolver.ResolveSingle(modelScope, requestedVariant));
            }
        }
        finally
        {
            DeleteDirectory(cacheRoot);
        }
    }

    [Fact]
    public void ResolveSingle_MapsNestedGenAiConfigFromCacheUsingManifestVariantPath()
    {
        BundledModelManifestRegistry registry = LoadDefaultManifestRegistry();

        string cacheRoot = Path.Join(Path.GetTempPath(), $"trackdub-phi-cache-{Guid.NewGuid():N}");
        string variantDirectory = Path.Join(
            cacheRoot,
            "microsoft",
            "Phi-4-mini-instruct-onnx",
            "gpu",
            "gpu-int4-rtn-block-32");
        Directory.CreateDirectory(variantDirectory);
        string genAiConfigPath = Path.Join(variantDirectory, "genai_config.json");
        File.WriteAllText(genAiConfigPath, "{}");

        try
        {
            var resolver = new BenchmarkModelPathResolver(registry, cacheRoot);
            BenchmarkModelCandidate candidate = resolver.ResolveSingle(
                "microsoft/Phi-4-mini-instruct-onnx",
                "gpu-int4");

            Assert.Equal("gpu-int4", candidate.VariantAlias, StringComparer.OrdinalIgnoreCase);
            Assert.True(
                candidate.ModelPath.Equals(genAiConfigPath, StringComparison.OrdinalIgnoreCase)
                || Path.GetFileName(candidate.ModelPath).Equals("genai_config.json", StringComparison.OrdinalIgnoreCase));
        }
        finally
        {
            DeleteDirectory(cacheRoot);
        }
    }

    [Theory]
    [InlineData("kokoro")]
    [InlineData("onnx-community/Kokoro-82M-v1.0-ONNX")]
    public void Discover_ManifestReferenceFallsBackToLocalModelStoreWhenPublishedEntryIsAbsent(string reference)
    {
        BundledModelManifestEntry kokoroTemplate = LoadDefaultManifestRegistry().Entries.Single(entry =>
            entry.ModelId.Equals("onnx-community/Kokoro-82M-v1.0-ONNX", StringComparison.OrdinalIgnoreCase));
        string modelDirectoryName = $"trackdub-published-kokoro-{Guid.NewGuid():N}";
        string localRoot = Path.Join(AppContext.BaseDirectory, "models", modelDirectoryName);
        SeedKokoroModelLayout(localRoot, includeVoices: false);
        string missingPublishedRoot = Path.Join(Path.GetTempPath(), modelDirectoryName);
        BundledModelManifestEntry publishedEntry = RelocateManifestEntry(kokoroTemplate, missingPublishedRoot) with { Variants = [] };

        try
        {
            BundledModelManifestRegistry registry = BundledModelManifestRegistry.CreateForTests(
                "published-kokoro-manifest",
                [publishedEntry]);
            var resolver = new BenchmarkModelPathResolver(registry);

            BenchmarkModelResolutionResult result = resolver.Discover(reference);

            Assert.Single(result.Candidates);
            string benchmarkRelative = Path.GetRelativePath(
                publishedEntry.RootDirectory,
                publishedEntry.DefaultBenchmarkEntryPath);
            Assert.Equal(
                Path.GetFullPath(Path.Join(localRoot, benchmarkRelative)),
                Path.GetFullPath(result.Candidates[0].ModelPath));
        }
        finally
        {
            DeleteDirectory(localRoot);
        }
    }

    [Fact]
    public void ResolveSingle_ManifestModelStoreFallbackUsesDeclaredDefaultAndVariantPaths()
    {
        BundledModelManifestEntry chatterboxTemplate = LoadDefaultManifestRegistry().Entries.Single(entry =>
            entry.ModelId.Equals("ResembleAI/chatterbox-turbo-ONNX", StringComparison.OrdinalIgnoreCase));
        string modelDirectoryName = $"trackdub-published-chatterbox-{Guid.NewGuid():N}";
        string localRoot = Path.Join(AppContext.BaseDirectory, "models", modelDirectoryName);
        string missingPublishedRoot = Path.Join(Path.GetTempPath(), modelDirectoryName);
        BundledModelManifestEntry publishedEntry = RelocateManifestEntry(chatterboxTemplate, missingPublishedRoot);
        string onnxDirectory = Path.Join(localRoot, "onnx");
        Directory.CreateDirectory(onnxDirectory);
        File.WriteAllBytes(Path.Join(onnxDirectory, "speech_encoder.onnx"), []);
        File.WriteAllBytes(
            Path.Join(onnxDirectory, Path.GetFileName(publishedEntry.DefaultBenchmarkEntryPath)),
            []);
        foreach (BundledModelManifestVariant variant in publishedEntry.Variants.Where(candidate =>
            !candidate.Alias.Equals("default", StringComparison.OrdinalIgnoreCase)))
        {
            string relativePath = Path.GetRelativePath(publishedEntry.RootDirectory, variant.EntryPath);
            string variantPath = Path.Join(localRoot, relativePath);
            Directory.CreateDirectory(Path.GetDirectoryName(variantPath)!);
            File.WriteAllBytes(variantPath, []);
        }

        try
        {
            BundledModelManifestRegistry registry = BundledModelManifestRegistry.CreateForTests(
                "published-chatterbox-manifest",
                [publishedEntry]);
            var resolver = new BenchmarkModelPathResolver(registry);

            BenchmarkModelCandidate defaultCandidate = resolver.ResolveSingle("chatterbox-turbo");
            BenchmarkModelCandidate fp16Candidate = resolver.ResolveSingle("chatterbox-turbo", "fp16");

            Assert.Equal(Path.Join(onnxDirectory, "language_model.onnx"), defaultCandidate.ModelPath);
            Assert.Equal(Path.Join(onnxDirectory, "language_model_fp16.onnx"), fp16Candidate.ModelPath);
        }
        finally
        {
            DeleteDirectory(localRoot);
        }
    }

    [Fact]
    public void ResolveSingle_ManifestKokoroRootDirectoryPrefersCacheRootWithVoices()
    {
        BundledModelManifestEntry kokoroTemplate = LoadDefaultManifestRegistry().Entries.Single(entry =>
            entry.ModelId.Equals("onnx-community/Kokoro-82M-v1.0-ONNX", StringComparison.OrdinalIgnoreCase));

        string cacheRoot = CreateKokoroCacheRoot(includeVoices: true);
        string manifestRoot = Path.Join(Path.GetTempPath(), $"trackdub-kokoro-manifest-{Guid.NewGuid():N}");
        SeedKokoroModelLayout(manifestRoot, includeVoices: false);

        try
        {
            BundledModelManifestRegistry registry = CreateRelocatedKokoroRegistry(kokoroTemplate, manifestRoot);
            var resolver = new BenchmarkModelPathResolver(registry, cacheRoot);
            BenchmarkModelCandidate candidate = resolver.ResolveSingle("kokoro-onnx");

            AssertRootDirectoryContainsVoices(candidate);
            Assert.False(
                PathsEqual(candidate.RootDirectory, manifestRoot),
                "Manifest-relative repo models root must not win over the cache root that contains voices/.");
        }
        finally
        {
            DeleteDirectory(cacheRoot);
            DeleteDirectory(manifestRoot);
        }
    }

    [Fact]
    public void ResolveSingle_ManifestKokoroRootDirectoryFallsBackWhenCacheIsIncomplete()
    {
        BundledModelManifestEntry kokoroTemplate = LoadDefaultManifestRegistry().Entries.Single(entry =>
            entry.ModelId.Equals("onnx-community/Kokoro-82M-v1.0-ONNX", StringComparison.OrdinalIgnoreCase));

        string cacheRoot = Path.Join(Path.GetTempPath(), $"trackdub-kokoro-empty-cache-{Guid.NewGuid():N}");
        Directory.CreateDirectory(Path.Join(cacheRoot, "onnx-community", "Kokoro-82M-v1.0-ONNX"));
        string manifestRoot = Path.Join(Path.GetTempPath(), $"trackdub-kokoro-repo-{Guid.NewGuid():N}");
        SeedKokoroModelLayout(manifestRoot, includeVoices: true);

        try
        {
            BundledModelManifestRegistry registry = CreateRelocatedKokoroRegistry(kokoroTemplate, manifestRoot);
            var resolver = new BenchmarkModelPathResolver(registry, cacheRoot);
            BenchmarkModelCandidate candidate = resolver.ResolveSingle("kokoro-onnx");

            AssertRootDirectoryContainsVoices(candidate);
            Assert.True(
                PathsEqual(candidate.RootDirectory, manifestRoot),
                "Incomplete cache root must not replace the repo models root that contains voices/.");
        }
        finally
        {
            DeleteDirectory(cacheRoot);
            DeleteDirectory(manifestRoot);
        }
    }

    [Fact]
    public void ResolveSingle_CachedKokoroWithoutDefaultOnnx_SelectsPublishedVariant()
    {
        BundledModelManifestRegistry registry = LoadDefaultManifestRegistry();
        string cacheRoot = Path.Join(Path.GetTempPath(), $"trackdub-kokoro-variant-cache-{Guid.NewGuid():N}");
        string modelRoot = Path.Join(cacheRoot, "onnx-community", "Kokoro-82M-v1.0-ONNX");
        string onnxDirectory = Path.Join(modelRoot, "onnx");
        Directory.CreateDirectory(onnxDirectory);
        File.WriteAllBytes(Path.Join(onnxDirectory, "model_fp16.onnx"), []);
        File.WriteAllBytes(Path.Join(onnxDirectory, "model_q8f16.onnx"), []);
        Directory.CreateDirectory(Path.Join(modelRoot, "voices"));
        File.WriteAllBytes(Path.Join(modelRoot, "voices", "af_heart.bin"), []);

        try
        {
            var resolver = new BenchmarkModelPathResolver(registry, cacheRoot);
            BenchmarkModelCandidate candidate = resolver.ResolveSingle("kokoro-onnx");

            Assert.EndsWith("model_fp16.onnx", candidate.ModelPath, StringComparison.OrdinalIgnoreCase);
            AssertRootDirectoryContainsVoices(candidate);
        }
        finally
        {
            DeleteDirectory(cacheRoot);
        }
    }

    [Fact]
    public void ResolveSingle_CachedKokoroRootDirectoryContainsVoices()
    {
        BundledModelManifestRegistry registry = LoadDefaultManifestRegistry();
        string cacheRoot = CreateKokoroCacheRoot(includeVoices: true);

        try
        {
            var resolver = new BenchmarkModelPathResolver(registry, cacheRoot);
            BenchmarkModelCandidate candidate = resolver.ResolveSingle("kokoro-onnx");
            AssertRootDirectoryContainsVoices(candidate);
        }
        finally
        {
            DeleteDirectory(cacheRoot);
        }
    }

    [Fact]
    public void An_onnx_variant_beside_a_gguf_default_still_resolves()
    {
        string root = Path.Join(Path.GetTempPath(), $"trackdub-mixed-{Guid.NewGuid():N}");
        Directory.CreateDirectory(root);
        try
        {
            File.WriteAllBytes(Path.Join(root, "model.gguf"), []);
            File.WriteAllBytes(Path.Join(root, "model.onnx"), []);
            string manifest = Path.Join(root, "bundled-models.manifest.json");
            File.WriteAllText(manifest, """
                {
                  "schema_version": 1,
                  "models": [
                    {
                      "model_id": "example/mixed",
                      "task": "separation",
                      "engine_family": "mixed",
                      "capabilities": [ "separation" ],
                      "language_coverage": { "source_languages": [ "auto" ], "target_languages": [], "supports_auto_detect": false },
                      "tier": "fast",
                      "license": "MIT",
                      "commercial_allowed": true,
                      "redistribution_allowed": true,
                      "requires_attribution": false,
                      "requires_user_consent": false,
                      "voice_cloning": false,
                      "commercial_safe_mode": true,
                      "source_url": "https://example.invalid/model",
                      "revision": "main",
                      "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                      "aliases": [ "mixed" ],
                      "root_path": ".",
                      "benchmark_entry": "model.gguf",
                      "download_files": [ "model.gguf" ],
                      "variants": [ { "alias": "onnx", "entry_path": "model.onnx", "sha256": "def456", "download_files": [ "model.onnx" ] } ],
                      "hash_verification": { "mode": "required", "algorithm": "SHA-256" }
                    }
                  ]
                }
                """);
            BundledModelManifestRegistry registry = BundledModelManifestRegistry.Load(manifest);

            BenchmarkModelCandidate candidate = new BenchmarkModelPathResolver(registry, null).ResolveSingle("mixed@onnx");

            Assert.EndsWith("model.onnx", candidate.ModelPath, StringComparison.Ordinal);
        }
        finally
        {
            DeleteDirectory(root);
        }
    }

    [Fact]
    public void ResolveSingle_DirectoryReferencePrefersCanonicalModelOverVariantFile()
    {
        string directory = Path.Join(Path.GetTempPath(), $"trackdub-directory-{Guid.NewGuid():N}");
        Directory.CreateDirectory(directory);
        try
        {
            File.WriteAllBytes(Path.Join(directory, "model.onnx"), []);
            File.WriteAllBytes(Path.Join(directory, "model_fp16.onnx"), []);

            BenchmarkModelCandidate candidate = new BenchmarkModelPathResolver(null, null).ResolveSingle(directory);

            Assert.Equal(Path.Join(directory, "model.onnx"), candidate.ModelPath);
        }
        finally
        {
            DeleteDirectory(directory);
        }
    }

    [Fact]
    public void A_gguf_model_is_refused_instead_of_being_given_to_onnx_runtime()
    {
        BenchmarkModelResolutionResult result = new BenchmarkModelPathResolver(LoadDefaultManifestRegistry(), null).Discover("sam-audio-vulkan");

        Assert.Empty(result.Candidates);
        Assert.Contains("GGUF", result.Error, StringComparison.Ordinal);
    }

    [Fact]
    public void A_gguf_file_is_refused_when_it_is_named_by_path()
    {
        string path = Path.Join(Path.GetTempPath(), $"trackdub-{Guid.NewGuid():N}.gguf");
        File.WriteAllBytes(path, []);
        try
        {
            BenchmarkModelResolutionResult result = new BenchmarkModelPathResolver(LoadDefaultManifestRegistry(), null).Discover(path);

            Assert.Empty(result.Candidates);
            Assert.Contains("GGUF", result.Error, StringComparison.Ordinal);
        }
        finally
        {
            File.Delete(path);
        }
    }

    private static BundledModelManifestRegistry LoadDefaultManifestRegistry()
    {
        Assert.True(
            BundledModelManifestRegistry.TryLoadDefault(
                out BundledModelManifestRegistry? registry,
                out string? error),
            error ?? "Bundled model manifest was not found.");
        return registry!;
    }

    private static string CreateKokoroCacheRoot(bool includeVoices)
    {
        string cacheRoot = Path.Join(Path.GetTempPath(), $"trackdub-kokoro-cache-{Guid.NewGuid():N}");
        string modelRoot = Path.Join(cacheRoot, "onnx-community", "Kokoro-82M-v1.0-ONNX");
        SeedKokoroModelLayout(modelRoot, includeVoices);
        return cacheRoot;
    }

    private static void SeedKokoroModelLayout(string modelRoot, bool includeVoices)
    {
        string onnxDirectory = Path.Join(modelRoot, "onnx");
        Directory.CreateDirectory(onnxDirectory);
        File.WriteAllBytes(Path.Join(onnxDirectory, "model.onnx"), []);
        File.WriteAllBytes(Path.Join(onnxDirectory, "model_fp16.onnx"), []);
        if (!includeVoices)
        {
            return;
        }

        Directory.CreateDirectory(Path.Join(modelRoot, "voices"));
        File.WriteAllBytes(Path.Join(modelRoot, "voices", "af_heart.bin"), []);
    }

    private static BundledModelManifestRegistry CreateRelocatedKokoroRegistry(
        BundledModelManifestEntry template,
        string manifestRoot)
    {
        string relocatedRoot = Path.GetFullPath(manifestRoot);
        BundledModelManifestEntry relocated = template with
        {
            RootDirectory = relocatedRoot,
            DefaultBenchmarkEntryPath = Path.Join(relocatedRoot, "onnx", "model.onnx"),
            Variants = [],
        };

        return BundledModelManifestRegistry.CreateForTests("test-kokoro-manifest", [relocated]);
    }

    private static BundledModelManifestEntry RelocateManifestEntry(
        BundledModelManifestEntry template,
        string rootDirectory)
    {
        string relocatedRoot = Path.GetFullPath(rootDirectory);
        return template with
        {
            RootDirectory = relocatedRoot,
            DefaultBenchmarkEntryPath = RelocateManifestPath(
                template.RootDirectory,
                template.DefaultBenchmarkEntryPath,
                relocatedRoot),
            Variants = template.Variants
                .Select(variant => variant with
                {
                    EntryPath = RelocateManifestPath(template.RootDirectory, variant.EntryPath, relocatedRoot),
                })
                .ToArray(),
        };
    }

    private static string RelocateManifestPath(string sourceRoot, string sourcePath, string destinationRoot) =>
        Path.GetFullPath(Path.Join(destinationRoot, Path.GetRelativePath(sourceRoot, sourcePath)));

    private static void AssertRootDirectoryContainsVoices(BenchmarkModelCandidate candidate)
    {
        Assert.True(
            candidate.RootDirectory is not null &&
            Directory.Exists(Path.Join(candidate.RootDirectory, "voices")),
            $"Expected Kokoro RootDirectory to contain voices/, got '{candidate.RootDirectory}'.");
    }

    private static bool PathsEqual(string? left, string right) =>
        left is not null &&
        string.Equals(Path.GetFullPath(left), Path.GetFullPath(right), StringComparison.OrdinalIgnoreCase);

    private static void DeleteDirectory(string path)
    {
        if (Directory.Exists(path))
        {
            Directory.Delete(path, recursive: true);
        }
    }
}
