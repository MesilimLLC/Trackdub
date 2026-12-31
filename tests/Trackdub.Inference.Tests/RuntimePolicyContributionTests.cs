using Microsoft.Extensions.Logging.Abstractions;
using Trackdub.Contracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.ExecutionProviders.Mac;
using Trackdub.Inference.Onnx.QwenTextRefinement;
using Trackdub.Inference.Onnx.Runtime.Planning;
using Trackdub.Inference.Pipelines.TextRefinement;
using Trackdub.Inference.Pipelines.Translation;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Tests;

public sealed class RuntimePolicyContributionTests
{
    [Fact]
    public void RuntimePolicyRegistry_OrdersProvidersDeterministicallyByPriorityThenBackendId()
    {
        var registry = new RuntimePolicyRegistry(
            [
                new StubProviderContributor("zeta", priority: 20, defaultOrder: [ExecutionProviderKind.Cpu]),
                new StubProviderContributor("beta", priority: 10, defaultOrder: [ExecutionProviderKind.Cuda]),
                new StubProviderContributor("alpha", priority: 10, defaultOrder: [ExecutionProviderKind.CoreMl]),
            ],
            []);

        Assert.Equal(
            [ExecutionProviderKind.CoreMl, ExecutionProviderKind.Cuda, ExecutionProviderKind.Cpu],
            registry.DefaultProviderOrder);
    }

    [Fact]
    public void RuntimePolicyRegistry_RejectsDuplicateProviderBackendIdCaseInsensitive()
    {
        Assert.Throws<ArgumentException>(() =>
            new RuntimePolicyRegistry(
                [
                    new StubProviderContributor("Onnx", priority: 100),
                    new StubProviderContributor("onnx", priority: 200),
                ],
                []));
    }

    [Fact]
    public void RuntimePolicyRegistry_RejectsDuplicateEngineFamilyBackendIdCaseInsensitive()
    {
        Assert.Throws<ArgumentException>(() =>
            new RuntimePolicyRegistry(
                [],
                [
                    new StubEngineFamilyContributor("Onnx", priority: 100),
                    new StubEngineFamilyContributor("onnx", priority: 200),
                ]));
    }

    [Fact]
    public void RuntimePolicyRegistry_RejectsDuplicateStageAndEngineFamilyAcrossContributors()
    {
        var registry = new RuntimePolicyRegistry(
            [new StubProviderContributor("base", priority: 10, defaultOrder: [ExecutionProviderKind.Cpu])],
            [
                new StubEngineFamilyContributor("backend-a", priority: 10, stageRequirements: new Dictionary<RuntimeStage, StageRuntimeRequirements>
                {
                    [RuntimeStage.Asr] = new(
                        RuntimeStage.Asr,
                        ModelTask.Asr,
                        ["model-a"],
                        [ExecutionProviderKind.Cpu],
                        ["default"],
                        ["default"],
                        AllowedProvidersByEngineFamily: new Dictionary<string, IReadOnlyList<ExecutionProviderKind>>(StringComparer.OrdinalIgnoreCase)
                        {
                            ["shared-family"] = [ExecutionProviderKind.Cpu],
                        }),
                }),
                new StubEngineFamilyContributor("backend-b", priority: 20, stageRequirements: new Dictionary<RuntimeStage, StageRuntimeRequirements>
                {
                    [RuntimeStage.Asr] = new(
                        RuntimeStage.Asr,
                        ModelTask.Asr,
                        ["model-b"],
                        [ExecutionProviderKind.Cpu],
                        ["default"],
                        ["default"],
                        AllowedProvidersByEngineFamily: new Dictionary<string, IReadOnlyList<ExecutionProviderKind>>(StringComparer.OrdinalIgnoreCase)
                        {
                            ["SHARED-FAMILY"] = [ExecutionProviderKind.Cpu],
                        }),
                }),
            ]);

        Assert.Throws<ArgumentException>(() => _ = registry.StageRequirements);
    }

    [Fact]
    public async Task RuntimePolicyRegistry_RevisionInvalidatesRuntimePlannerPlanCache()
    {
        using var tempDir = new TempDirectory();
        string modelRoot = Path.Join(tempDir.Path, "test-model");
        Directory.CreateDirectory(modelRoot);
        string entryPath = Path.Join(modelRoot, "model.onnx");
        await File.WriteAllBytesAsync(entryPath, [1, 2, 3, 4], TestContext.Current.CancellationToken);

        string sha256 = new('a', 64);
        BundledModelManifestRegistry manifest = CreateManifestRegistry(
            tempDir.Path,
            modelId: "test/rev-model",
            task: "vad",
            engineFamily: "test-vad",
            relativeRoot: "test-model",
            relativeEntryPath: "model.onnx",
            sha256: sha256);
        var cacheRecord = new LocalModelCacheRecord(
            ModelId: "test/rev-model",
            RootPath: modelRoot,
            Revision: "main",
            Sha256: sha256,
            CachedAtUtc: DateTimeOffset.UtcNow);

        var registry = new RuntimePolicyRegistry(
            [new StubProviderContributor("base", priority: 100, defaultOrder: [ExecutionProviderKind.Cpu], supported: [ExecutionProviderKind.Cpu, ExecutionProviderKind.CoreMl])],
            [
                new StubEngineFamilyContributor("base", priority: 100, stageRequirements: new Dictionary<RuntimeStage, StageRuntimeRequirements>
                {
                    [RuntimeStage.Vad] = new(
                        RuntimeStage.Vad,
                        ModelTask.Vad,
                        ["test-vad"],
                        [ExecutionProviderKind.Cpu],
                        ["default"],
                        ["default"]),
                }),
            ]);

        int changedCount = 0;
        registry.Changed += () => changedCount++;
        long initialRevision = registry.Revision;

        var planner = new RuntimePlanner(
            manifest,
            new StubHardwareProfileProvider(new HardwareProfile("macos", "arm64", HasGpu: true, GpuDescription: "Apple M1", TotalRamMb: 16384)),
            new StubExecutionProviderDiscovery([
                new ExecutionProviderAvailability(ExecutionProviderKind.CoreMl, true),
                new ExecutionProviderAvailability(ExecutionProviderKind.Cpu, true),
            ]),
            new StubSmokeTester(),
            new StubModelCacheInventory([cacheRecord]),
            policyRegistry: registry);

        var request = new StageRuntimePlanningRequest(RuntimeStage.Vad);
        StageRuntimePlan firstPlan = await planner.PlanAsync(request, TestContext.Current.CancellationToken);
        Assert.Equal(StageRuntimePlanStatus.Ready, firstPlan.Status);
        Assert.Equal(ExecutionProviderKind.Cpu, firstPlan.ExecutionProvider);

        // Register a higher-priority contributor that promotes CoreML ahead of CPU for test-vad.
        registry.RegisterProviderContributor(
            new StubProviderContributor("accelerator", priority: 10, defaultOrder: [ExecutionProviderKind.CoreMl], supported: [ExecutionProviderKind.CoreMl]));
        registry.RegisterEngineFamilyContributor(
            new StubEngineFamilyContributor("accelerator", priority: 10, stageRequirements: new Dictionary<RuntimeStage, StageRuntimeRequirements>
            {
                [RuntimeStage.Vad] = new(
                    RuntimeStage.Vad,
                    ModelTask.Vad,
                    ["test-vad"],
                    [ExecutionProviderKind.CoreMl],
                    ["default"],
                    ["default"]),
            }));

        Assert.True(registry.Revision > initialRevision);
        Assert.Equal(2, changedCount);

        StageRuntimePlan secondPlan = await planner.PlanAsync(request, TestContext.Current.CancellationToken);
        Assert.Equal(StageRuntimePlanStatus.Ready, secondPlan.Status);
        Assert.Equal(ExecutionProviderKind.CoreMl, secondPlan.ExecutionProvider);
    }

    [Fact]
    public async Task CompositeRuntimeModelArtifactCatalog_MergesFileBackedAndOsProvidedAssetsDeterministically()
    {
        using var tempDir = new TempDirectory();
        string modelRoot = Path.Join(tempDir.Path, "m");
        Directory.CreateDirectory(modelRoot);
        await File.WriteAllBytesAsync(Path.Join(modelRoot, "model.onnx"), [1], TestContext.Current.CancellationToken);
        string sha256 = new('b', 64);
        BundledModelManifestRegistry manifest = CreateManifestRegistry(
            tempDir.Path,
            modelId: "test/file-model",
            task: "asr",
            engineFamily: "whisper-onnx",
            relativeRoot: "m",
            relativeEntryPath: "model.onnx",
            sha256: sha256);
        var cacheInventory = new StubModelCacheInventory([
            new LocalModelCacheRecord("test/file-model", modelRoot, "main", sha256, DateTimeOffset.UtcNow),
        ]);

        var osAsset = new RuntimeModelArtifactDescriptor(
            BackendId: "os-native",
            ModelId: "os/system-asr",
            EngineFamily: "system-asr",
            Stage: RuntimeStage.Asr,
            Kind: RuntimeModelArtifactKind.OsProvidedAsset,
            Version: "1.0",
            Sha256: null,
            IsReady: true,
            ReadinessDetail: "OS-provided asset ready.");

        var catalog = new CompositeRuntimeModelArtifactCatalog([
            new ManifestFileModelArtifactContributor(manifest, cacheInventory),
            new StubArtifactContributor("os-native", priority: 10, [osAsset]),
        ]);

        IReadOnlyList<RuntimeModelArtifactDescriptor> artifacts =
            await catalog.GetArtifactsAsync(TestContext.Current.CancellationToken);
        Assert.Equal(2, artifacts.Count);
        Assert.Equal("os/system-asr", artifacts[0].ModelId);
        Assert.Equal(RuntimeModelArtifactKind.OsProvidedAsset, artifacts[0].Kind);
        Assert.Null(artifacts[0].Sha256);
        Assert.Equal("test/file-model", artifacts[1].ModelId);
        Assert.Equal(RuntimeModelArtifactKind.FileBacked, artifacts[1].Kind);
        Assert.Equal(sha256, artifacts[1].Sha256);
        Assert.True(artifacts[1].IsReady);

        Assert.Throws<ArgumentException>(() =>
            new CompositeRuntimeModelArtifactCatalog([
                new StubArtifactContributor("dup", priority: 10, []),
                new StubArtifactContributor("DUP", priority: 20, []),
            ]));
    }

    [Fact]
    public async Task ManifestFileModelArtifactContributor_DoesNotFakeReadinessForInvalidOrMissingCacheRecords()
    {
        using var tempDir = new TempDirectory();
        string modelRoot = Path.Join(tempDir.Path, "m");
        Directory.CreateDirectory(modelRoot);
        string expectedSha = new('c', 64);
        string wrongSha = new('d', 64);
        BundledModelManifestRegistry manifest = CreateManifestRegistry(
            tempDir.Path,
            modelId: "test/file-model",
            task: "asr",
            engineFamily: "whisper-onnx",
            relativeRoot: "m",
            relativeEntryPath: "model.onnx",
            sha256: expectedSha);

        // 1. Missing required file on disk
        var missingFilesContributor = new ManifestFileModelArtifactContributor(
            manifest,
            new StubModelCacheInventory([new LocalModelCacheRecord("test/file-model", modelRoot, "main", expectedSha, DateTimeOffset.UtcNow)]));
        RuntimeModelArtifactDescriptor missingFiles = Assert.Single(
            await missingFilesContributor.GetArtifactsAsync(TestContext.Current.CancellationToken));
        Assert.False(missingFiles.IsReady);
        Assert.Contains("missing", missingFiles.ReadinessDetail, StringComparison.OrdinalIgnoreCase);

        // Create file on disk for remaining checks
        await File.WriteAllBytesAsync(Path.Join(modelRoot, "model.onnx"), [1], TestContext.Current.CancellationToken);

        // 2. IntegrityFailed status
        var failedIntegrityContributor = new ManifestFileModelArtifactContributor(
            manifest,
            new StubModelCacheInventory([
                new LocalModelCacheRecord(
                    "test/file-model",
                    modelRoot,
                    "main",
                    expectedSha,
                    DateTimeOffset.UtcNow,
                    IntegrityFailed: true),
            ]));
        RuntimeModelArtifactDescriptor failedIntegrity = Assert.Single(
            await failedIntegrityContributor.GetArtifactsAsync(TestContext.Current.CancellationToken));
        Assert.False(failedIntegrity.IsReady);
        Assert.Contains("integrity", failedIntegrity.ReadinessDetail, StringComparison.OrdinalIgnoreCase);

        // 3. Manifest SHA-256 mismatch
        var mismatchedShaContributor = new ManifestFileModelArtifactContributor(
            manifest,
            new StubModelCacheInventory([new LocalModelCacheRecord("test/file-model", modelRoot, "main", wrongSha, DateTimeOffset.UtcNow)]));
        RuntimeModelArtifactDescriptor mismatchedSha = Assert.Single(
            await mismatchedShaContributor.GetArtifactsAsync(TestContext.Current.CancellationToken));
        Assert.False(mismatchedSha.IsReady);
        Assert.Contains("does not match", mismatchedSha.ReadinessDetail, StringComparison.OrdinalIgnoreCase);

        // 4. Variant with DownloadFiles must also require EntryPath (deduplicated)
        string variantRoot = Path.Join(tempDir.Path, "variant-m");
        Directory.CreateDirectory(variantRoot);
        string variantManifestPath = Path.Join(tempDir.Path, "variant.manifest.json");
        File.WriteAllText(
            variantManifestPath,
            $$"""
            {
              "schema_version": 2,
              "models": [
                {
                  "model_id": "test/variant-model",
                  "task": "asr",
                  "engine_family": "whisper-onnx",
                  "tier": "balanced",
                  "lane": "commercial",
                  "license": "mit",
                  "commercial_allowed": true,
                  "redistribution_allowed": true,
                  "requires_attribution": false,
                  "requires_user_consent": false,
                  "voice_cloning": false,
                  "commercial_use_verified": true,
                  "source_url": "https://example.invalid/variant-model",
                  "revision": "main",
                  "sha256": "{{expectedSha}}",
                  "aliases": ["whisper-onnx"],
                  "root_path": "variant-m",
                  "benchmark_entry": "entry.onnx",
                  "variants": [
                    {
                      "alias": "fp16",
                      "entry_path": "entry.onnx",
                      "download_files": ["weights.bin"]
                    }
                  ]
                }
              ]
            }
            """);
        BundledModelManifestRegistry variantManifest = BundledModelManifestRegistry.Load(variantManifestPath);
        await File.WriteAllBytesAsync(Path.Join(variantRoot, "weights.bin"), [1], TestContext.Current.CancellationToken);

        var variantContributor = new ManifestFileModelArtifactContributor(
            variantManifest,
            new StubModelCacheInventory([new LocalModelCacheRecord("test/variant-model", variantRoot, "main", expectedSha, DateTimeOffset.UtcNow)]));
        RuntimeModelArtifactDescriptor missingEntry = Assert.Single(
            await variantContributor.GetArtifactsAsync(TestContext.Current.CancellationToken));
        Assert.False(missingEntry.IsReady);
        Assert.Equal(["weights.bin", "entry.onnx"], missingEntry.RelativeFiles);

        await File.WriteAllBytesAsync(Path.Join(variantRoot, "entry.onnx"), [2], TestContext.Current.CancellationToken);
        RuntimeModelArtifactDescriptor readyVariant = Assert.Single(
            await variantContributor.GetArtifactsAsync(TestContext.Current.CancellationToken));
        Assert.True(readyVariant.IsReady);
    }

    [Fact]
    public async Task ManifestFileModelArtifactContributor_ExcludesAppleNativeManifestEntries()
    {
        Assert.True(
            BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? manifest, out string? error),
            error);

        var contributor = new ManifestFileModelArtifactContributor(
            manifest!,
            new StubModelCacheInventory([]));
        IReadOnlyList<RuntimeModelArtifactDescriptor> artifacts =
            await contributor.GetArtifactsAsync(TestContext.Current.CancellationToken);

        Assert.DoesNotContain(artifacts, static a =>
            string.Equals(a.ModelId, "apple/speech-analyzer", StringComparison.OrdinalIgnoreCase) ||
            string.Equals(a.ModelId, "fluid-inference/speaker-diarization-coreml", StringComparison.OrdinalIgnoreCase));
    }

    [Fact]
    public void RuntimePolicyRegistry_CollectionConstructorInitializesNonZeroRevisionAndHandlesMissingDirectMl()
    {
        var empty = new RuntimePolicyRegistry();
        Assert.Equal(0, empty.Revision);

        var populated = new RuntimePolicyRegistry(
            [new StubProviderContributor("mac-only", priority: 10, [ExecutionProviderKind.CoreMl, ExecutionProviderKind.Cpu])],
            [OnnxRuntimeEngineFamilyPolicyContributor.Instance]);
        Assert.True(populated.Revision > 0);
        Assert.Contains(RuntimeStage.OverlapRescue, populated.StageRequirements.Keys);
        Assert.Contains(RuntimeStage.Tts, populated.StageRequirements.Keys);
    }

    [Fact]
    public async Task CompositeTranslationLanguageRouter_PrefersAvailableOverUnavailableAndMergesTargets()
    {
        var unavailableFirst = new StubTranslationRouteContributor(
            "backend-a",
            priority: 10,
            route: new TranslationRouteSelection("en", "es", TranslationRoutingKind.Unavailable, IsAvailable: false, "BackendA", "Not installed"),
            targets:
            [
                new TranslationTargetLanguageOption("es", "Spanish", TranslationRoutingKind.Unavailable, IsAvailable: false, "Not installed"),
                new TranslationTargetLanguageOption("fr", "French", TranslationRoutingKind.Direct, IsAvailable: true, "Ready on A"),
            ]);
        var availableSecond = new StubTranslationRouteContributor(
            "backend-b",
            priority: 20,
            route: new TranslationRouteSelection("en", "es", TranslationRoutingKind.Direct, IsAvailable: true, "BackendB", "Ready on B"),
            targets:
            [
                new TranslationTargetLanguageOption("es", "Spanish", TranslationRoutingKind.Direct, IsAvailable: true, "Ready on B"),
                new TranslationTargetLanguageOption("de", "German", TranslationRoutingKind.Direct, IsAvailable: false, "Downloadable", TranslationPreparationStatus.DownloadRequired),
            ]);

        var router = new CompositeTranslationLanguageRouter([availableSecond, unavailableFirst]);

        TranslationRouteSelection selected = await router.ResolveRouteAsync("en", "es", TestContext.Current.CancellationToken);
        Assert.True(selected.IsAvailable);
        Assert.Equal("BackendB", selected.ProviderName);

        IReadOnlyList<TranslationTargetLanguageOption> targets =
            await router.GetSupportedTargetLanguagesAsync("en", TestContext.Current.CancellationToken);
        Assert.Equal(["es", "fr", "de"], targets.Select(static t => t.LanguageCode).ToArray());
        Assert.True(targets[0].IsAvailable);
        Assert.Equal("Ready on B", targets[0].Detail);
        Assert.True(targets[1].IsAvailable);
        Assert.True(targets[2].IsSelectable);

        Assert.Throws<ArgumentException>(() =>
            new CompositeTranslationLanguageRouter([
                new StubTranslationRouteContributor("onnx", 10, selected, []),
                new StubTranslationRouteContributor("ONNX", 20, selected, []),
            ]));
    }

    [Fact]
    public void CompositeTextRefinementRoutingPolicy_ComposesInPriorityOrderAndRejectsDuplicates()
    {
        var policy = new CompositeTextRefinementRoutingPolicy([
            new OnnxTextRefinementPolicyContributor(),
            new StubTextRefinementPolicyContributor("custom", priority: 10, defaultFamily: "custom-llm", prefixes: ["custom-"]),
        ]);

        Assert.Equal("custom-llm", policy.DefaultEngineFamily);
        Assert.True(policy.MatchesAlias("custom-fast", "custom-small"));
        Assert.True(policy.MatchesAlias("gemini-2.5-flash", "gemini-pro"));
        Assert.True(policy.MatchesAlias("qwen-instruct", "qwen-instruct"));
        Assert.False(policy.MatchesAlias("qwen-instruct", "unrelated"));

        Assert.Throws<ArgumentException>(() =>
            new CompositeTextRefinementRoutingPolicy([
                new StubTextRefinementPolicyContributor("onnx", 10, "a", []),
                new StubTextRefinementPolicyContributor("ONNX", 20, "b", []),
            ]));
    }

    [Fact]
    public void MacDeviceEnumerator_UsesContributedProvidersAndUnifiedMemoryProbeWithoutAne()
    {
        const string sampleProfilerJson = """
            {
              "SPDisplaysDataType": [
                {
                  "sppci_model": "Apple M2 Max"
                }
              ]
            }
            """;

        var registry = new RuntimePolicyRegistry(
            [
                new StubProviderContributor(
                    "custom-mac",
                    priority: 50,
                    macProviders: kind => kind switch
                    {
                        DeviceKind.IntegratedGpu => [ExecutionProviderKind.CoreMl],
                        DeviceKind.Cpu => [ExecutionProviderKind.Cpu],
                        _ => [],
                    }),
            ],
            []);
        var probe = new StubMacUnifiedMemoryProbe(new MacUnifiedMemorySnapshot(
            TotalPhysicalMemoryMb: 32768,
            AvailableMemoryMb: 20480,
            RecommendedWorkingSetMb: 24576,
            IsUnifiedMemory: true));

#pragma warning disable CA1416 // Testing pure JSON parsing with injected probe and policy registry
        var enumerator = new MacDeviceEnumerator(
            NullLogger<MacDeviceEnumerator>.Instance,
            bindingIdentityProvider: null,
            unifiedMemoryProbe: probe,
            policyRegistry: registry);

        List<DeviceEntry> devices = enumerator.ParseSystemProfilerJson(sampleProfilerJson);
#pragma warning restore CA1416

        Assert.Equal(2, devices.Count);
        DeviceEntry gpu = Assert.Single(devices, static d => d.Kind == DeviceKind.IntegratedGpu);
        Assert.Equal("Apple M2 Max", gpu.AdapterDescription);
        Assert.Equal("Apple", gpu.VendorName);
        Assert.Equal(0, gpu.DedicatedVramMb);
        Assert.Equal(32768, gpu.SharedMemoryMb);
        Assert.Equal([ExecutionProviderKind.CoreMl], gpu.SupportedProviders);

        DeviceEntry cpu = Assert.Single(devices, static d => d.Kind == DeviceKind.Cpu);
        Assert.Contains(ExecutionProviderKind.Cpu, cpu.SupportedProviders);
        Assert.DoesNotContain(devices, static d => d.Kind == DeviceKind.Npu);
    }

    [Fact]
    public void SamAudioVulkanPolicy_IsContributedByGgmlAndNotByOnnx()
    {
        var onnx = new RuntimePolicyRegistry(
            [OnnxRuntimeProviderPolicyContributor.Instance],
            [OnnxRuntimeEngineFamilyPolicyContributor.Instance]);
        var ggml = new RuntimePolicyRegistry(
            [Trackdub.Inference.Ggml.Runtime.GgmlRuntimeProviderPolicyContributor.Instance],
            [Trackdub.Inference.Ggml.Runtime.GgmlEngineFamilyPolicyContributor.Instance]);

        Assert.DoesNotContain(ExecutionProviderKind.Vulkan, onnx.SupportedProviders);
        Assert.False(onnx.IsRecognizedExpectedRuntimeToken("audiocpp-vulkan"));
        StageRuntimeRequirements onnxSeparation = onnx.StageRequirements[RuntimeStage.Separation];
        Assert.DoesNotContain("sam-audio-vulkan", onnxSeparation.AllowedProvidersByEngineFamily!.Keys);
        Assert.Null(onnxSeparation.AmdOnlyAutomaticEngineFamilies);

        Assert.True(ggml.IsExpectedRuntimeTokenCompatible("audiocpp-vulkan", ExecutionProviderKind.Vulkan));
        Assert.True(ggml.IsRecognizedExpectedRuntimeToken("audiocpp-vulkan"));
        StageRuntimeRequirements ggmlSeparation = ggml.StageRequirements[RuntimeStage.Separation];
        Assert.Equal([ExecutionProviderKind.Vulkan], ggmlSeparation.AllowedProvidersByEngineFamily!["sam-audio-vulkan"]);
        Assert.Equal(["sam-audio-vulkan"], ggmlSeparation.AmdOnlyAutomaticEngineFamilies);
        Assert.Null(ggmlSeparation.AllowedEngineFamilies);
    }

    [Fact]
    public void OnnxRuntimeProviderPolicyContributor_EvaluatesWhisperCoreMlMacOs27Guard()
    {
        var registry = new RuntimePolicyRegistry([OnnxRuntimeProviderPolicyContributor.Instance], []);

        RuntimeProviderGuardDecision? fallback = registry.EvaluateRuntimeProviderGuard(
            new RuntimeProviderGuardContext(
                EngineFamily: "whisper-onnx",
                Provider: ExecutionProviderKind.CoreMl,
                IsMacOs: true,
                IsAppleSilicon: true,
                OsMajorVersion: 27,
                RequirePreferredExecutionProvider: false,
                ComputeUnitsOverride: ""));
        Assert.NotNull(fallback);
        Assert.False(fallback.ThrowNotSupported);
        Assert.Equal(ExecutionProviderKind.Cpu, fallback.SelectedProvider);
        Assert.Equal("coreml", fallback.RequestedProviderOverride);
        Assert.Equal(CoreMlExecutionProviderOptions.WhisperDefaultCoreMlUnsafeMessage, fallback.FallbackDetail);

        RuntimeProviderGuardDecision? requiredRefusal = registry.EvaluateRuntimeProviderGuard(
            new RuntimeProviderGuardContext(
                EngineFamily: "whisper-onnx",
                Provider: ExecutionProviderKind.CoreMl,
                IsMacOs: true,
                IsAppleSilicon: true,
                OsMajorVersion: 27,
                RequirePreferredExecutionProvider: true,
                ComputeUnitsOverride: ""));
        Assert.NotNull(requiredRefusal);
        Assert.True(requiredRefusal.ThrowNotSupported);
        Assert.Equal(CoreMlExecutionProviderOptions.WhisperDefaultCoreMlUnsafeMessage, requiredRefusal.RefusalMessage);

        RuntimeProviderGuardDecision? aneAllowed = registry.EvaluateRuntimeProviderGuard(
            new RuntimeProviderGuardContext(
                EngineFamily: "whisper-onnx",
                Provider: ExecutionProviderKind.CoreMl,
                IsMacOs: true,
                IsAppleSilicon: true,
                OsMajorVersion: 27,
                RequirePreferredExecutionProvider: true,
                ComputeUnitsOverride: "ane"));
        Assert.Null(aneAllowed);
    }

    [Fact]
    public void OnnxRuntimeProviderPolicyContributor_KokoroWindowsBlackwellCudaUsesVerifiedFp32()
    {
        var registry = new RuntimePolicyRegistry([OnnxRuntimeProviderPolicyContributor.Instance], []);
        var windows = new HardwareProfile("windows", "x64", HasGpu: true, GpuDescription: "NVIDIA RTX 5070", TotalRamMb: 65536);
        var linux = windows with { OperatingSystem = "linux" };
        var ada = windows with { GpuDescription = "NVIDIA RTX 4090" };
        var workstationAda = windows with { GpuDescription = "NVIDIA RTX 5000 Ada Generation" };
        var explicitAda = windows with { NvidiaGpuArchitecture = NvidiaGpuArchitectureBucket.Ada };
        var quadro = windows with { GpuDescription = "NVIDIA Quadro RTX 5000" };
        BundledModelManifestEntry entry = CreateManifestEntry(
            modelId: "onnx-community/Kokoro-82M-v1.0-ONNX", task: "tts", engineFamily: "kokoro",
            rootDirectory: "C:/models/kokoro", entryPath: "C:/models/kokoro/model.onnx",
            variants: [new BundledModelManifestVariant("default", "C:/models/kokoro/model.onnx", [])]);

        Assert.Equal("default", registry.GetRequiredVariantAliasForProvider(entry, ExecutionProviderKind.Cuda, windows));
        Assert.Null(registry.GetRequiredVariantAliasForProvider(entry, ExecutionProviderKind.Cpu, windows));
        Assert.Null(registry.GetRequiredVariantAliasForProvider(entry, ExecutionProviderKind.Cuda, linux));
        Assert.Null(registry.GetRequiredVariantAliasForProvider(entry, ExecutionProviderKind.Cuda, ada));
        Assert.Null(registry.GetRequiredVariantAliasForProvider(entry, ExecutionProviderKind.Cuda, workstationAda));
        Assert.Null(registry.GetRequiredVariantAliasForProvider(entry, ExecutionProviderKind.Cuda, explicitAda));
        Assert.Null(registry.GetRequiredVariantAliasForProvider(entry, ExecutionProviderKind.Cuda, quadro));
        Assert.Null(registry.DescribeProviderExportSkip(entry, ExecutionProviderKind.Cuda, windows, null, null));
        RuntimePlanFallback? refusal = registry.DescribeProviderExportSkip(entry, ExecutionProviderKind.Cuda, windows, "fp16", null);
        Assert.NotNull(refusal);
        Assert.Equal(RuntimePlanFallbackCode.NoCompatibleVariant, refusal.Code);
        Assert.Contains("silent", refusal.Detail, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public void OnnxRuntimeProviderPolicyContributor_EnforcesPhiWindowsCudaGpuInt4Rule()
    {
        var registry = new RuntimePolicyRegistry([OnnxRuntimeProviderPolicyContributor.Instance], []);
        var windowsHardware = new HardwareProfile("windows", "x64", HasGpu: true, GpuDescription: "NVIDIA RTX 4090", TotalRamMb: 32768);
        var linuxHardware = new HardwareProfile("linux", "x64", HasGpu: true, GpuDescription: "NVIDIA RTX 4090", TotalRamMb: 32768);
        BundledModelManifestEntry phiEntry = CreateManifestEntry(
            modelId: "microsoft/phi-4-mini-instruct-onnx",
            task: "translation",
            engineFamily: "phi-genai",
            rootDirectory: "C:\\models\\phi",
            entryPath: "C:\\models\\phi\\model.onnx",
            variants: [new BundledModelManifestVariant("gpu-int4", "C:\\models\\phi\\gpu\\model.onnx", ["gpu/model.onnx"])]);

        Assert.Equal("gpu-int4", registry.GetRequiredVariantAliasForProvider(phiEntry, ExecutionProviderKind.Cuda, windowsHardware));
        Assert.Null(registry.GetRequiredVariantAliasForProvider(phiEntry, ExecutionProviderKind.Cuda, linuxHardware));
        Assert.Null(registry.GetRequiredVariantAliasForProvider(phiEntry, ExecutionProviderKind.Cpu, windowsHardware));

        RuntimePlanFallback? wrongVariant = registry.DescribeProviderExportSkip(
            phiEntry, ExecutionProviderKind.Cuda, windowsHardware, "cpu-int4", cacheFailure: null);
        Assert.NotNull(wrongVariant);
        Assert.Equal(RuntimePlanFallbackCode.NoCompatibleVariant, wrongVariant.Code);
        Assert.Contains("variant 'cpu-int4' was requested", wrongVariant.Detail);

        RuntimePlanFallback? uncached = registry.DescribeProviderExportSkip(
            phiEntry, ExecutionProviderKind.Cuda, windowsHardware, null,
            new RuntimePlanFallback(RuntimePlanFallbackCode.ModelNotCached, "Missing file."));
        Assert.NotNull(uncached);
        Assert.Equal(RuntimePlanFallbackCode.ModelNotCached, uncached.Code);
        Assert.Contains("not ready in the model cache", uncached.Detail);
    }

    private static BundledModelManifestRegistry CreateManifestRegistry(
        string baseDirectory,
        string modelId,
        string task,
        string engineFamily,
        string relativeRoot,
        string relativeEntryPath,
        string sha256 = "")
    {
        string manifestPath = Path.Join(baseDirectory, "test.manifest.json");
        string json = $$"""
            {
              "schema_version": 2,
              "models": [
                {
                  "model_id": "{{modelId}}",
                  "task": "{{task}}",
                  "engine_family": "{{engineFamily}}",
                  "tier": "balanced",
                  "lane": "commercial",
                  "license": "mit",
                  "commercial_allowed": true,
                  "redistribution_allowed": true,
                  "requires_attribution": false,
                  "requires_user_consent": false,
                  "voice_cloning": false,
                  "commercial_use_verified": true,
                  "source_url": "https://example.invalid/model",
                  "revision": "main",
                  "sha256": "{{sha256}}",
                  "aliases": ["{{engineFamily}}"],
                  "root_path": "{{relativeRoot}}",
                  "benchmark_entry": "{{relativeEntryPath}}",
                  "download_files": ["{{relativeEntryPath}}"]
                }
              ]
            }
            """;
        File.WriteAllText(manifestPath, json);
        return BundledModelManifestRegistry.Load(manifestPath);
    }

    private static BundledModelManifestEntry CreateManifestEntry(
        string modelId,
        string task,
        string engineFamily,
        string rootDirectory,
        string entryPath,
        string sha256 = "",
        IReadOnlyList<BundledModelManifestVariant>? variants = null) =>
        new(
            ModelId: modelId,
            Task: task,
            EngineFamily: engineFamily,
            Capabilities: [],
            LanguageCoverage: ModelLanguageCoverage.Empty,
            Tier: "balanced",
            Lane: ModelLane.Commercial,
            License: "MIT",
            CommercialAllowed: true,
            RedistributionAllowed: true,
            RequiresAttribution: false,
            RequiresUserConsent: false,
            VoiceCloning: false,
            CommercialUseVerified: true,
            SourceUrl: "https://example.invalid/model",
            Revision: "main",
            Sha256: sha256,
            DownloadFiles: [Path.GetFileName(entryPath)],
            DownloadFileSources: new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase),
            DownloadFileHashes: new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase),
            Aliases: [engineFamily],
            RootDirectory: rootDirectory,
            DefaultBenchmarkEntryPath: entryPath,
            Variants: variants ?? [new BundledModelManifestVariant("default", entryPath, [Path.GetFileName(entryPath)])]);

    private sealed class StubProviderContributor(
        string backendId,
        int priority,
        IReadOnlyList<ExecutionProviderKind>? defaultOrder = null,
        IReadOnlyList<ExecutionProviderKind>? supported = null,
        Func<DeviceKind, IReadOnlyList<ExecutionProviderKind>>? macProviders = null)
        : IRuntimeProviderPolicyContributor
    {
        public string BackendId => backendId;
        public int Priority => priority;
        public IReadOnlyList<ExecutionProviderKind> DefaultProviderOrder => defaultOrder ?? [];
        public IReadOnlyList<ExecutionProviderKind> SupportedProviders => supported ?? defaultOrder ?? [];
        public IReadOnlyList<ExecutionProviderKind> GetMacDeviceSupportedProviders(DeviceKind deviceKind) =>
            macProviders?.Invoke(deviceKind) ?? [];
    }

    private sealed class StubEngineFamilyContributor(
        string backendId,
        int priority,
        IReadOnlyDictionary<RuntimeStage, StageRuntimeRequirements>? stageRequirements = null)
        : IRuntimeEngineFamilyPolicyContributor
    {
        public string BackendId => backendId;
        public int Priority => priority;
        public IReadOnlyDictionary<RuntimeStage, StageRuntimeRequirements> GetStageRequirements(
            IReadOnlyList<ExecutionProviderKind> defaultProviderOrder) =>
            stageRequirements ?? new Dictionary<RuntimeStage, StageRuntimeRequirements>();
    }

    private sealed class StubArtifactContributor(
        string backendId,
        int priority,
        IReadOnlyList<RuntimeModelArtifactDescriptor> artifacts)
        : IRuntimeModelArtifactContributor
    {
        public string BackendId => backendId;
        public int Priority => priority;
        public Task<IReadOnlyList<RuntimeModelArtifactDescriptor>> GetArtifactsAsync(
            CancellationToken cancellationToken = default) =>
            Task.FromResult(artifacts);
    }

    private sealed class StubTranslationRouteContributor(
        string backendId,
        int priority,
        TranslationRouteSelection route,
        IReadOnlyList<TranslationTargetLanguageOption> targets)
        : ITranslationRouteContributor
    {
        public string BackendId => backendId;
        public int Priority => priority;

        public Task<IReadOnlyList<TranslationTargetLanguageOption>> GetSupportedTargetLanguagesAsync(
            string sourceLanguage,
            CancellationToken cancellationToken) =>
            Task.FromResult(targets);

        public Task<TranslationRouteSelection> ResolveRouteAsync(
            string sourceLanguage,
            string targetLanguage,
            CancellationToken cancellationToken,
            string? preferredModelAlias = null) =>
            Task.FromResult(route);
    }

    private sealed class StubTextRefinementPolicyContributor(
        string backendId,
        int priority,
        string? defaultFamily,
        IReadOnlyList<string> prefixes)
        : ITextRefinementPolicyContributor
    {
        public string BackendId => backendId;
        public int Priority => priority;
        public string? DefaultEngineFamily => defaultFamily;
        public IReadOnlyList<string> PrefixMatchFamilies => prefixes;
    }

    private sealed class StubMacUnifiedMemoryProbe(MacUnifiedMemorySnapshot? snapshot) : IMacUnifiedMemoryProbe
    {
        public MacUnifiedMemorySnapshot? Query() => snapshot;
    }

    private sealed class StubHardwareProfileProvider(HardwareProfile profile) : IHardwareProfileProvider
    {
        public Task<HardwareProfile> GetCurrentAsync(CancellationToken cancellationToken = default) =>
            Task.FromResult(profile);
    }

    private sealed class StubExecutionProviderDiscovery(IReadOnlyList<ExecutionProviderAvailability> availabilities)
        : IExecutionProviderDiscovery
    {
        public Task<IReadOnlyList<ExecutionProviderAvailability>> DiscoverAsync(
            HardwareProfile hardwareProfile,
            CancellationToken cancellationToken = default) =>
            Task.FromResult(availabilities);
    }

    private sealed class StubSmokeTester : IExecutionProviderSmokeTester
    {
        public Task<ExecutionProviderSmokeTestResult> SmokeTestAsync(
            ExecutionProviderSmokeTestRequest request,
            CancellationToken cancellationToken = default) =>
            Task.FromResult(new ExecutionProviderSmokeTestResult(true, "ok"));
    }

    private sealed class StubModelCacheInventory(IReadOnlyList<LocalModelCacheRecord> records) : IModelCacheInventory
    {
        public Task<IReadOnlyList<LocalModelCacheRecord>> LoadAsync(CancellationToken cancellationToken = default) =>
            Task.FromResult(records);
    }

    private sealed class TempDirectory : IDisposable
    {
        public string Path { get; } = System.IO.Path.Join(
            System.IO.Path.GetTempPath(),
            "trackdub-policy-tests-" + Guid.NewGuid().ToString("N"));

        public TempDirectory() => Directory.CreateDirectory(Path);

        public void Dispose()
        {
            try
            {
                if (Directory.Exists(Path))
                {
                    Directory.Delete(Path, recursive: true);
                }
            }
            catch
            {
                // Best-effort cleanup.
            }
        }
    }
}
