using System.Reflection;
using Trackdub.Inference.Pipelines.TextRefinement;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.RegularExpressions;
using Trackdub.Contracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.Translation;
using Trackdub.Domain;
using Trackdub.Domain.Translation;
using Trackdub.Inference.Onnx.QwenTextRefinement;
using Trackdub.Inference.Onnx.Translation;
using Trackdub.Inference.Onnx.Worker;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.TestDoubles;

namespace Trackdub.Inference.Tests.PlanningGolden;

internal static class PlanningGoldenHarness
{
    internal const int SchemaVersion = 1;
    internal const string ValidSha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    private static readonly DateTimeOffset FixedTimestamp = new(2026, 1, 1, 0, 0, 0, TimeSpan.Zero);
    private static readonly string ManifestRelativePath = Path.Join(
        "src", "Trackdub.Inference", "Runtime", "ModelManifest", "bundled-models.manifest.json");

    internal static JsonSerializerOptions JsonOptions { get; } = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
        Converters = { new JsonStringEnumConverter() },
    };

    internal static string CanonicalJson(object value) =>
        JsonSerializer.Serialize(value, JsonOptions).Replace("\r\n", "\n", StringComparison.Ordinal) + "\n";

    internal static GoldenCaseSet LoadCases(string path)
    {
        GoldenCaseSet cases = JsonSerializer.Deserialize<GoldenCaseSet>(File.ReadAllText(path), JsonOptions)
            ?? throw new InvalidDataException($"Planning golden cases could not be read from '{path}'.");
        foreach (GoldenModel model in cases.Models)
        {
            _ = NormalizeRelative(model.CacheRoot);
            foreach (string file in model.Files)
            {
                _ = NormalizeRelative(file);
            }
        }

        foreach (GoldenCase testCase in cases.Cases)
        {
            if (!IsSupportedCacheScenario(testCase.CacheScenario))
            {
                throw new InvalidOperationException($"Unsupported golden cache scenario '{testCase.CacheScenario}'.");
            }
        }

        return cases;
    }

    internal static BundledModelManifestRegistry LoadRegistry(string repoRoot)
    {
        using var environment = new ClearedEnvironment();
        return LoadRegistryCore(repoRoot);
    }

    internal static GoldenCaseSet CreateCases(BundledModelManifestRegistry registry)
    {
        BundledModelManifestEntry[] entries = SelectEntries(registry);
        GoldenModel[] models = entries.Select(CreateModel).ToArray();
        var cases = new List<GoldenCase>();

        foreach (GoldenModel model in models)
        {
            string?[] aliases = model.Aliases.Take(2).Select(alias => (string?)alias).ToArray();
            string?[] variants = [null, .. model.VariantPins];
            foreach ((string operatingSystem, string architecture, long dedicatedVramMb, long totalRamMb) in HardwareProfiles())
            {
                ExecutionProviderKind?[] providers = operatingSystem == "windows"
                    ? [null, ExecutionProviderKind.Cpu, ExecutionProviderKind.Cuda]
                    : [null, ExecutionProviderKind.Cpu, ExecutionProviderKind.CoreMl];
                foreach (GoldenScenario scenario in MainScenarios())
                {
                    foreach (string? alias in aliases)
                    {
                        foreach (string? variant in variants)
                        {
                            foreach (ExecutionProviderKind? provider in providers)
                            {
                                cases.Add(new GoldenCase
                                {
                                    ModelId = model.ModelId,
                                    ModelAlias = alias,
                                    Stage = model.Stage,
                                    ProviderPin = provider,
                                    VariantPin = variant,
                                    OperatingSystem = operatingSystem,
                                    Architecture = architecture,
                                    CacheScenario = scenario.Name,
                                    ProviderAvailability = scenario.Availability,
                                    DedicatedVramMb = dedicatedVramMb,
                                    TotalRamMb = totalRamMb,
                                });
                            }
                        }
                    }
                }
            }
        }

        HashSet<string> cpuOnlyModels = new(StringComparer.OrdinalIgnoreCase)
        {
            "onnx-community/silero-vad",
            "microsoft/Phi-4-mini-instruct-onnx",
            "onnx-community/opus-mt-en-es",
            "google/madlad400-3b-mt",
        };
        foreach (GoldenModel model in models.Where(model => cpuOnlyModels.Contains(model.ModelId)))
        {
            foreach ((string operatingSystem, string architecture, long dedicatedVramMb, long totalRamMb) in HardwareProfiles())
            {
                foreach (string? alias in model.Aliases.Take(2))
                {
                    foreach (string? variant in new List<string?> { null }.Concat(model.VariantPins))
                    {
                        foreach (ExecutionProviderKind? provider in new ExecutionProviderKind?[] { null, ExecutionProviderKind.Cpu })
                        {
                            cases.Add(new GoldenCase
                            {
                                ModelId = model.ModelId,
                                ModelAlias = alias,
                                Stage = model.Stage,
                                ProviderPin = provider,
                                VariantPin = variant,
                                OperatingSystem = operatingSystem,
                                Architecture = architecture,
                                CacheScenario = "cached-cpu-only",
                                ProviderAvailability = "cpu-only",
                                DedicatedVramMb = dedicatedVramMb,
                                TotalRamMb = totalRamMb,
                            });
                        }
                    }
                }
            }
        }

        const string phiModelId = "microsoft/Phi-4-mini-instruct-onnx";
        GoldenModel? phi = models.SingleOrDefault(model => model.ModelId == phiModelId);
        if (phi is not null)
        {
            foreach (string alias in phi.Aliases)
            {
                foreach (string variant in new[] { "gpu-int4", "cpu-int4" })
                {
                    foreach (ExecutionProviderKind provider in new[] { ExecutionProviderKind.Cuda, ExecutionProviderKind.Cpu })
                    {
                        cases.Add(new GoldenCase
                        {
                            ModelId = phi.ModelId,
                            ModelAlias = alias,
                            Stage = phi.Stage,
                            ProviderPin = provider,
                            VariantPin = variant,
                            OperatingSystem = "windows",
                            Architecture = "x64",
                            CacheScenario = "partial-gpu-missing",
                            ProviderAvailability = "all",
                            DedicatedVramMb = 12_227,
                            TotalRamMb = 32_768,
                        });
                    }
                }
            }
        }

        GoldenCase[] ordered = cases
            .OrderBy(testCase => testCase.OperatingSystem, StringComparer.Ordinal)
            .ThenBy(testCase => testCase.CacheScenario, StringComparer.Ordinal)
            .ThenBy(testCase => testCase.ModelId, StringComparer.Ordinal)
            .ThenBy(testCase => testCase.ModelAlias, StringComparer.Ordinal)
            .ThenBy(testCase => testCase.ProviderPin?.ToString() ?? "auto", StringComparer.Ordinal)
            .ThenBy(testCase => testCase.VariantPin ?? "default", StringComparer.Ordinal)
            .Select((testCase, index) => testCase with { Id = $"case-{index + 1:D4}" })
            .ToArray();

        return new GoldenCaseSet
        {
            SchemaVersion = SchemaVersion,
            Models = models.ToList(),
            Cases = ordered.ToList(),
        };
    }

    internal static async Task<string> RunRuntimePlansAsync(GoldenCaseSet cases, string repoRoot)
    {
        using var environment = new ClearedEnvironment();
        BundledModelManifestRegistry registry = LoadRegistryCore(repoRoot);
        string tempRoot = Path.Join(Path.GetTempPath(), $"trackdub-planning-golden-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempRoot);
        try
        {
            var roots = new Dictionary<(string ModelId, string Scenario), string>();
            foreach ((string modelId, string scenario) in cases.Cases.Select(testCase => (testCase.ModelId, testCase.CacheScenario)).Distinct())
            {
                GoldenModel model = cases.Models.Single(candidate => candidate.ModelId == modelId);
                string root = Path.Join(tempRoot, $"{model.CacheRoot}-{scenario}".Replace('/', Path.DirectorySeparatorChar));
                roots[(modelId, scenario)] = root;
                if (scenario == "not-cached")
                {
                    continue;
                }

                foreach (string file in model.Files)
                {
                    if (scenario == "partial-gpu-missing" && IsGpuFile(file))
                    {
                        continue;
                    }

                    WritePlaceholder(root, file);
                }
            }

            var plans = new List<GoldenPlan>();
            foreach (GoldenCase testCase in cases.Cases.OrderBy(testCase => testCase.Id, StringComparer.Ordinal))
            {
                GoldenModel model = cases.Models.Single(candidate => candidate.ModelId == testCase.ModelId);
                string root = roots[(testCase.ModelId, testCase.CacheScenario)];
                IReadOnlyList<LocalModelCacheRecord> records = testCase.CacheScenario == "not-cached"
                    ? []
                    : [new LocalModelCacheRecord(model.ModelId, root, model.Revision, model.Sha256, FixedTimestamp)];
                var hardware = new FakeHardwareProfileProvider
                {
                    Profile = new HardwareProfile(
                        testCase.OperatingSystem,
                        testCase.Architecture,
                        HasGpu: testCase.OperatingSystem == "macos" || testCase.DedicatedVramMb > 0,
                        GpuDescription: testCase.OperatingSystem == "macos" ? "Golden Apple GPU" : "Golden NVIDIA GPU",
                        DedicatedVramMb: testCase.DedicatedVramMb,
                        TotalRamMb: testCase.TotalRamMb),
                };
                bool allProviders = testCase.ProviderAvailability == "all";
                bool windows = testCase.OperatingSystem == "windows";
                var discovery = new FakeExecutionProviderDiscovery(
                [
                    new ExecutionProviderAvailability(ExecutionProviderKind.Cpu, true),
                    new ExecutionProviderAvailability(ExecutionProviderKind.Cuda, allProviders && windows),
                    new ExecutionProviderAvailability(ExecutionProviderKind.CoreMl, allProviders && !windows),
                    new ExecutionProviderAvailability(ExecutionProviderKind.DirectMl, allProviders && windows),
                    new ExecutionProviderAvailability(ExecutionProviderKind.TensorRTRtx, allProviders && windows),
                ]);
                var smoke = new FakeExecutionProviderSmokeTester(
                    _ => throw new InvalidOperationException("Golden planning must not invoke smoke tests."));
                var planner = new RuntimePlanner(
                    registry,
                    hardware,
                    discovery,
                    smoke,
                    new global::Trackdub.TestDoubles.InMemoryModelCacheInventory(records));
                var request = new StageRuntimePlanningRequest(
                    testCase.Stage,
                    PreferredModelAlias: testCase.ModelAlias,
                    PreferredExecutionProvider: testCase.ProviderPin,
                    RequirePreferredExecutionProvider: testCase.ProviderPin is not null,
                    PreferredModelVariantAlias: testCase.VariantPin);

                try
                {
                    StageRuntimePlan plan = await planner.PlanAsync(request).ConfigureAwait(false);
                    plans.Add(ProjectPlan(testCase, plan));
                }
                catch (Exception exception)
                {
                    plans.Add(new GoldenPlan
                    {
                        Id = testCase.Id,
                        Stage = testCase.Stage,
                        ErrorType = exception.GetType().Name,
                        ErrorMessage = Clean(exception.Message, tempRoot),
                    });
                }
            }

            return CanonicalJson(new GoldenPlanDocument { Plans = plans });
        }
        finally
        {
            TryDeleteDirectory(tempRoot);
        }
    }

    internal static async Task<string> CaptureTranslationRoutesAsync(string repoRoot)
    {
        using var environment = new ClearedEnvironment();
        BundledModelManifestRegistry registry = LoadRegistryCore(repoRoot);
        string[] modelIds =
        [
            "onnx-community/opus-mt-en-es",
            "onnx-community/opus-mt-en-fr",
            "google/madlad400-3b-mt",
            "microsoft/Phi-4-mini-instruct-onnx",
        ];
        BundledModelManifestEntry[] entries = modelIds.Select(modelId =>
            registry.Entries.Single(entry => entry.ModelId == modelId)).ToArray();
        string tempRoot = Path.Join(Path.GetTempPath(), $"trackdub-translation-golden-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempRoot);
        try
        {
            var records = new List<LocalModelCacheRecord>();
            for (int index = 0; index < entries.Length; index++)
            {
                GoldenModel model = CreateModel(entries[index], index);
                string root = Path.Join(tempRoot, model.CacheRoot.Replace('/', Path.DirectorySeparatorChar));
                foreach (string file in model.Files)
                {
                    WritePlaceholder(root, file);
                }

                records.Add(new LocalModelCacheRecord(
                    model.ModelId, root, model.Revision, model.Sha256, FixedTimestamp));
            }

            var router = new TranslationLanguageRouter(registry, new global::Trackdub.TestDoubles.InMemoryModelCacheInventory(records));
            var pivotRouter = new TranslationLanguageRouter(
                registry,
                new global::Trackdub.TestDoubles.InMemoryModelCacheInventory(records.Where(record =>
                    record.ModelId is "google/madlad400-3b-mt" or "microsoft/Phi-4-mini-instruct-onnx").ToArray()));
            var emptyRouter = new TranslationLanguageRouter(
                registry,
                new global::Trackdub.TestDoubles.InMemoryModelCacheInventory([]));
            var routes = new List<object>();
            await AddRouteAsync(routes, router, "en", "es", null, tempRoot).ConfigureAwait(false);
            await AddRouteAsync(routes, router, "en", "fr", null, tempRoot).ConfigureAwait(false);
            await AddRouteAsync(routes, router, "en", "es", "madlad400-mt", tempRoot).ConfigureAwait(false);
            await AddRouteAsync(routes, pivotRouter, "en", "de", null, tempRoot).ConfigureAwait(false);
            await AddRouteAsync(routes, router, "auto", "es", null, tempRoot).ConfigureAwait(false);
            await AddRouteAsync(routes, router, "en", "zz", null, tempRoot).ConfigureAwait(false);
            await AddRouteAsync(routes, emptyRouter, "en", "es", null, tempRoot).ConfigureAwait(false);

            var targetOptions = new List<object>();
            foreach (string source in new[] { "en", "auto" })
            {
                IReadOnlyList<TranslationTargetLanguageOption> options = await router
                    .GetSupportedTargetLanguagesAsync(source, CancellationToken.None)
                    .ConfigureAwait(false);
                targetOptions.AddRange(options.Select(option => (object)new
                {
                    SourceLanguage = source,
                    option.LanguageCode,
                    option.DisplayName,
                    option.RoutingKind,
                    option.IsAvailable,
                    option.IsSelectable,
                    PreparationStatus = option.Status,
                    Detail = Clean(option.Detail, tempRoot),
                }));
            }

            return CanonicalJson(new
            {
                SchemaVersion,
                Routes = routes,
                TargetOptions = targetOptions,
            });
        }
        finally
        {
            TryDeleteDirectory(tempRoot);
        }
    }

    internal static async Task<string> CaptureTextRefinementAsync()
    {
        var qwen = new FakeRefinementEngine("qwen-instruct");
        var gemini = new FakeRefinementEngine("gemini-cloud");
        var router = new RoutedTextRefinementEngine([qwen, gemini]);
        var cases = new List<object>();
        foreach (string? alias in new string?[] { null, "qwen-polisher", "gemini-cloud", "gemini-2.5", "unknown" })
        {
            int geminiCallsBefore = gemini.CallCount;
            var request = new TextRefinementRequest(
                [new TextRefinementInputSegment(0, 0, 1, "hello world")],
                PreferredModelAlias: alias);
            IReadOnlyList<RefinedTextSegment> result = await router.RefineAsync(request, CancellationToken.None).ConfigureAwait(false);
            string selectedEngine = gemini.CallCount > geminiCallsBefore ? "gemini-cloud" : "qwen-instruct";
            cases.Add(new
            {
                PreferredModelAlias = alias,
                SelectedEngine = selectedEngine,
                QwenCallCount = qwen.CallCount,
                GeminiCallCount = gemini.CallCount,
                Segments = result.Select(segment => new
                {
                    segment.Index,
                    segment.OriginalText,
                    segment.RefinedText,
                    segment.DisplayedText,
                    segment.Accepted,
                    GuardStatus = segment.GuardStatus,
                    segment.AppliedCorrections,
                }).ToArray(),
            });
        }

        string? emptyError = null;
        try
        {
            _ = await new RoutedTextRefinementEngine([]).RefineAsync(
                new TextRefinementRequest([new TextRefinementInputSegment(0, 0, 1, "hello")]),
                CancellationToken.None).ConfigureAwait(false);
        }
        catch (Exception exception)
        {
            emptyError = $"{exception.GetType().Name}: {exception.Message}";
        }

        return CanonicalJson(new
        {
            SchemaVersion,
            Cases = cases,
            EmptyAdaptersError = emptyError,
        });
    }

    internal static string CaptureSmokeVerdictKeys()
    {
        SmokeVerdictKey[] keys =
        [
            new(ValidSha256, ExecutionProviderKind.Cpu, NvidiaGpuArchitectureBucket.Unknown, null, null),
            new(ValidSha256, ExecutionProviderKind.DirectMl, NvidiaGpuArchitectureBucket.Ada, "565.90", null, "1.23.0"),
            new(ValidSha256, ExecutionProviderKind.TensorRTRtx, NvidiaGpuArchitectureBucket.Blackwell, "580.00", "1.6.1", "1.23.0"),
        ];
        return CanonicalJson(new
        {
            SchemaVersion,
            Keys = keys.Select(key => new
            {
                Stable = key.ToStableString(),
                key.EntryId,
                key.EnvironmentFingerprint,
            }).ToArray(),
        });
    }

    internal static async Task<string> CaptureWorkerHandshakeAsync()
    {
        var hello = new WorkerHelloResult(
            InferenceWorkerProtocol.Version,
            InferenceWorkerProtocol.BuildStamp,
            "1.23.0",
            CudaAvailable: false,
            CudaDetail: "golden");
        var message = new WorkerMessage(1, InferenceWorkerProtocol.Hello, InferenceWorkerProtocol.ToPayload(hello));
        using var stream = new MemoryStream();
        await InferenceWorkerProtocol.WriteAsync(stream, message, CancellationToken.None).ConfigureAwait(false);
        byte[] frame = stream.ToArray();
        stream.Position = 0;
        WorkerMessage? read = await InferenceWorkerProtocol.ReadAsync(stream, CancellationToken.None).ConfigureAwait(false);
        WorkerHelloResult? roundTripped = read is null ? null : InferenceWorkerProtocol.FromPayload<WorkerHelloResult>(read.Payload);
        return CanonicalJson(new
        {
            SchemaVersion,
            ProtocolVersion = InferenceWorkerProtocol.Version,
            BuildStamp = InferenceWorkerProtocol.BuildStamp,
            FrameLength = frame.Length,
            FrameSha256 = Convert.ToHexString(SHA256.HashData(frame)).ToLowerInvariant(),
            RoundTrip = roundTripped is null ? null : (object)new
            {
                roundTripped.ProtocolVersion,
                roundTripped.BuildStamp,
                roundTripped.OnnxRuntimeVersion,
                roundTripped.CudaAvailable,
                roundTripped.CudaDetail,
            },
        });
    }

    internal static string CapturePublicApi()
    {
        Assembly[] assemblies = [typeof(SmokeVerdictKey).Assembly, typeof(RuntimeStage).Assembly];
        var lines = new List<string>();
        foreach (Assembly assembly in assemblies)
        {
            foreach (Type type in assembly.GetExportedTypes().OrderBy(type => type.FullName, StringComparer.Ordinal))
            {
                string[] methods = type
                    .GetMethods(BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly)
                    .Select(method => $"{method.ReturnType.Name} {method.Name}({string.Join(", ", method.GetParameters().Select(parameter => parameter.ParameterType.Name))})")
                    .OrderBy(method => method, StringComparer.Ordinal)
                    .ToArray();
                lines.Add($"{type.FullName}: {string.Join("; ", methods)}");
            }
        }

        return string.Join("\n", lines.OrderBy(line => line, StringComparer.Ordinal)) + "\n";
    }

    internal static string ComputeSha256(string path) =>
        Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path))).ToLowerInvariant();

    private static BundledModelManifestRegistry LoadRegistryCore(string repoRoot) =>
        BundledModelManifestRegistry.Load(Path.Join(repoRoot, ManifestRelativePath));

    private static BundledModelManifestEntry[] SelectEntries(BundledModelManifestRegistry registry)
    {
        HashSet<string> supportedTasks = new(StringComparer.OrdinalIgnoreCase)
        {
            "vad", "asr", "translation", "tts", "diarization", "separation",
            "speech-enhancement", "forced-alignment", "text-refinement", "overlap-rescue", "lip-synthesis",
        };
        return registry.Entries
            .Where(entry => supportedTasks.Contains(entry.Task))
            .GroupBy(entry => entry.EngineFamily, StringComparer.OrdinalIgnoreCase)
            .Select(group => group.OrderBy(entry => entry.ModelId, StringComparer.Ordinal).First())
            .Concat(registry.Entries.Where(entry =>
                entry.EngineFamily.Equals("phi-genai", StringComparison.OrdinalIgnoreCase) ||
                entry.Task.Equals("forced-alignment", StringComparison.OrdinalIgnoreCase)))
            .GroupBy(entry => entry.ModelId, StringComparer.OrdinalIgnoreCase)
            .Select(group => group.First())
            .OrderBy(entry => entry.ModelId, StringComparer.Ordinal)
            .ToArray();
    }

    private static GoldenModel CreateModel(BundledModelManifestEntry entry, int index) => new()
    {
        ModelId = entry.ModelId,
        Stage = StageForTask(entry.Task),
        EngineFamily = entry.EngineFamily,
        Aliases = entry.Aliases.ToList(),
        VariantPins = VariantPins(entry).ToList(),
        Revision = entry.Revision,
        Sha256 = entry.Sha256,
        CacheRoot = $"cache/model-{index + 1:D4}",
        Files = ModelFiles(entry).ToList(),
    };

    private static RuntimeStage StageForTask(string task) => task switch
    {
        "vad" => RuntimeStage.Vad,
        "asr" => RuntimeStage.Asr,
        "translation" => RuntimeStage.Translation,
        "tts" => RuntimeStage.Tts,
        "diarization" => RuntimeStage.Diarization,
        "separation" => RuntimeStage.Separation,
        "speech-enhancement" => RuntimeStage.SpeechEnhancement,
        "forced-alignment" => RuntimeStage.LipSync,
        "text-refinement" => RuntimeStage.TextRefinement,
        "overlap-rescue" => RuntimeStage.OverlapRescue,
        "lip-synthesis" => RuntimeStage.LipSynthesis,
        _ => throw new InvalidOperationException($"Unsupported golden model task '{task}'."),
    };

    private static string[] VariantPins(BundledModelManifestEntry entry)
    {
        string[] priority = ["gpu-int4", "cpu-int4", "default", "trt-fp16", "int4-kv", "fp16", "int8", "windows-rtx", "performance", "mxfp8"];
        return priority
            .Where(alias => entry.Variants.Any(variant => variant.Alias.Equals(alias, StringComparison.OrdinalIgnoreCase)))
            .Take(2)
            .ToArray();
    }

    private static IEnumerable<string> ModelFiles(BundledModelManifestEntry entry)
    {
        var files = new SortedSet<string>(StringComparer.Ordinal);
        foreach (string file in entry.DownloadFiles)
        {
            files.Add(NormalizeRelative(file));
        }

        foreach (BundledModelManifestVariant variant in entry.Variants)
        {
            foreach (string file in variant.DownloadFiles)
            {
                files.Add(NormalizeRelative(file));
            }

            files.Add(RelativeToRoot(entry.RootDirectory, variant.EntryPath));
        }

        if (entry.Variants.Count == 0)
        {
            files.Add(RelativeToRoot(entry.RootDirectory, entry.DefaultBenchmarkEntryPath));
        }

        return files;
    }

    private static string RelativeToRoot(string root, string entryPath)
    {
        string relative = Path.GetRelativePath(root, entryPath).Replace('\\', '/');
        return NormalizeRelative(relative);
    }

    private static string NormalizeRelative(string path)
    {
        if (Path.IsPathRooted(path))
        {
            throw new InvalidOperationException($"Golden model file path must be relative: '{path}'.");
        }

        string normalized = path.Replace('\\', '/');
        while (normalized.StartsWith("./", StringComparison.Ordinal))
        {
            normalized = normalized[2..];
        }

        if (normalized.Length == 0 || normalized.StartsWith('/') ||
            normalized.Split('/').Any(segment => segment == ".."))
        {
            throw new InvalidOperationException($"Golden model file path escapes its cache root: '{path}'.");
        }

        return normalized;
    }

    private static IEnumerable<(string OperatingSystem, string Architecture, long DedicatedVramMb, long TotalRamMb)> HardwareProfiles()
    {
        yield return ("windows", "x64", 12_227, 32_768);
        yield return ("macos", "arm64", 0, 16_384);
    }

    private static bool IsSupportedCacheScenario(string scenario) =>
        scenario is "cached" or "not-cached" or "cached-cpu-only" or "partial-gpu-missing";

    private static GoldenScenario[] MainScenarios() =>
    [
        new GoldenScenario("cached", "all"),
        new GoldenScenario("not-cached", "all"),
    ];

    private static GoldenPlan ProjectPlan(GoldenCase testCase, StageRuntimePlan plan) => new()
    {
        Id = testCase.Id,
        Stage = plan.Stage,
        Status = plan.Status,
        ModelId = plan.ModelId,
        ModelAlias = plan.ModelAlias,
        EngineFamily = plan.EngineFamily,
        ModelTier = plan.ModelTier,
        Variant = plan.Variant,
        ExecutionProvider = plan.ExecutionProvider,
        HasExplicitProviderPreference = plan.HasExplicitProviderPreference,
        RequirePreferredExecutionProvider = plan.RequirePreferredExecutionProvider,
        ModelIntegrityStatus = plan.ModelIntegrityStatus,
        FallbackCode = plan.Fallback?.Code,
        WarningCodes = plan.Warnings.Select(warning => warning.Code).ToList(),
        DeviceIndex = plan.DeviceIndex,
        PlannedDeviceKind = plan.PlannedDeviceKind,
    };

    private static async Task AddRouteAsync(
        List<object> routes,
        TranslationLanguageRouter router,
        string source,
        string target,
        string? preferredAlias,
        string tempRoot)
    {
        try
        {
            TranslationRouteSelection route = await router.ResolveRouteAsync(
                source, target, CancellationToken.None, preferredAlias).ConfigureAwait(false);
            routes.Add(new
            {
                SourceLanguage = source,
                TargetLanguage = target,
                PreferredModelAlias = preferredAlias,
                route.RoutingKind,
                route.IsAvailable,
                route.IsSelectable,
                PreparationStatus = route.Status,
                route.ProviderName,
                RouteDetail = Clean(route.RouteDetail, tempRoot),
                route.ModelId,
                ResolvedModelAlias = route.PreferredModelAlias,
                ResolvedModelEntryPath = route.ResolvedModelEntryPath is null ? null : "<cache>",
                route.EngineFamily,
                UnavailableReason = Clean(route.UnavailableReason, tempRoot),
                ModelProvenance = ProjectProvenance(route.ModelProvenance),
            });
        }
        catch (Exception exception)
        {
            routes.Add(new
            {
                SourceLanguage = source,
                TargetLanguage = target,
                PreferredModelAlias = preferredAlias,
                ErrorType = exception.GetType().Name,
                ErrorMessage = Clean(exception.Message, tempRoot),
            });
        }
    }

    private static object? ProjectProvenance(TranslationModelProvenance? provenance) => provenance is null
        ? null
        : (object)new
        {
            provenance.Repository,
            provenance.Revision,
            provenance.Sha256,
            FileHashes = provenance.FileHashes
                .OrderBy(pair => pair.Key, StringComparer.Ordinal)
                .ToDictionary(pair => pair.Key, pair => pair.Value, StringComparer.Ordinal),
            provenance.TargetPrefix,
            provenance.CatalogPolicyVersion,
        };

    internal static bool IsIgnoredFixtureFile(string path)
    {
        string name = Path.GetFileName(path);
        return name.Equals(".DS_Store", StringComparison.OrdinalIgnoreCase)
            || name.Equals("Thumbs.db", StringComparison.OrdinalIgnoreCase)
            || name.Equals("desktop.ini", StringComparison.OrdinalIgnoreCase)
            || name.EndsWith('~')
            || name.StartsWith(".~", StringComparison.Ordinal);
    }

    internal static string NormalizeArtifactPaths(string value, string repoRoot, string? testReportRoot)
    {
        const string boundary = @"(?<![A-Za-z0-9:\/\\<>])";
        string normalized = value.Replace("\r\n", "\n", StringComparison.Ordinal);
        var roots = new List<(string Root, string Replacement)>
        {
            (repoRoot, "<repo>"),
            (Path.GetTempPath(), "<temp>"),
            (Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "<userprofile>"),
            (Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "<localappdata>"),
            (Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData), "<appdata>"),
        };
        if (!string.IsNullOrWhiteSpace(testReportRoot))
        {
            roots.Add((testReportRoot, "<repo>"));
        }

        foreach ((string root, string replacement) in roots
                     .Where(item => !string.IsNullOrWhiteSpace(item.Root))
                     .OrderByDescending(item => item.Root.Length))
        {
            normalized = ReplacePathRoot(normalized, root, replacement);
        }

        normalized = ReplacePathRegex(normalized, boundary + @"[A-Z]:[\/\\]+", "<path>/");
        normalized = ReplacePathRegex(normalized, boundary + @"\\\\[\w.-]+[\/\\]+", "<unc>/");
        normalized = ReplacePathRegex(normalized, boundary + @"\\\\\\\\[\w.-]+[\/\\]+", "<unc>/");
        normalized = ReplacePathRegex(normalized, boundary + @"/(?:home|Users)/[\w .-]+[\/\\]*", "<userprofile>/");
        normalized = ReplacePathRegex(normalized, boundary + @"/(?:tmp|var/tmp|private/tmp|var/folders)[\/\\]+", "<temp>/");
        normalized = ReplacePathRegex(normalized, boundary + @"/(?:root|Volumes|private|var|opt|usr|bin|etc)[\/\\]+", "<path>/");
        normalized = ReplacePathRegex(normalized, @"<path>/Users[\/\\]+[\w .-]+[\/\\]*", "<userprofile>/");
        normalized = ReplacePathRegex(normalized, @"<path>/Temp[\/\\]+", "<temp>/");
        normalized = ReplacePathRegex(normalized, @"<userprofile>/AppData[\/\\]+(?:Local|Roaming)[\/\\]*", "<appdata>/");
        normalized = ReplacePathRegex(
            normalized,
            @"trackdub-(planning-golden|translation-golden)-[0-9a-fA-F]{32}",
            "trackdub-<workspace>");
        return ReplacePathRegex(normalized, @"(TrackdubTests[\/\\]+)[0-9a-fA-F]{32}", "$1<run>");
    }

    private static string ReplacePathRegex(string value, string pattern, string replacement) =>
        Regex.Replace(value, pattern, replacement, RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

    private static string ReplacePathRoot(string value, string root, string replacement)
    {
        root = Path.TrimEndingDirectorySeparator(root);
        if (root.Length == 0)
        {
            return value;
        }

        string[] variants = [root, root.Replace('\\', '/')];
        if (root.Length > 1 && root[1] == ':')
        {
            variants = [.. variants, root.Replace('/', '\\')];
        }

        foreach (string variant in variants.Distinct(StringComparer.OrdinalIgnoreCase))
        {
            string[] forms =
            [
                variant,
                variant.Replace("\\", "\\\\"),
                variant.Replace("/", "\\/"),
            ];
            foreach (string form in forms.Distinct(StringComparer.OrdinalIgnoreCase))
            {
                foreach (string separator in new[] { "\\\\", "\\/", "//", "\\", "/" })
                {
                    value = value.Replace(form + separator, replacement + "/", StringComparison.OrdinalIgnoreCase);
                }

                value = value.Replace(form, replacement, StringComparison.OrdinalIgnoreCase);
            }
        }

        return value;
    }

    private static string? Clean(string? value, string tempRoot)
    {
        if (value is null)
        {
            return null;
        }

        string cleaned = value
            .Replace(tempRoot, "<temp>", StringComparison.OrdinalIgnoreCase)
            .Replace(Path.GetTempPath(), "<temp>", StringComparison.OrdinalIgnoreCase)
            .Replace("\\", "/", StringComparison.Ordinal);
        return Regex.Replace(cleaned, @"trackdub-(planning-golden|translation-golden)-[0-9a-fA-F]{32}", "trackdub-<workspace>");
    }

    private static bool IsGpuFile(string path) =>
        path.StartsWith("gpu/", StringComparison.OrdinalIgnoreCase) || path.Contains("/gpu/", StringComparison.OrdinalIgnoreCase);

    private static void WritePlaceholder(string root, string relativePath)
    {
        string normalizedRelativePath = NormalizeRelative(relativePath);
        string filePath = Path.Join(root, normalizedRelativePath.Replace('/', Path.DirectorySeparatorChar));
        string? directory = Path.GetDirectoryName(filePath);
        if (!string.IsNullOrWhiteSpace(directory))
        {
            Directory.CreateDirectory(directory);
        }

        File.WriteAllText(filePath, "golden-placeholder", new UTF8Encoding(false));
    }

    private static void TryDeleteDirectory(string path)
    {
        try
        {
            if (Directory.Exists(path))
            {
                Directory.Delete(path, recursive: true);
            }
        }
        catch (IOException)
        {
        }
        catch (UnauthorizedAccessException)
        {
        }
    }

    private sealed class ClearedEnvironment : IDisposable
    {
        private readonly string? scheduler = Environment.GetEnvironmentVariable("TRACKDUB_HARDWARE_SCHEDULER");
        private readonly string? manifest = Environment.GetEnvironmentVariable("BUNDLED_MANIFEST_PATH");

        internal ClearedEnvironment()
        {
            Environment.SetEnvironmentVariable("TRACKDUB_HARDWARE_SCHEDULER", null);
            Environment.SetEnvironmentVariable("BUNDLED_MANIFEST_PATH", null);
        }

        public void Dispose()
        {
            Environment.SetEnvironmentVariable("TRACKDUB_HARDWARE_SCHEDULER", scheduler);
            Environment.SetEnvironmentVariable("BUNDLED_MANIFEST_PATH", manifest);
        }
    }

    private sealed class FakeRefinementEngine(string engineFamily) : ITextRefinementEngine
    {
        public string EngineFamily => engineFamily;

        public int CallCount { get; private set; }

        public Task<IReadOnlyList<RefinedTextSegment>> RefineAsync(
            TextRefinementRequest request,
            CancellationToken cancellationToken)
        {
            CallCount++;
            IReadOnlyList<RefinedTextSegment> result = request.Segments.Select(segment => new RefinedTextSegment(
                segment.Index,
                segment.StartSeconds,
                segment.EndSeconds,
                segment.Text,
                $"{engineFamily}:{segment.Text}",
                $"{engineFamily}:{segment.Text}",
                Accepted: true,
                TextRefinementGuardStatus.Accepted,
                [TextRefinementCorrectionCodes.ModelPolishApplied])).ToArray();
            return Task.FromResult(result);
        }
    }
}

internal sealed record GoldenScenario(string Name, string Availability);

internal sealed class GoldenCaseSet
{
    public int SchemaVersion { get; init; }
    public List<GoldenModel> Models { get; init; } = [];
    public List<GoldenCase> Cases { get; init; } = [];
}

internal sealed class GoldenModel
{
    public required string ModelId { get; init; }
    public required RuntimeStage Stage { get; init; }
    public required string EngineFamily { get; init; }
    public List<string> Aliases { get; init; } = [];
    public List<string> VariantPins { get; init; } = [];
    public required string Revision { get; init; }
    public required string Sha256 { get; init; }
    public required string CacheRoot { get; init; }
    public List<string> Files { get; init; } = [];
}

internal sealed record GoldenCase
{
    public string Id { get; init; } = string.Empty;
    public required string ModelId { get; init; }
    public required string? ModelAlias { get; init; }
    public required RuntimeStage Stage { get; init; }
    public ExecutionProviderKind? ProviderPin { get; init; }
    public string? VariantPin { get; init; }
    public required string OperatingSystem { get; init; }
    public required string Architecture { get; init; }
    public required string CacheScenario { get; init; }
    public required string ProviderAvailability { get; init; }
    public long DedicatedVramMb { get; init; }
    public long TotalRamMb { get; init; }
}

internal sealed class GoldenPlanDocument
{
    public int SchemaVersion { get; init; } = PlanningGoldenHarness.SchemaVersion;
    public List<GoldenPlan> Plans { get; init; } = [];
}

internal sealed record GoldenPlan
{
    public required string Id { get; init; }
    public required RuntimeStage Stage { get; init; }
    public StageRuntimePlanStatus? Status { get; init; }
    public string? ModelId { get; init; }
    public string? ModelAlias { get; init; }
    public string? EngineFamily { get; init; }
    public string? ModelTier { get; init; }
    public string? Variant { get; init; }
    public ExecutionProviderKind? ExecutionProvider { get; init; }
    public bool HasExplicitProviderPreference { get; init; }
    public bool RequirePreferredExecutionProvider { get; init; }
    public RuntimeModelIntegrityStatus? ModelIntegrityStatus { get; init; }
    public RuntimePlanFallbackCode? FallbackCode { get; init; }
    public List<RuntimePlanWarningCode> WarningCodes { get; init; } = [];
    public int? DeviceIndex { get; init; }
    public DeviceKind? PlannedDeviceKind { get; init; }
    public string? ErrorType { get; init; }
    public string? ErrorMessage { get; init; }
}
