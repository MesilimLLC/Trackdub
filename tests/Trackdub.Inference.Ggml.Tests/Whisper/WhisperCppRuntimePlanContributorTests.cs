using Trackdub.Contracts;
using Trackdub.Domain;
using Trackdub.Inference.Ggml.Runtime;
using Trackdub.Inference.Ggml.Whisper;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Ggml.Tests.Whisper;

public sealed class WhisperCppRuntimePlanContributorTests : IDisposable
{
    private readonly string directory = Path.Join(Path.GetTempPath(), $"whispercpp-plan-{Guid.NewGuid():N}");

    public WhisperCppRuntimePlanContributorTests()
    {
        Directory.CreateDirectory(directory);
    }

    public void Dispose() => Directory.Delete(directory, recursive: true);

    private sealed class FakePlanner(StageRuntimePlan plan) : IRuntimePlanner
    {
        public int Calls { get; private set; }
        public StageRuntimePlanningRequest? LastRequest { get; private set; }

        public Task<StageRuntimePlan> PlanAsync(StageRuntimePlanningRequest request, CancellationToken cancellationToken = default)
        {
            Calls++;
            LastRequest = request;
            return Task.FromResult(plan with { Stage = request.Stage });
        }

        public void InvalidatePlanCache()
        {
        }
    }

    private sealed class FakeProbe(bool available, string detail = "ready", string? version = "1.9.6") : IWhisperCppVulkanReadinessProbe
    {
        public int ProbeCalls { get; private set; }

        public ExecutionProviderAvailability Probe()
        {
            ProbeCalls++;
            return new ExecutionProviderAvailability(
                ExecutionProviderKind.Vulkan,
                available,
                detail,
                [WhisperCppAudioTranscriptionEngine.EngineFamilyName]);
        }

        public string? TryReadInstalledVersion() => version;
    }

    private sealed class InMemoryVerdictStore : ISmokeVerdictStore
    {
        private readonly HashSet<string> keys = new(StringComparer.Ordinal);

        public bool IsVerified(SmokeVerdictKey key) => keys.Contains(key.ToStableString());

        public void RecordVerified(SmokeVerdictKey key) => keys.Add(key.ToStableString());

        public void Clear() => keys.Clear();
    }

    private sealed class StaticHardwareProfileProvider(HardwareProfile profile) : IHardwareProfileProvider
    {
        public Task<HardwareProfile> GetCurrentAsync(CancellationToken cancellationToken = default) =>
            Task.FromResult(profile);
    }

    private sealed class StaticDiscovery(IReadOnlyList<ExecutionProviderAvailability> availabilities) : IExecutionProviderDiscovery
    {
        public Task<IReadOnlyList<ExecutionProviderAvailability>> DiscoverAsync(
            HardwareProfile hardwareProfile,
            CancellationToken cancellationToken = default) =>
            Task.FromResult(availabilities);
    }

    private sealed class PassingSmokeTester : IExecutionProviderSmokeTester
    {
        public Task<ExecutionProviderSmokeTestResult> SmokeTestAsync(
            ExecutionProviderSmokeTestRequest request,
            CancellationToken cancellationToken = default) =>
            Task.FromResult(new ExecutionProviderSmokeTestResult(false, "smoke should be skipped"));
    }

    private sealed class StaticInventory(IReadOnlyList<LocalModelCacheRecord> records) : IModelCacheInventory
    {
        public Task<IReadOnlyList<LocalModelCacheRecord>> LoadAsync(CancellationToken cancellationToken = default) =>
            Task.FromResult(records);
    }

    private BundledModelManifestRegistry CreateRegistry()
    {
        string manifestPath = Path.Join(directory, "test.manifest.json");
        File.WriteAllText(manifestPath, """
            {
              "models": [
                {
                  "model_id": "test/whisper-cpp-small",
                  "task": "asr",
                  "engine_family": "whisper-cpp",
                  "capabilities": ["asr", "language-detection"],
                  "language_coverage": {"source_languages": ["auto"]},
                  "tier": "balanced",
                  "license": "MIT",
                  "commercial_allowed": true,
                  "redistribution_allowed": true,
                  "requires_attribution": false,
                  "requires_user_consent": false,
                  "voice_cloning": false,
                  "commercial_use_verified": true,
                  "source_url": "https://example.invalid/model",
                  "revision": "main",
                  "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                  "aliases": ["whisper-cpp"],
                  "root_path": "model",
                  "benchmark_entry": "ggml.bin",
                  "explicit_selection_only": true,
                  "download_files": ["ggml.bin"]
                }
              ]
            }
            """);
        return BundledModelManifestRegistry.Load(manifestPath);
    }

    private static StageRuntimePlan RunnableInnerPlan(string engineFamily = "whisper-cpp") =>
        new()
        {
            Stage = RuntimeStage.Asr,
            Status = StageRuntimePlanStatus.Ready,
            ModelId = "test/whisper-cpp-small",
            ModelAlias = "whisper-cpp",
            EngineFamily = engineFamily,
            ExecutionProvider = ExecutionProviderKind.Vulkan,
            ModelRevisionHash = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        };

    private static StageRuntimePlanningRequest ExplicitRequest() =>
        new(RuntimeStage.Asr, PreferredModelAlias: "whisper-cpp");

    [Fact]
    public async Task TryPlanAsync_AutomaticAsrRequest_IsNotClaimed()
    {
        FakePlanner inner = new(RunnableInnerPlan());
        WhisperCppRuntimePlanContributor contributor = new(
            inner,
            CreateRegistry(),
            new FakeProbe(true));

        StageRuntimePlan? result = await contributor.TryPlanAsync(
            new StageRuntimePlanningRequest(RuntimeStage.Asr),
            CancellationToken.None);

        Assert.Null(result);
        Assert.Equal(0, inner.Calls);
    }

    [Fact]
    public async Task TryPlanAsync_ExplicitAlias_IsTerminalAndStampedAsGgmlSelectedDeviceEvidence()
    {
        FakePlanner inner = new(RunnableInnerPlan());
        FakeProbe probe = new(true);
        WhisperCppRuntimePlanContributor contributor = new(inner, CreateRegistry(), probe);

        StageRuntimePlan result = (await contributor.TryPlanAsync(ExplicitRequest(), CancellationToken.None))!;

        Assert.NotNull(result);
        Assert.Equal(RuntimeBackendIds.Ggml, result.BackendId);
        Assert.Equal("1.9.6", result.BackendVersion);
        Assert.Equal(RuntimeAccelerationKind.Gpu, result.RequestedAcceleration);
        Assert.Equal(RuntimeAccelerationKind.Gpu, result.PlannedAcceleration);
        Assert.Null(result.VerifiedAcceleration);
        Assert.Equal(RuntimeExecutionVerificationLevels.SelectedProviderOnly, result.ExecutionVerificationLevel);
        Assert.True(inner.LastRequest!.RequirePreferredModelAlias);
    }

    [Fact]
    public async Task TryPlanAsync_MissingNativeRuntime_BlocksWithoutDelegatingOrFallingBack()
    {
        FakePlanner inner = new(RunnableInnerPlan());
        FakeProbe probe = new(false, "whisper.dll is not installed");
        WhisperCppRuntimePlanContributor contributor = new(inner, CreateRegistry(), probe);

        StageRuntimePlan result = (await contributor.TryPlanAsync(ExplicitRequest(), CancellationToken.None))!;

        Assert.NotNull(result);
        Assert.Equal(StageRuntimePlanStatus.Blocked, result.Status);
        Assert.Equal(RuntimeBackendIds.Ggml, result.BackendId);
        Assert.Equal(RuntimePlanFallbackCode.ProviderUnavailable, result.Fallback!.Code);
        Assert.Equal("test/whisper-cpp-small", result.ModelId);
        Assert.Equal("whisper-cpp", result.ModelAlias);
        Assert.Equal(WhisperCppAudioTranscriptionEngine.EngineFamilyName, result.EngineFamily);
        Assert.Equal(ExecutionProviderKind.Vulkan, result.ExecutionProvider);
        Assert.Contains("not installed", result.Fallback.Detail, StringComparison.OrdinalIgnoreCase);
        Assert.Equal(0, inner.Calls);
    }

    [Fact]
    public async Task TryPlanAsync_HardNonVulkanPin_BlocksWithoutDelegating()
    {
        FakePlanner inner = new(RunnableInnerPlan());
        WhisperCppRuntimePlanContributor contributor = new(inner, CreateRegistry(), new FakeProbe(true));

        StageRuntimePlan result = (await contributor.TryPlanAsync(
            ExplicitRequest() with
            {
                PreferredExecutionProvider = ExecutionProviderKind.Cpu,
                RequirePreferredExecutionProvider = true,
            },
            CancellationToken.None))!;

        Assert.NotNull(result);
        Assert.Equal(StageRuntimePlanStatus.Blocked, result.Status);
        Assert.Equal(0, inner.Calls);
    }

    [Fact]
    public async Task TryPlanAsync_InnerPlanForAnotherFamily_DoesNotSubstituteIt()
    {
        FakePlanner inner = new(RunnableInnerPlan("whisper-onnx"));
        WhisperCppRuntimePlanContributor contributor = new(inner, CreateRegistry(), new FakeProbe(true));

        StageRuntimePlan result = (await contributor.TryPlanAsync(ExplicitRequest(), CancellationToken.None))!;

        Assert.NotNull(result);
        Assert.Equal(StageRuntimePlanStatus.Blocked, result.Status);
        Assert.Equal(RuntimeBackendIds.Ggml, result.BackendId);
        Assert.Contains("will not substitute", result.Fallback!.Detail, StringComparison.OrdinalIgnoreCase);
    }

    [Fact]
    public async Task TryPlanAsync_RealManifestPlanner_SelectsTheExplicitWhisperCppVulkanEntry()
    {
        const string sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        string modelRoot = Path.Join(directory, "model");
        Directory.CreateDirectory(modelRoot);
        await File.WriteAllBytesAsync(Path.Join(modelRoot, "ggml.bin"), [1, 2, 3], CancellationToken.None);
        BundledModelManifestRegistry manifest = CreateRegistry();
        HardwareProfile hardware = new("windows", "x64", true);
        var policyRegistry = new RuntimePolicyRegistry(
            [Trackdub.Inference.Ggml.Runtime.GgmlRuntimeProviderPolicyContributor.Instance],
            [Trackdub.Inference.Ggml.Runtime.GgmlEngineFamilyPolicyContributor.Instance]);
        var manifestPlanner = new RuntimePlanner(
            manifest,
            new StaticHardwareProfileProvider(hardware),
            new StaticDiscovery([
                new ExecutionProviderAvailability(
                    ExecutionProviderKind.Vulkan,
                    true,
                    "whisper.cpp ready",
                    [WhisperCppAudioTranscriptionEngine.EngineFamilyName]),
                new ExecutionProviderAvailability(ExecutionProviderKind.Cpu, true),
            ]),
            new PassingSmokeTester(),
            new StaticInventory([
                new LocalModelCacheRecord("test/whisper-cpp-small", modelRoot, "main", sha, DateTimeOffset.UtcNow),
            ]),
            policyRegistry: policyRegistry);
        WhisperCppRuntimePlanContributor contributor = new(
            manifestPlanner,
            manifest,
            new FakeProbe(true));

        StageRuntimePlan result = (await contributor.TryPlanAsync(
            ExplicitRequest() with { SkipProviderSmokeTest = true },
            CancellationToken.None))!;

        Assert.NotNull(result);
        Assert.True(result.Status == StageRuntimePlanStatus.Ready, $"Status={result.Status}; Fallback={result.Fallback?.Code}: {result.Fallback?.Detail}; Warnings={string.Join("|", result.Warnings.Select(w => w.Code + ":" + w.Detail))}");
        Assert.Equal("test/whisper-cpp-small", result.ModelId);
        Assert.Equal(WhisperCppAudioTranscriptionEngine.EngineFamilyName, result.EngineFamily);
        Assert.Equal(ExecutionProviderKind.Vulkan, result.ExecutionProvider);
        Assert.Equal(RuntimeBackendIds.Ggml, result.BackendId);
        Assert.Equal(Path.Join(modelRoot, "ggml.bin"), result.ModelEntryPath);
    }

    [Fact]
    public async Task CompositePlanner_AutomaticAsrRequest_DoesNotSelectTheExplicitOnlyWhisperCppEntry()
    {
        BundledModelManifestRegistry manifest = CreateRegistry();
        HardwareProfile hardware = new("windows", "x64", true);
        var policyRegistry = new RuntimePolicyRegistry(
            [Trackdub.Inference.Ggml.Runtime.GgmlRuntimeProviderPolicyContributor.Instance],
            [Trackdub.Inference.Ggml.Runtime.GgmlEngineFamilyPolicyContributor.Instance]);
        var manifestPlanner = new RuntimePlanner(
            manifest,
            new StaticHardwareProfileProvider(hardware),
            new StaticDiscovery([
                new ExecutionProviderAvailability(
                    ExecutionProviderKind.Vulkan,
                    true,
                    "whisper.cpp ready",
                    [WhisperCppAudioTranscriptionEngine.EngineFamilyName]),
                new ExecutionProviderAvailability(ExecutionProviderKind.Cpu, true),
            ]),
            new PassingSmokeTester(),
            new StaticInventory([]),
            policyRegistry: policyRegistry);
        WhisperCppRuntimePlanContributor contributor = new(
            manifestPlanner,
            manifest,
            new FakeProbe(true));
        var composite = new CompositeRuntimePlanner(manifestPlanner, [contributor]);

        StageRuntimePlan result = await composite.PlanAsync(
            new StageRuntimePlanningRequest(RuntimeStage.Asr, SkipProviderSmokeTest: true),
            CancellationToken.None);

        Assert.NotEqual(WhisperCppAudioTranscriptionEngine.EngineFamilyName, result.EngineFamily);
        Assert.NotEqual("test/whisper-cpp-small", result.ModelId);
    }

    [Fact]
    public async Task TryPlanAsync_PreferredEngineFamilyWithoutAlias_DoesNotUnlockExplicitSelection()
    {
        WhisperCppRuntimePlanContributor contributor = new(
            new FakePlanner(RunnableInnerPlan()),
            CreateRegistry(),
            new FakeProbe(true));

        StageRuntimePlan? result = await contributor.TryPlanAsync(
            new StageRuntimePlanningRequest(
                RuntimeStage.Asr,
                PreferredEngineFamily: WhisperCppAudioTranscriptionEngine.EngineFamilyName,
                SkipProviderSmokeTest: true),
            CancellationToken.None);

        Assert.Null(result);
    }

    [Fact]
    public async Task TryPlanAsync_LegacyOnnxShapeVerifiedVerdict_IsNotEvidenceForGgml()
    {
        FakePlanner inner = new(RunnableInnerPlan() with { Status = StageRuntimePlanStatus.Verified });
        InMemoryVerdictStore verdicts = new();
        HardwareProfile hardware = new("windows", "x64", true);
        WhisperCppRuntimePlanContributor contributor = new(
            inner,
            CreateRegistry(),
            new FakeProbe(true),
            verdicts,
            new StaticHardwareProfileProvider(hardware));

        StageRuntimePlan result = (await contributor.TryPlanAsync(ExplicitRequest(), CancellationToken.None))!;

        Assert.NotNull(result);
        Assert.Equal(StageRuntimePlanStatus.Ready, result.Status);
    }

    [Fact]
    public async Task TryPlanAsync_BackendAwareVerifiedVerdict_RestoresVerifiedStatus()
    {
        const string sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        FakePlanner inner = new(RunnableInnerPlan());
        InMemoryVerdictStore verdicts = new();
        HardwareProfile hardware = new(
            "windows", "x64", true,
            NvidiaGpuArchitecture: NvidiaGpuArchitectureBucket.Ada,
            GpuDriverVersion: "555.1");
        verdicts.RecordVerified(Assert.IsType<SmokeVerdictKey>(
            GgmlVulkanSmokeVerdicts.TryCreateKey(sha, hardware, "1.9.6")));
        WhisperCppRuntimePlanContributor contributor = new(
            inner,
            CreateRegistry(),
            new FakeProbe(true),
            verdicts,
            new StaticHardwareProfileProvider(hardware));

        StageRuntimePlan result = (await contributor.TryPlanAsync(ExplicitRequest(), CancellationToken.None))!;

        Assert.NotNull(result);
        Assert.Equal(StageRuntimePlanStatus.Verified, result.Status);
    }

    [Fact]
    public async Task TryPlanAsync_BackendAwareVerifiedVerdictFromAnotherMachineState_IsNotEvidence()
    {
        const string sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        FakePlanner inner = new(RunnableInnerPlan());
        InMemoryVerdictStore verdicts = new();
        HardwareProfile recorded = new(
            "windows", "x64", true,
            NvidiaGpuArchitecture: NvidiaGpuArchitectureBucket.Ada,
            GpuDriverVersion: "555.1");
        verdicts.RecordVerified(Assert.IsType<SmokeVerdictKey>(
            GgmlVulkanSmokeVerdicts.TryCreateKey(sha, recorded, "1.9.6")));
        WhisperCppRuntimePlanContributor contributor = new(
            inner,
            CreateRegistry(),
            new FakeProbe(true),
            verdicts,
            new StaticHardwareProfileProvider(recorded with { GpuDriverVersion = "556.2" }));

        StageRuntimePlan result = (await contributor.TryPlanAsync(ExplicitRequest(), CancellationToken.None))!;

        Assert.NotNull(result);
        Assert.Equal(StageRuntimePlanStatus.Ready, result.Status);
    }

    [Fact]
    public async Task TryPlanAsync_VerdictWithoutGpuAndDriverIdentity_IsNotRestored()
    {
        const string sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        FakePlanner inner = new(RunnableInnerPlan());
        InMemoryVerdictStore verdicts = new();
        HardwareProfile hardware = new("linux", "x64", true);
        Assert.Null(GgmlVulkanSmokeVerdicts.TryCreateKey(sha, hardware, "1.9.6"));
        verdicts.RecordVerified(new SmokeVerdictKey(
            sha,
            ExecutionProviderKind.Vulkan,
            NvidiaGpuArchitectureBucket.Unknown,
            DriverVersion: null,
            TrtRtxEpVersion: null,
            OrtRuntimeVersion: null,
            BackendId: RuntimeBackendIds.Ggml,
            BackendVersion: "1.9.6",
            VerifiedAcceleration: null,
            ExecutionVerificationLevel: RuntimeExecutionVerificationLevels.SelectedProviderOnly));
        WhisperCppRuntimePlanContributor contributor = new(
            inner,
            CreateRegistry(),
            new FakeProbe(true),
            verdicts,
            new StaticHardwareProfileProvider(hardware));

        StageRuntimePlan result = (await contributor.TryPlanAsync(ExplicitRequest(), CancellationToken.None))!;

        Assert.NotNull(result);
        Assert.Equal(StageRuntimePlanStatus.Ready, result.Status);
    }
}
