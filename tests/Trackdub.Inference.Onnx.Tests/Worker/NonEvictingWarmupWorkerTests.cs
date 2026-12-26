using System.Text.Json;
using System.Text.Json.Nodes;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Domain.Translation;
using Trackdub.Inference.Onnx.Phi;
using Trackdub.Inference.Onnx.Pool;
using Trackdub.Inference.Onnx.Runtime;
using Trackdub.Inference.Onnx.Runtime.Planning;
using Trackdub.Inference.Onnx.Worker;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.Tests.Worker;

public sealed class NonEvictingWarmupWorkerTests
{
    private static readonly TranslationRequest HelloRequest =
        new("en", "fr", [new TranslationInputSegment(0, 0, 1, "Hello.")]);

    [Fact]
    public void Translation_request_round_trips_the_non_evicting_warmup_flag()
    {
        var request = new WorkerTranslationRequest(HelloRequest, WorkerPlan.From(QwenCudaPlan()), NonEvictingWarmup: true);

        var restored = InferenceWorkerProtocol.FromPayload<WorkerTranslationRequest>(
            InferenceWorkerProtocol.ToPayload(request));

        Assert.True(restored.NonEvictingWarmup);
    }

    [Fact]
    public void Translation_request_from_a_peer_without_the_flag_is_evicting()
    {
        var request = new WorkerTranslationRequest(HelloRequest, WorkerPlan.From(QwenCudaPlan()), NonEvictingWarmup: true);
        JsonNode node = JsonSerializer.SerializeToNode(request, InferenceWorkerProtocol.JsonOptions)!;
        Assert.True(node.AsObject().Remove("nonEvictingWarmup"));

        var restored = node.Deserialize<WorkerTranslationRequest>(InferenceWorkerProtocol.JsonOptions)!;

        Assert.False(restored.NonEvictingWarmup);
    }

    [Fact]
    public void Translation_result_round_trips_the_not_attempted_shape()
    {
        var result = new WorkerTranslationResult([], null, NotAttempted: true, Detail: "would evict");

        var restored = InferenceWorkerProtocol.FromPayload<WorkerTranslationResult>(
            InferenceWorkerProtocol.ToPayload(result));

        Assert.True(restored.NotAttempted);
        Assert.Equal("would evict", restored.Detail);
        Assert.Empty(restored.Segments);
    }

    [Fact]
    public void Translation_result_from_a_peer_without_the_shape_was_attempted()
    {
        var result = new WorkerTranslationResult([], null, NotAttempted: true, Detail: "would evict");
        JsonNode node = JsonSerializer.SerializeToNode(result, InferenceWorkerProtocol.JsonOptions)!;
        Assert.True(node.AsObject().Remove("notAttempted"));
        Assert.True(node.AsObject().Remove("detail"));

        var restored = node.Deserialize<WorkerTranslationResult>(InferenceWorkerProtocol.JsonOptions)!;

        Assert.False(restored.NotAttempted);
        Assert.Null(restored.Detail);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task Smoke_test_forwards_the_warmup_mode_to_the_worker(bool nonEvictingWarmup)
    {
        var worker = new FakeWorkerClient(new WorkerTranslationResult([], null));
        var tester = new OnnxExecutionProviderSmokeTester(worker);

        await tester.SmokeTestAsync(
            QwenCudaSmokeRequest() with { NonEvictingWarmup = nonEvictingWarmup }, TestContext.Current.CancellationToken);

        Assert.Equal(nonEvictingWarmup, worker.LastNonEvictingWarmup);
    }

    [Fact]
    public async Task Smoke_test_reports_not_attempted_when_the_worker_skips_a_warmup()
    {
        var worker = new FakeWorkerClient(new WorkerTranslationResult([], null, NotAttempted: true, Detail: "would evict"));
        var tester = new OnnxExecutionProviderSmokeTester(worker);

        ExecutionProviderSmokeTestResult result = await tester.SmokeTestAsync(
            QwenCudaSmokeRequest() with { NonEvictingWarmup = true }, TestContext.Current.CancellationToken);

        Assert.False(result.Passed);
        Assert.True(result.NotAttempted);
        Assert.Equal("would evict", result.Detail);
    }

    [Fact]
    public async Task Smoke_test_without_a_produced_translation_fails_rather_than_skips()
    {
        var worker = new FakeWorkerClient(new WorkerTranslationResult([], null));
        var tester = new OnnxExecutionProviderSmokeTester(worker);

        ExecutionProviderSmokeTestResult result = await tester.SmokeTestAsync(
            QwenCudaSmokeRequest(), TestContext.Current.CancellationToken);

        Assert.False(result.Passed);
        Assert.False(result.NotAttempted);
    }

    [Fact]
    public void Worker_error_response_maps_external_memory_admission_exception_flag()
    {
        InferenceWorkerException admission = MapWorkerError(new ExternalMemoryAdmissionException("CUDA admission budget exceeded."));
        Assert.True(admission.IsExternalMemoryAdmissionFailure);

        InferenceWorkerException other = MapWorkerError(new InvalidOperationException("Other failure."));
        Assert.False(other.IsExternalMemoryAdmissionFailure);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task Oversized_phi_uses_the_installed_cpu_export_only_when_cuda_is_optional(bool requireCuda)
    {
        var worker = new FakeWorkerClient(new WorkerTranslationResult([], null))
        {
            TranslationFailure = MapWorkerError(new ExternalMemoryAdmissionException("CUDA admission budget exceeded.")),
        };
        StageRuntimePlan cudaPlan = QwenCudaPlan() with
        {
            ModelId = "microsoft/Phi-4-mini-instruct-onnx",
            ModelAlias = "phi-4-mini-genai",
            EngineFamily = PhiGenAiTranslationEngine.EngineFamilyName,
            RequirePreferredExecutionProvider = requireCuda,
        };
        StageRuntimePlan cpuPlan = cudaPlan with { ExecutionProvider = ExecutionProviderKind.Cpu, Variant = "default" };
        var planner = new RecordingPlanner(cpuPlan);
        var engine = new PhiGenAiTranslationEngine(planner, new BenchmarkModelPathResolver(), workerClient: worker);
        CancellationToken cancellationToken = TestContext.Current.CancellationToken;

        if (requireCuda)
        {
            await Assert.ThrowsAsync<InferenceWorkerException>(() =>
                engine.TranslateOnWorkerOrPlanCpuAsync(HelloRequest, cudaPlan, cancellationToken));
            Assert.Null(planner.LastRequest);
        }
        else
        {
            (StageRuntimePlan effectivePlan, WorkerTranslationResult? workerResult) =
                await engine.TranslateOnWorkerOrPlanCpuAsync(HelloRequest, cudaPlan, cancellationToken);
            Assert.Same(cpuPlan, effectivePlan);
            Assert.Null(workerResult);
            Assert.NotNull(planner.LastRequest);
            Assert.Equal("phi-4-mini-genai", planner.LastRequest.PreferredModelAlias);
            Assert.True(planner.LastRequest.RequirePreferredModelAlias);
            Assert.Equal(ExecutionProviderKind.Cpu, planner.LastRequest.PreferredExecutionProvider);
            Assert.True(planner.LastRequest.RequirePreferredExecutionProvider);
        }
    }

    [Fact]
    public void Phi_fallback_replaces_cuda_export_hashes_with_the_selected_cpu_export()
    {
        const string modelId = "microsoft/Phi-4-mini-instruct-onnx";
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error), error);
        BundledModelManifestEntry entry = Assert.Single(registry!.Entries, candidate => candidate.ModelId == modelId);
        BundledModelManifestVariant cpu = Assert.Single(entry.Variants, variant => variant.Alias == "cpu-int4");
        BundledModelManifestVariant gpu = Assert.Single(entry.Variants, variant => variant.Alias == "gpu-int4");
        string cpuPath = Path.GetRelativePath(entry.RootDirectory, cpu.EntryPath).Replace('\\', '/');
        string gpuPath = Path.GetRelativePath(entry.RootDirectory, gpu.EntryPath).Replace('\\', '/');
        StageRuntimePlan plan = QwenCudaPlan() with
        {
            ModelId = modelId,
            EngineFamily = PhiGenAiTranslationEngine.EngineFamilyName,
            Variant = cpu.Alias,
            ExecutionProvider = ExecutionProviderKind.Cpu,
            ModelEntryRelativePath = cpuPath,
        };
        var original = new TranslationModelProvenance(modelId, entry.Revision, entry.DownloadFileHashes[gpuPath],
            new Dictionary<string, string> { [gpuPath] = entry.DownloadFileHashes[gpuPath] }, null, null);
        var engine = new PhiGenAiTranslationEngine(new RecordingPlanner(plan), new BenchmarkModelPathResolver(registry));

        TranslationRequest resolved = engine.WithCpuFallbackProvenance(HelloRequest with { ModelProvenance = original }, plan);

        Assert.NotNull(resolved.ModelProvenance);
        Assert.Equal(entry.DownloadFileHashes[cpuPath], resolved.ModelProvenance.Sha256);
        Assert.NotEqual(original.Sha256, resolved.ModelProvenance.Sha256);
        Assert.Contains(cpuPath, resolved.ModelProvenance.FileHashes.Keys);
        Assert.DoesNotContain(gpuPath, resolved.ModelProvenance.FileHashes.Keys);
    }

    [Fact]
    public async Task Cuda_smoke_routes_by_stage_and_engine_family_and_skips_text_refinement_phi()
    {
        Assert.True(OnnxExecutionProviderDiscovery.SupportsWorkerCuda(RuntimeStage.Translation, PhiGenAiTranslationEngine.EngineFamilyName));
        Assert.False(OnnxExecutionProviderDiscovery.SupportsWorkerCuda(RuntimeStage.TextRefinement, PhiGenAiTranslationEngine.EngineFamilyName));

        var worker = new FakeWorkerClient(new WorkerTranslationResult([], null));
        var tester = new OnnxExecutionProviderSmokeTester(worker);
        var request = new ExecutionProviderSmokeTestRequest(
            RuntimeStage.TextRefinement,
            "microsoft/Phi-4-mini-instruct-onnx",
            "phi-4-mini-genai",
            PhiGenAiTranslationEngine.EngineFamilyName,
            "gpu-int4",
            ExecutionProviderKind.Cuda,
            "/models/phi",
            "/models/phi/gpu-int4/genai_config.json");

        ExecutionProviderSmokeTestResult result = await tester.SmokeTestAsync(request, TestContext.Current.CancellationToken);

        Assert.False(result.Passed);
        Assert.DoesNotContain("Inference worker smoke failed:", result.Detail, StringComparison.Ordinal);
    }

    [Fact]
    public async Task Phi_worker_stream_honors_cancellation_between_segments_and_preserves_order()
    {
        if (!OperatingSystem.IsWindows())
        {
            return;
        }

        TranslatedTextSegment first = new(0, 0, 1, "Bonjour.");
        TranslatedTextSegment second = new(1, 1, 2, "Monde.");
        var worker = new FakeWorkerClient(new WorkerTranslationResult([first, second], null));
        StageRuntimePlan plan = QwenCudaPlan() with
        {
            ModelId = "microsoft/Phi-4-mini-instruct-onnx",
            ModelAlias = "phi-4-mini-genai",
            EngineFamily = PhiGenAiTranslationEngine.EngineFamilyName,
        };
        var engine = new PhiGenAiTranslationEngine(new RecordingPlanner(plan), new BenchmarkModelPathResolver(), workerClient: worker);
        var request = new TranslationRequest("en", "fr", [
            new TranslationInputSegment(0, 0, 1, "Hello."),
            new TranslationInputSegment(1, 1, 2, "World."),
        ]);

        // Uncancelled run preserves ordering and sequential workerSequence values.
        var all = new List<PipelineStreamItem<TranslatedTextSegment>>();
        await foreach (var item in engine.TranslateStreamAsync(
            request, Guid.NewGuid(), "snap-1", Guid.NewGuid(), TestContext.Current.CancellationToken))
        {
            all.Add(item);
        }

        Assert.Equal([0L, 1L], all.Select(i => i.Identity.Sequence).ToArray());
        Assert.Equal(["Bonjour.", "Monde."], all.Select(i => i.Payload.Text).ToArray());

        // Cancelling after the first yielded segment throws before yielding the second.
        using var cts = new CancellationTokenSource();
        var seen = new List<PipelineStreamItem<TranslatedTextSegment>>();
        await Assert.ThrowsAsync<OperationCanceledException>(async () =>
        {
            await foreach (var item in engine.TranslateStreamAsync(
                request, Guid.NewGuid(), "snap-1", Guid.NewGuid(), cts.Token))
            {
                seen.Add(item);
                cts.Cancel();
            }
        });

        Assert.Single(seen);
        Assert.Equal(0L, seen[0].Identity.Sequence);
        Assert.Equal("Bonjour.", seen[0].Payload.Text);
    }

    private static InferenceWorkerException MapWorkerError(Exception exception)
    {
        var response = new WorkerMessage(1, InferenceWorkerProtocol.Error)
        {
            Error = exception.Message,
            ErrorType = exception.GetType().Name,
        };

        return Assert.Throws<InferenceWorkerException>(() =>
            InferenceWorkerClient.ThrowIfErrorResponse(response, TestContext.Current.CancellationToken));
    }

    private sealed class RecordingPlanner(StageRuntimePlan plan) : IRuntimePlanner
    {
        public StageRuntimePlanningRequest? LastRequest { get; private set; }

        public Task<StageRuntimePlan> PlanAsync(StageRuntimePlanningRequest request, CancellationToken cancellationToken = default)
        {
            LastRequest = request;
            return Task.FromResult(plan);
        }
    }

    private static ExecutionProviderSmokeTestRequest QwenCudaSmokeRequest() =>
        new(RuntimeStage.Translation, "Qwen/Qwen3-4B", "qwen3-4b-translation", "qwen-genai", "cuda-int4",
            ExecutionProviderKind.Cuda, "/models/qwen", "/models/qwen/cuda-int4/genai_config.json");

    private static StageRuntimePlan QwenCudaPlan() =>
        new()
        {
            Stage = RuntimeStage.Translation,
            Status = StageRuntimePlanStatus.Ready,
            ModelId = "Qwen/Qwen3-4B",
            ModelAlias = "qwen3-4b-translation",
            EngineFamily = "qwen-genai",
            Variant = "cuda-int4",
            ExecutionProvider = ExecutionProviderKind.Cuda,
            RequirePreferredExecutionProvider = true,
        };

    private sealed class FakeWorkerClient(WorkerTranslationResult translation) : IInferenceWorkerClient
    {
        public InferenceWorkerException? TranslationFailure { get; init; }

        public bool? LastNonEvictingWarmup { get; private set; }

        public bool IsInstalled => true;

        public Task<WorkerHelloResult?> TryGetHelloAsync(CancellationToken cancellationToken) =>
            Task.FromResult<WorkerHelloResult?>(null);

        public Task<WorkerTranslationResult> TranslateAsync(
            TranslationRequest request,
            StageRuntimePlan plan,
            CancellationToken cancellationToken,
            bool nonEvictingWarmup = false)
        {
            LastNonEvictingWarmup = nonEvictingWarmup;
            return TranslationFailure is { } failure
                ? Task.FromException<WorkerTranslationResult>(failure)
                : Task.FromResult(translation);
        }

        public Task<TtsSynthesisResult> SynthesizeTtsAsync(
            TtsSynthesisRequest request, StageRuntimePlan plan, CancellationToken cancellationToken) =>
            throw new NotSupportedException();

        public Task<WorkerWarmResult> WarmTtsAsync(StageRuntimePlan plan, CancellationToken cancellationToken) =>
            throw new NotSupportedException();

        public Task<WorkerSeparationResult> SeparateAsync(
            StemSeparationRequest request,
            StageRuntimePlan plan,
            IProgress<StemSeparationProgress>? progress,
            CancellationToken cancellationToken) =>
            throw new NotSupportedException();

        public Task<WorkerSeparationSmokeResult> SmokeTestSeparationAsync(StageRuntimePlan plan, CancellationToken cancellationToken) =>
            throw new NotSupportedException();
    }
}
