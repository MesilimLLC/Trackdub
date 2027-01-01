using System.Text.Json;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Onnx;
using Trackdub.Inference.Onnx.CosyVoice;
using Trackdub.Inference.Onnx.NemotronDiarization;
using Trackdub.Inference.Runtime.Routing;
using Trackdub.Inference.Onnx.OpusMt;
using Trackdub.Inference.Onnx.OverlapRescue;
using Trackdub.Inference.Onnx.Runtime.Planning;
using Trackdub.Inference.Onnx.Qwen3Tts;
using Trackdub.Inference.Onnx.SileroVad;
using Trackdub.Inference.Onnx.SortFormer;
using Trackdub.Inference.Onnx.Worker;
using Trackdub.Inference.Runtime.Planning;

internal static class CudaSpeechAnalysisHost
{
    public static async Task<WorkerMessage> RunAsync(WorkerMessage message, CancellationToken cancellationToken)
    {
        var request = InferenceWorkerProtocol.FromPayload<WorkerSpeechAnalysisRequest<JsonElement>>(message.Payload);
        var plan = request.Plan.ToStageRuntimePlan();
        RequireSupportedPlan(plan.Stage, plan.EngineFamily, plan.ExecutionProvider);
        var pathResolver = BenchmarkModelPathResolver.CreateDefault();
        var planner = new PlanSuppliedByApplication();

        // Each call owns its reporter; concurrent requests share only the session pool.
        if (plan.Stage == RuntimeStage.Vad)
        {
            var detector = new SileroVadSpeechRegionDetector(planner, pathResolver);
            var detection = InferenceWorkerProtocol.FromPayload<SpeechRegionDetectionRequest>(request.Request);
            var regions = await detector.DetectAsync(detection, plan, cancellationToken).ConfigureAwait(false);
            return Respond(message.Id, regions, detector.LastExecutionSummary);
        }

        if (plan.Stage == RuntimeStage.OverlapRescue)
        {
            FixedWindowOverlapRescueEngine engine = plan.EngineFamily?.ToLowerInvariant() switch
            {
                Libri3MixOverlapRescueEngine.EngineFamilyName => new Libri3MixOverlapRescueEngine(),
                AvMossFormerOverlapRescueEngine.EngineFamilyName => new AvMossFormerOverlapRescueEngine(),
                FalconOverlapRescueEngine.EngineFamilyName => new FalconOverlapRescueEngine(),
                _ => throw new NotSupportedException("Unknown overlap rescue engine family.")
            };
            var rescue = InferenceWorkerProtocol.FromPayload<OverlapRescueRequest>(request.Request);
            OverlapRescueResult result = await engine.RescueAsync(rescue, plan, null, cancellationToken).ConfigureAwait(false);
            return Respond(message.Id, result, engine.LastExecutionSummary);
        }

        if (plan.Stage != RuntimeStage.Diarization)
        {
            throw new NotSupportedException($"A {plan.Stage} plan cannot run speech analysis.");
        }

        ISpeakerDiarizationEngineAdapter diarizer =
            string.Equals(plan.EngineFamily, NemotronDiarizationEngine.EngineFamilyName, StringComparison.OrdinalIgnoreCase)
                ? new NemotronDiarizationEngine(planner, pathResolver)
                : new SortFormerDiarizationEngine(planner, pathResolver);
        var reporter = (IStageRuntimeExecutionReporter)diarizer;
        var diarization = InferenceWorkerProtocol.FromPayload<SpeakerDiarizationRequest>(request.Request);
        if (diarization.IncludeFrameActivity)
        {
            var evidence = await diarizer.DiarizeWithActivityAsync(diarization, plan, cancellationToken).ConfigureAwait(false);
            return Respond(message.Id, evidence, reporter.LastExecutionSummary);
        }
        var turns = await diarizer.DiarizeAsync(diarization, plan, cancellationToken).ConfigureAwait(false);
        return Respond(message.Id, turns, reporter.LastExecutionSummary);
    }

    public static async Task<WorkerTranslationResult> TranslateAsync(
        WorkerTranslationRequest request, CancellationToken cancellationToken)
    {
        StageRuntimePlan plan = request.Plan.ToStageRuntimePlan();
        RequireSupportedPlan(RuntimeStage.Translation, plan.EngineFamily, plan.ExecutionProvider);
        var engine = new OpusMtTranslationEngine(
            new SuppliedTranslationPlan(plan), BenchmarkModelPathResolver.CreateDefault());
        var segments = await engine.TranslateAsync(request.Request, cancellationToken).ConfigureAwait(false);
        if (request.Request.Segments.Count > 0)
        {
            EnsureCuda(engine.LastExecutionSummary?.SelectedProvider);
        }

        return new WorkerTranslationResult(segments, engine.LastExecutionSummary, TranslationMetadata: engine.LastExecutionMetadata);
    }

    public static async Task<WorkerMessage> SmokeAsync(WorkerMessage message, CancellationToken cancellationToken)
    {
        var request = InferenceWorkerProtocol.FromPayload<ExecutionProviderSmokeTestRequest>(message.Payload);
        RequireSupportedPlan(request.Stage, request.EngineFamily, request.ExecutionProvider);
        var result = await new OnnxExecutionProviderSmokeTester()
            .SmokeTestAsync(request, cancellationToken).ConfigureAwait(false);
        return new WorkerMessage(message.Id, InferenceWorkerProtocol.Result, InferenceWorkerProtocol.ToPayload(result));
    }

    public static async Task<WorkerTtsResponse> SynthesizeAsync(WorkerTtsRequest request, CancellationToken cancellationToken)
    {
        StageRuntimePlan plan = request.Plan.ToStageRuntimePlan();
        RequireSupportedPlan(RuntimeStage.Tts, plan.EngineFamily, plan.ExecutionProvider);
        if (plan.Stage != RuntimeStage.Tts)
        {
            throw new NotSupportedException($"A {plan.Stage} plan cannot run TTS.");
        }

        // The application adapter checks consent before sending the reference over its private pipe.
        // Keep the worker's copy scoped to this request and this reference.
        var consent = new RequestConsent(request.AuthorizedVoiceCloneReference is not null);
        var resolver = BenchmarkModelPathResolver.CreateDefault();
        ITtsEngineAdapter engine = string.Equals(plan.EngineFamily, CosyVoiceTtsEngine.EngineFamilyName, StringComparison.OrdinalIgnoreCase)
            ? new CosyVoiceTtsEngine(consent, resolver)
            : new Qwen3TtsEngine(consent, resolver);
        using var lifetime = (IDisposable)engine;
        var synthesis = new TtsSynthesisRequest(request.Text, request.LanguageCode, request.Voice,
            request.Speed, request.PhonemeOverride, VoiceCloneReference: request.AuthorizedVoiceCloneReference,
            TargetDurationSeconds: request.TargetDurationSeconds);
        TtsSynthesisResult result = await engine.SynthesizeAsync(synthesis, plan, cancellationToken).ConfigureAwait(false);
        EnsureCuda(result.Provider);
        return new WorkerTtsResponse(new WorkerTtsResult(
            result.DurationSamples, result.SampleRate, result.ModelId, result.VoiceId, result.Provider,
            ((IStageRuntimeExecutionReporter)engine).LastExecutionSummary), result.WavBytes);
    }

    private static WorkerMessage Respond<T>(long id, T result, StageRuntimeExecutionSummary? summary)
    {
        EnsureCuda(summary?.SelectedProvider);

        return new WorkerMessage(id, InferenceWorkerProtocol.Result,
            InferenceWorkerProtocol.ToPayload(new WorkerSpeechAnalysisResult<T>(result, summary)));
    }

    private static void EnsureCuda(string? selectedProvider)
    {
        if (!string.Equals(selectedProvider, "cuda", StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidOperationException($"The native CUDA route selected '{selectedProvider ?? "unknown"}'.");
        }
    }

    private static void RequireSupportedPlan(RuntimeStage stage, string? family, ExecutionProviderKind? provider)
    {
        if (provider != ExecutionProviderKind.Cuda || !CudaSpeechWorkerRoutes.Supports(stage, family))
        {
            throw new NotSupportedException($"The inference worker does not support {stage}/{family} on {provider}.");
        }
    }

    private sealed class RequestConsent(bool granted) : IConsentService
    {
        public Guid SessionId { get; } = Guid.NewGuid();
        public bool IsVoiceCloningConsentGranted => granted;
        public event EventHandler? VoiceCloningConsentChanged { add { } remove { } }
        public void GrantVoiceCloningConsent() => throw new NotSupportedException();
        public void ClearVoiceCloningConsent() => throw new NotSupportedException();
    }
}
