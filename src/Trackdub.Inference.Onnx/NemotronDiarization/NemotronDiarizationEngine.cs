using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Audio;
using Trackdub.Inference.Onnx.Audio;
using Trackdub.Inference.Onnx.Diarization;
using Trackdub.Inference.Onnx.Pool;
using Trackdub.Inference.Onnx.Runtime.Planning;
using Trackdub.Inference.Onnx.Worker;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Inference.Runtime.Routing;

namespace Trackdub.Inference.Onnx.NemotronDiarization;

/// <summary>
/// ONNX Runtime adapter for NVIDIA DIN Deploy <c>Nemotron-3-Diarization</c> (8-speaker streaming, OpenMDW-1.1).
/// </summary>
public sealed class NemotronDiarizationEngine(
    IRuntimePlanner runtimePlanner,
    BenchmarkModelPathResolver modelPathResolver,
    IRuntimePlanningPreferences? runtimePlanningPreferences = null,
    IInferenceWorkerClient? workerClient = null)
    : ISpeakerDiarizationEngineAdapter, IStageRuntimeExecutionReporter
{
    public const string EngineFamilyName = "nemotron-diarization";
    public const int MaxSupportedSpeakers = 8;

    internal const int TargetSampleRate = 16_000;
    internal const int HopSamples = 160;
    internal const double SecondsPerFrame = 0.01;
    internal const int ChunkOutputFrames = 2720;
    internal const int ChunkInputFrames = 3040;
    internal const int WindowLeftPadSamples = 257;
    internal const int ChunkSampleWindow = ((ChunkInputFrames - 1) * HopSamples) + 512 + 1;
    internal const int HistoryFrames = 304;
    internal const int HistoryEmbeddingDim = 512;
    internal const int HistoryPredictionFrames = 264;

    private const float SpeakerActiveThreshold = 0.5f;
    private const float OverlapThreshold = 0.5f;

    internal static readonly DiarizationDecodeOptions DecodeOptions = new(
        MaxSupportedSpeakers,
        SpeakerActiveThreshold,
        OverlapThreshold,
        FixedSecondsPerFrame: SecondsPerFrame,
        MergeFragmentSpeakers: false,
        ModelLabel: "Nemotron-3-Diarization");

    private readonly IRuntimePlanner runtimePlanner = runtimePlanner ?? throw new ArgumentNullException(nameof(runtimePlanner));
    private readonly BenchmarkModelPathResolver modelPathResolver = modelPathResolver ?? throw new ArgumentNullException(nameof(modelPathResolver));

    public StageRuntimeExecutionSummary? LastExecutionSummary { get; private set; }

    public string EngineFamily => EngineFamilyName;

    internal readonly record struct ChunkWindowSpec(
        long AudioReadStart,
        long AudioReadLength,
        int BufferWriteOffset,
        long BoundStart,
        long BoundEnd,
        long FeatureLength,
        long HistoryLength,
        int OutputFrameCount);

    internal static bool IsNemotronDiarizationInputSet(IEnumerable<string> inputNames)
    {
        HashSet<string> names = inputNames as HashSet<string> ?? inputNames.ToHashSet(StringComparer.Ordinal);
        return names.Contains("samples") &&
               names.Contains("sample_bounds") &&
               names.Contains("feature_length") &&
               names.Contains("history") &&
               names.Contains("history_preds") &&
               names.Contains("history_length");
    }

    internal static IReadOnlyList<NamedOnnxValue> CreateSmokeProbeInputs() =>
    [
        NamedOnnxValue.CreateFromTensor("samples", new DenseTensor<float>(new float[ChunkSampleWindow], [1, ChunkSampleWindow])),
        NamedOnnxValue.CreateFromTensor("sample_bounds", new DenseTensor<long>(new long[] { WindowLeftPadSamples, ChunkSampleWindow }, [2])),
        NamedOnnxValue.CreateFromTensor("feature_length", new DenseTensor<long>(new long[] { ChunkInputFrames }, [1])),
        NamedOnnxValue.CreateFromTensor("history", new DenseTensor<float>(new float[HistoryFrames * HistoryEmbeddingDim], [1, HistoryFrames, HistoryEmbeddingDim])),
        NamedOnnxValue.CreateFromTensor("history_preds", new DenseTensor<float>(new float[HistoryPredictionFrames * MaxSupportedSpeakers], [1, HistoryPredictionFrames, MaxSupportedSpeakers])),
        NamedOnnxValue.CreateFromTensor("history_length", new DenseTensor<long>(new long[] { 0 }, [1])),
    ];

    internal static ChunkWindowSpec ComputeChunkWindow(int frameOffset, int totalFrames, long totalSampleCount)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(frameOffset);
        ArgumentOutOfRangeException.ThrowIfNegative(totalFrames);
        ArgumentOutOfRangeException.ThrowIfNegative(totalSampleCount);

        long begin = ((long)frameOffset * HopSamples) - WindowLeftPadSamples;
        long lo = Math.Max(0L, begin);
        long hi = Math.Min(totalSampleCount, begin + ChunkSampleWindow);
        long readLength = Math.Max(0L, hi - lo);
        int writeOffset = checked((int)(lo - begin));

        return new ChunkWindowSpec(
            AudioReadStart: lo,
            AudioReadLength: readLength,
            BufferWriteOffset: writeOffset,
            BoundStart: lo - begin,
            BoundEnd: hi - begin,
            FeatureLength: Math.Min(ChunkInputFrames, totalFrames - frameOffset),
            HistoryLength: frameOffset > 0 ? HistoryFrames : 0,
            OutputFrameCount: Math.Min(ChunkOutputFrames, totalFrames - frameOffset));
    }

    public async Task<IReadOnlyList<DiarizedSpeakerTurn>> DiarizeAsync(
        string normalizedAudioPath,
        double durationSeconds,
        IReadOnlyList<SpeechRegion> speechRegions,
        CancellationToken cancellationToken) =>
        await DiarizeAsync(
            new SpeakerDiarizationRequest(
                normalizedAudioPath,
                durationSeconds,
                speechRegions,
                InferenceRequestOptions.Default),
            cancellationToken).ConfigureAwait(false);

    public async Task<IReadOnlyList<DiarizedSpeakerTurn>> DiarizeAsync(
        SpeakerDiarizationRequest request,
        CancellationToken cancellationToken) =>
        (await DiarizeCoreAsync(request, includeActivity: false, cancellationToken).ConfigureAwait(false)).Turns;

    public Task<DiarizationWithActivity> DiarizeWithActivityAsync(
        SpeakerDiarizationRequest request,
        CancellationToken cancellationToken) =>
        DiarizeCoreAsync(request, includeActivity: true, cancellationToken);

    public async Task<IReadOnlyList<DiarizedSpeakerTurn>> DiarizeAsync(
        SpeakerDiarizationRequest request,
        StageRuntimePlan plan,
        CancellationToken cancellationToken) =>
        (await DiarizeCoreAsync(request, plan, includeActivity: false, cancellationToken).ConfigureAwait(false)).Turns;

    public Task<DiarizationWithActivity> DiarizeWithActivityAsync(
        SpeakerDiarizationRequest request,
        StageRuntimePlan plan,
        CancellationToken cancellationToken) =>
        DiarizeCoreAsync(request, plan, includeActivity: true, cancellationToken);

    private async Task<DiarizationWithActivity> DiarizeCoreAsync(
        SpeakerDiarizationRequest request,
        bool includeActivity,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        InferenceRequestOptions options = request.Options ?? InferenceRequestOptions.Default;

        StageRuntimePlan plan = await runtimePlanner.PlanAsync(
            await StageRuntimePlanningRequestFactory.ApplyPreferredModelTierAsync(
                new StageRuntimePlanningRequest(
                    RuntimeStage.Diarization,
                    options.NormalizedPreferredModelAlias,
                    PreferredExecutionProvider: ExecutionProviderRequest.ParsePreferredExecutionProvider(
                        options.PreferredExecutionProvider,
                        options.RequirePreferredExecutionProvider),
                    RequirePreferredExecutionProvider: options.RequirePreferredExecutionProvider,
                    PreferredModelVariantAlias: options.NormalizedPreferredModelVariantAlias),
                runtimePlanningPreferences,
                cancellationToken).ConfigureAwait(false),
            cancellationToken).ConfigureAwait(false);

        return await DiarizeCoreAsync(request, plan, includeActivity, cancellationToken).ConfigureAwait(false);
    }

    private async Task<DiarizationWithActivity> DiarizeCoreAsync(
        SpeakerDiarizationRequest request,
        StageRuntimePlan plan,
        bool includeActivity,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(plan);
        ArgumentNullException.ThrowIfNull(request.SpeechRegions);
        EnsurePlanReady(plan, RuntimeStage.Diarization);

        if (CudaSpeechWorkerRoutes.UseWorker(plan, workerClient))
        {
            var workerRequest = request with
            {
                NormalizedAudioPath = Path.GetFullPath(request.NormalizedAudioPath),
                IncludeFrameActivity = includeActivity
            };
            if (includeActivity)
            {
                var evidence = await workerClient!.RunSpeechAnalysisAsync<SpeakerDiarizationRequest, DiarizationWithActivity>(
                    workerRequest, plan, cancellationToken).ConfigureAwait(false);
                LastExecutionSummary = evidence.ExecutionSummary;
                return evidence.Result;
            }

            var result = await workerClient!.RunSpeechAnalysisAsync<SpeakerDiarizationRequest, IReadOnlyList<DiarizedSpeakerTurn>>(
                workerRequest, plan, cancellationToken).ConfigureAwait(false);
            LastExecutionSummary = result.ExecutionSummary;
            return new(result.Result, null);
        }

        string modelPath = ResolvePlannedModelPath(plan);
        using OnnxExecutionSessionFactory.SingleSessionLease sessionLease = await OnnxExecutionSessionFactory
            .CreatePooledSingleAsync(
                PooledProviderRequest.ForPlan(plan).ToSessionRequest(EngineFamilyName, cancellationToken) with
                {
                    AllowTrtInitFallback = !plan.RequirePreferredExecutionProvider,
                },
                modelPath)
            .ConfigureAwait(false);

        ValidateModelContract(sessionLease.Session, plan.ModelAlias);

        IAudioSamples audio = await WaveAudioReader.ReadMonoPcm16Async(request.NormalizedAudioPath, cancellationToken)
            .ConfigureAwait(false);
        using IAudioSamples targetAudio = AudioResampler.CreateResampledStream(audio, TargetSampleRate);

        int totalFrames = checked((int)(targetAudio.SampleFrameCount / HopSamples));
        if (totalFrames <= 0 || request.DurationSeconds <= 0d)
        {
            LastExecutionSummary = CreateExecutionSummary(plan, sessionLease);
            return new([], null);
        }

        DenseTensor<float> allProbabilities = RunStreamingChunks(
            sessionLease.Session,
            targetAudio,
            totalFrames,
            cancellationToken);

        double effectiveDuration = Math.Min(request.DurationSeconds, totalFrames * SecondsPerFrame);
        IReadOnlyList<DiarizedSpeakerTurn> turns = DiarizationTurnDecoder.DecodeTurns(
            allProbabilities,
            effectiveDuration,
            plan.ModelAlias,
            DecodeOptions);

        DiarizationFrameActivity? activity = includeActivity
            ? DiarizationTurnDecoder.DecodeFrameActivity(
                allProbabilities,
                effectiveDuration,
                DecodeOptions)
            : null;

        LastExecutionSummary = CreateExecutionSummary(plan, sessionLease);
        return new(turns, activity);
    }

    private static DenseTensor<float> RunStreamingChunks(
        InferenceSession session,
        IAudioSamples targetAudio,
        int totalFrames,
        CancellationToken cancellationToken)
    {
        float[] allProbsData = new float[checked(totalFrames * MaxSupportedSpeakers)];
        float[] samplesBuffer = new float[ChunkSampleWindow];
        float[] history = new float[HistoryFrames * HistoryEmbeddingDim];
        float[] historyPreds = new float[HistoryPredictionFrames * MaxSupportedSpeakers];
        long[] sampleBounds = new long[2];
        long[] featureLength = new long[1];
        long[] historyLength = new long[1];

        for (int frameOffset = 0; frameOffset < totalFrames; frameOffset += ChunkOutputFrames)
        {
            cancellationToken.ThrowIfCancellationRequested();
            ChunkWindowSpec spec = ComputeChunkWindow(frameOffset, totalFrames, targetAudio.SampleFrameCount);

            Array.Clear(samplesBuffer);
            if (spec.AudioReadLength > 0)
            {
                Span<float> destination = samplesBuffer.AsSpan(spec.BufferWriteOffset, checked((int)spec.AudioReadLength));
                targetAudio.ReadMonoSamples(spec.AudioReadStart, destination);
            }

            sampleBounds[0] = spec.BoundStart;
            sampleBounds[1] = spec.BoundEnd;
            featureLength[0] = spec.FeatureLength;
            historyLength[0] = spec.HistoryLength;

            var inputs = new List<NamedOnnxValue>(6)
            {
                NamedOnnxValue.CreateFromTensor("samples", new DenseTensor<float>(samplesBuffer, [1, ChunkSampleWindow])),
                NamedOnnxValue.CreateFromTensor("sample_bounds", new DenseTensor<long>(sampleBounds, [2])),
                NamedOnnxValue.CreateFromTensor("feature_length", new DenseTensor<long>(featureLength, [1])),
                NamedOnnxValue.CreateFromTensor("history", new DenseTensor<float>(history, [1, HistoryFrames, HistoryEmbeddingDim])),
                NamedOnnxValue.CreateFromTensor("history_preds", new DenseTensor<float>(historyPreds, [1, HistoryPredictionFrames, MaxSupportedSpeakers])),
                NamedOnnxValue.CreateFromTensor("history_length", new DenseTensor<long>(historyLength, [1])),
            };

            // Omit provider so CpuExecutionAdmission checks the session's effective provider after fallback.
            using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> outputs = session.RunWithRetry(
                inputs,
                maxAttempts: 1,
                cancellationToken: cancellationToken);

            Tensor<float> probs = outputs.Single(static o => o.Name == "probabilities").AsTensor<float>();
            Tensor<float> nextHistory = outputs.Single(static o => o.Name == "next_history").AsTensor<float>();
            Tensor<float> nextHistoryPreds = outputs.Single(static o => o.Name == "next_history_preds").AsTensor<float>();

            CopyTensorToBuffer(nextHistory, history, "next_history", requireExactLength: true);
            CopyTensorToBuffer(nextHistoryPreds, historyPreds, "next_history_preds", requireExactLength: true);

            int destOffset = frameOffset * MaxSupportedSpeakers;
            int copyCount = spec.OutputFrameCount * MaxSupportedSpeakers;
            CopyTensorToBuffer(probs, allProbsData.AsSpan(destOffset, copyCount), "probabilities", requireExactLength: false);
        }

        return new DenseTensor<float>(allProbsData, [totalFrames, MaxSupportedSpeakers]);
    }

    private static void CopyTensorToBuffer(
        Tensor<float> source,
        Span<float> destination,
        string tensorName,
        bool requireExactLength)
    {
        ReadOnlySpan<float> sourceSpan = source is DenseTensor<float> dense
            ? dense.Buffer.Span
            : source.ToArray();

        if (requireExactLength ? sourceSpan.Length != destination.Length : sourceSpan.Length < destination.Length)
        {
            throw new InvalidOperationException(
                $"Nemotron-3-Diarization output '{tensorName}' returned {sourceSpan.Length} elements; " +
                (requireExactLength
                    ? $"expected exactly {destination.Length}."
                    : $"expected at least {destination.Length}."));
        }

        sourceSpan[..destination.Length].CopyTo(destination);
    }

    private static void ValidateModelContract(InferenceSession session, string? modelAlias)
    {
        string label = modelAlias ?? "unknown";
        IReadOnlyDictionary<string, NodeMetadata> inputs = session.InputMetadata;
        IReadOnlyDictionary<string, NodeMetadata> outputs = session.OutputMetadata;

        ValidateTensorMetadata(inputs, "input", "samples", TensorElementType.Float, [1, ChunkSampleWindow], label);
        ValidateTensorMetadata(inputs, "input", "sample_bounds", TensorElementType.Int64, [2], label);
        ValidateTensorMetadata(inputs, "input", "feature_length", TensorElementType.Int64, [1], label);
        ValidateTensorMetadata(inputs, "input", "history", TensorElementType.Float, [1, HistoryFrames, HistoryEmbeddingDim], label);
        ValidateTensorMetadata(inputs, "input", "history_preds", TensorElementType.Float, [1, HistoryPredictionFrames, MaxSupportedSpeakers], label);
        ValidateTensorMetadata(inputs, "input", "history_length", TensorElementType.Int64, [1], label);

        ValidateTensorMetadata(outputs, "output", "probabilities", TensorElementType.Float, [1, ChunkOutputFrames, MaxSupportedSpeakers], label);
        ValidateTensorMetadata(outputs, "output", "next_history", TensorElementType.Float, [1, HistoryFrames, HistoryEmbeddingDim], label);
        ValidateTensorMetadata(outputs, "output", "next_history_preds", TensorElementType.Float, [1, HistoryPredictionFrames, MaxSupportedSpeakers], label);
    }

    private static void ValidateTensorMetadata(
        IReadOnlyDictionary<string, NodeMetadata> metadataMap,
        string direction,
        string name,
        TensorElementType expectedType,
        int[] expectedShape,
        string modelAlias)
    {
        if (!metadataMap.TryGetValue(name, out NodeMetadata? metadata))
        {
            throw new InvalidOperationException(
                $"Nemotron-3-Diarization model '{modelAlias}' is missing required {direction} '{name}'.");
        }

        if (!metadata.IsTensor || metadata.ElementDataType != expectedType)
        {
            throw new InvalidOperationException(
                $"Nemotron-3-Diarization model '{modelAlias}' {direction} '{name}' must be a {expectedType} tensor.");
        }

        int[] actualDims = metadata.Dimensions.ToArray();
        if (actualDims.Length != expectedShape.Length)
        {
            throw new InvalidOperationException(
                $"Nemotron-3-Diarization model '{modelAlias}' {direction} '{name}' has rank {actualDims.Length}; expected {expectedShape.Length}.");
        }

        for (int axis = 0; axis < expectedShape.Length; axis++)
        {
            if (actualDims[axis] > 0 && actualDims[axis] != expectedShape[axis])
            {
                throw new InvalidOperationException(
                    $"Nemotron-3-Diarization model '{modelAlias}' {direction} '{name}' has dimension {actualDims[axis]} at axis {axis}; expected {expectedShape[axis]}.");
            }
        }
    }

    private static void EnsurePlanReady(StageRuntimePlan plan, RuntimeStage stage)
    {
        if (plan.IsRunnable() &&
            plan.ExecutionProvider is not null &&
            !string.IsNullOrWhiteSpace(plan.ModelAlias))
        {
            return;
        }

        throw new InvalidOperationException(
            plan.Fallback?.Detail ??
            $"Runtime planner did not produce a ready {stage} plan.");
    }

    private string ResolvePlannedModelPath(StageRuntimePlan plan)
    {
        if (!string.IsNullOrWhiteSpace(plan.ModelEntryPath) && File.Exists(plan.ModelEntryPath))
        {
            return Path.GetFullPath(plan.ModelEntryPath);
        }

        BenchmarkModelCandidate candidate = modelPathResolver.ResolveSingle(plan.ModelAlias!, plan.Variant);
        return candidate.ModelPath;
    }

    private static StageRuntimeExecutionSummary CreateExecutionSummary(
        StageRuntimePlan plan,
        OnnxExecutionSessionFactory.SingleSessionLease sessionLease) =>
        new(
            sessionLease.RequestedProvider,
            sessionLease.SelectedProvider,
            plan.ModelId,
            plan.ModelAlias,
            plan.Variant,
            sessionLease.BootstrapDetail);
}
