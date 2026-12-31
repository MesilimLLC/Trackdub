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
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Inference.Runtime.Routing;

namespace Trackdub.Inference.Onnx.NemotronDiarization;

/// <summary>
/// ONNX Runtime adapter for NVIDIA DIN Deploy <c>Nemotron-3-Diarization</c> (8-speaker streaming, OpenMDW-1.1).
/// </summary>
public sealed class NemotronDiarizationEngine(
    IRuntimePlanner runtimePlanner,
    BenchmarkModelPathResolver modelPathResolver,
    IRuntimePlanningPreferences? runtimePlanningPreferences = null)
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
    internal const int ChunkSampleWindow = (3039 * HopSamples) + 512 + 1;
    internal const int HistoryFrames = 304;
    internal const int HistoryEmbeddingDim = 512;
    internal const int HistoryPredictionFrames = 264;

    private const float SpeakerActiveThreshold = 0.5f;
    private const float OverlapThreshold = 0.5f;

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
            plan.ExecutionProvider!.Value,
            cancellationToken);

        double effectiveDuration = Math.Min(request.DurationSeconds, totalFrames * SecondsPerFrame);
        IReadOnlyList<DiarizedSpeakerTurn> turns = DiarizationTurnDecoder.DecodeTurns(
            allProbabilities,
            effectiveDuration,
            MaxSupportedSpeakers,
            plan.ModelAlias,
            SpeakerActiveThreshold,
            OverlapThreshold,
            fixedSecondsPerFrame: SecondsPerFrame,
            modelLabel: "Nemotron-3-Diarization");

        DiarizationFrameActivity? activity = includeActivity
            ? DiarizationTurnDecoder.DecodeFrameActivity(
                allProbabilities,
                effectiveDuration,
                MaxSupportedSpeakers,
                OverlapThreshold,
                fixedSecondsPerFrame: SecondsPerFrame,
                modelLabel: "Nemotron-3-Diarization")
            : null;

        LastExecutionSummary = CreateExecutionSummary(plan, sessionLease);
        return new(turns, activity);
    }

    private static DenseTensor<float> RunStreamingChunks(
        InferenceSession session,
        IAudioSamples targetAudio,
        int totalFrames,
        ExecutionProviderKind provider,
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

            using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> outputs = session.RunWithRetry(
                inputs,
                maxAttempts: 1,
                cancellationToken: cancellationToken,
                provider: provider);

            Tensor<float> probs = outputs.Single(static o => o.Name == "probabilities").AsTensor<float>();
            Tensor<float> nextHistory = outputs.Single(static o => o.Name == "next_history").AsTensor<float>();
            Tensor<float> nextHistoryPreds = outputs.Single(static o => o.Name == "next_history_preds").AsTensor<float>();

            CopyTensorToBuffer(nextHistory, history);
            CopyTensorToBuffer(nextHistoryPreds, historyPreds);

            int destOffset = frameOffset * MaxSupportedSpeakers;
            int copyCount = spec.OutputFrameCount * MaxSupportedSpeakers;
            if (probs is DenseTensor<float> denseProbs)
            {
                denseProbs.Buffer.Span[..copyCount].CopyTo(allProbsData.AsSpan(destOffset, copyCount));
            }
            else
            {
                float[] probsArray = probs.ToArray();
                probsArray.AsSpan(0, copyCount).CopyTo(allProbsData.AsSpan(destOffset, copyCount));
            }
        }

        return new DenseTensor<float>(allProbsData, [totalFrames, MaxSupportedSpeakers]);
    }

    private static void CopyTensorToBuffer(Tensor<float> source, float[] destination)
    {
        if (source is DenseTensor<float> dense)
        {
            dense.Buffer.Span.CopyTo(destination);
            return;
        }

        source.ToArray().CopyTo(destination, 0);
    }

    private static void ValidateModelContract(InferenceSession session, string? modelAlias)
    {
        if (!IsNemotronDiarizationInputSet(session.InputMetadata.Keys))
        {
            throw new InvalidOperationException(
                $"Nemotron-3-Diarization model '{modelAlias ?? "unknown"}' does not expose the required v3 streaming inputs.");
        }

        if (!session.OutputMetadata.TryGetValue("probabilities", out NodeMetadata? probsMeta))
        {
            throw new InvalidOperationException(
                $"Nemotron-3-Diarization model '{modelAlias ?? "unknown"}' is missing the 'probabilities' output.");
        }

        int[] dims = probsMeta.Dimensions.ToArray();
        if (dims.Length == 3 && dims[2] > 0 && dims[2] != MaxSupportedSpeakers)
        {
            throw new InvalidOperationException(
                $"Nemotron-3-Diarization model '{modelAlias ?? "unknown"}' reports {dims[2]} speaker slots; expected {MaxSupportedSpeakers}.");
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
