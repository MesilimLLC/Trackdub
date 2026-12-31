using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Pool;
using Trackdub.Inference.Onnx.Runtime.Planning;
using Trackdub.Inference.Onnx.Worker;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Inference.SamAudio;

namespace Trackdub.Inference.Onnx.SamAudio;

/// <summary>
/// SAM-Audio separation on ONNX Runtime (CUDA or CPU). CUDA plans run in the inference worker when this process's ONNX
/// Runtime has no CUDA provider, as on Windows (ADR-0017).
/// </summary>
public sealed class SamAudioStemSeparationEngine : SamAudioStemSeparationEngineBase
{
    public const string EngineFamilyName = SamAudioModelConstants.EngineFamilyName;

    /// <summary>
    /// GPU memory reserved in this process's budget while the worker separates: its measured peak with one graph loaded at
    /// a time (about 3.9 GB for a 40 s clip on an RTX 5070) plus a margin.
    /// </summary>
    internal const long WorkerGpuMemoryMb = 4608;

    private static readonly SamAudioLane OnnxLane = new(EngineFamilyName, "onnx", "SAM-Audio ONNX");

    // Freeing idle models is what matters; a session pinned for the whole pipeline must not block the separation.
    private static readonly TimeSpan ReservationTimeout = TimeSpan.FromSeconds(10);

    private readonly IInferenceWorkerClient? workerClient;
    private readonly Func<bool> hostListsCuda = CudaOrtProbe.IsCudaProviderListed;

    public SamAudioStemSeparationEngine(
        IRuntimePlanner runtimePlanner,
        IRuntimePlanningPreferences? runtimePlanningPreferences = null,
        IInferenceWorkerClient? workerClient = null)
        : base(OnnxLane, new SamAudioOnnxSeparator(), runtimePlanner, runtimePlanningPreferences)
    {
        this.workerClient = workerClient;
    }

    internal SamAudioStemSeparationEngine(
        ISamAudioSeparator separator,
        IInferenceWorkerClient? workerClient = null,
        Func<bool>? hostListsCuda = null)
        : base(OnnxLane, separator, runtimePlanner: null, runtimePlanningPreferences: null)
    {
        this.workerClient = workerClient;
        this.hostListsCuda = hostListsCuda ?? this.hostListsCuda;
    }

    /// <summary>The engine the worker process itself runs; it takes the application's plan and never forwards it.</summary>
    internal static SamAudioStemSeparationEngine CreateForInferenceWorker() => new(new SamAudioOnnxSeparator(ownsGpuProcess: true));

    private protected override async Task<SamAudioHostedSeparation?> SeparateInHostAsync(
        StemSeparationRequest request,
        StageRuntimePlan plan,
        IProgress<StemSeparationProgress>? progress,
        CancellationToken cancellationToken)
    {
        if (plan.ExecutionProvider is not ExecutionProviderKind.Cuda || workerClient is null || hostListsCuda())
        {
            return null;
        }

        using ExternalMemoryReservation? reservation = await TryReserveGpuMemoryAsync(plan, cancellationToken).ConfigureAwait(false);
        WorkerSeparationResult hosted = await workerClient.SeparateAsync(request, plan, progress, cancellationToken).ConfigureAwait(false);
        return new SamAudioHostedSeparation(hosted.Result, hosted.ExecutionSummary);
    }

    // The worker's own message already names SAM-Audio.
    private protected override bool IsSelfDescribingFailure(Exception exception) => exception is InferenceWorkerException;

    /// <summary>
    /// Makes this process evict idle models for the worker, whose memory its session pool cannot see. Returns null when
    /// the memory stays in use; the worker then runs in what is free.
    /// </summary>
    private static async Task<ExternalMemoryReservation?> TryReserveGpuMemoryAsync(StageRuntimePlan plan, CancellationToken cancellationToken)
    {
        InferenceSessionPool pool = InferenceSessionPool.Shared;
        using CancellationTokenSource timeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeout.CancelAfter(ReservationTimeout);
        try
        {
            return await pool.ReserveExternalAsync(
                new ExternalReservationRequest(
                    ExecutionProviderKind.Cuda,
                    // The worker's CUDA sessions bind device 0 whatever the plan's index says (BuildCudaOptions).
                    DeviceId: 0,
                    Math.Min(WorkerGpuMemoryMb, pool.MemoryBudgetMb),
                    ModelId: plan.ModelId,
                    Variant: plan.Variant,
                    EngineFamily: plan.EngineFamily),
                timeout.Token).ConfigureAwait(false);
        }
        catch (Exception ex) when (
            ex is InvalidOperationException || (ex is OperationCanceledException && !cancellationToken.IsCancellationRequested))
        {
            return null;
        }
    }
}
