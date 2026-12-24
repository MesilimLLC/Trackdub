using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.SamAudio;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.Worker;

/// <summary>
/// Runs SAM-Audio requests in the inference worker. The model is released after every request: the application's session
/// pool cannot see this process's GPU memory, and a project separates its audio once, before the other stages need the GPU.
/// </summary>
internal sealed class SamAudioWorkerHost(
    Func<SamAudioStemSeparationEngine> engineFactory,
    IExecutionProviderSmokeTester smokeTester,
    Func<Task> releaseModelAsync)
{
    public async Task<WorkerSeparationResult> SeparateAsync(
        WorkerSeparationRequest request,
        IProgress<StemSeparationProgress> progress,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        StageRuntimePlan plan = RequireSamAudioCudaPlan(request.Plan);
        SamAudioStemSeparationEngine engine = engineFactory();
        try
        {
            StemSeparationResult result = await engine
                .SeparateAsync(request.Request, plan, progress, cancellationToken)
                .ConfigureAwait(false);
            return new WorkerSeparationResult(result, engine.LastExecutionSummary);
        }
        finally
        {
            await releaseModelAsync().ConfigureAwait(false);
        }
    }

    public async Task<WorkerSeparationSmokeResult> SmokeTestAsync(WorkerPlan workerPlan, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(workerPlan);
        StageRuntimePlan plan = RequireSamAudioCudaPlan(workerPlan);
        try
        {
            ExecutionProviderSmokeTestResult result = await smokeTester.SmokeTestAsync(
                new ExecutionProviderSmokeTestRequest(
                    RuntimeStage.Separation,
                    plan.ModelId ?? string.Empty,
                    plan.ModelAlias ?? string.Empty,
                    plan.EngineFamily,
                    plan.Variant ?? string.Empty,
                    ExecutionProviderKind.Cuda,
                    plan.ModelRootPath ?? string.Empty,
                    plan.ModelEntryPath ?? string.Empty,
                    plan.ModelRevisionHash)
                {
                    DeviceIndex = plan.DeviceIndex,
                    PlannedDeviceKind = plan.PlannedDeviceKind,
                    HardwareVendorId = plan.HardwareVendorId,
                    HardwareDeviceId = plan.HardwareDeviceId,
                    HardwareBindingKey = plan.HardwareBindingKey,
                    AdapterLuid = plan.AdapterLuid,
                    RequirePreferredExecutionProvider = plan.RequirePreferredExecutionProvider,
                    HasExplicitProviderPreference = plan.HasExplicitProviderPreference,
                },
                cancellationToken).ConfigureAwait(false);
            return new WorkerSeparationSmokeResult(result.Passed, result.Detail);
        }
        finally
        {
            await releaseModelAsync().ConfigureAwait(false);
        }
    }

    private static StageRuntimePlan RequireSamAudioCudaPlan(WorkerPlan plan) =>
        string.Equals(plan.EngineFamily, SamAudioStemSeparationEngine.EngineFamilyName, StringComparison.OrdinalIgnoreCase)
        && plan.Stage is RuntimeStage.Separation
        && plan.ExecutionProvider is ExecutionProviderKind.Cuda
            ? plan.ToStageRuntimePlan()
            : throw new NotSupportedException(
                $"The inference worker separates audio only with SAM-Audio on CUDA, not '{plan.EngineFamily}' on {plan.ExecutionProvider}.");
}
