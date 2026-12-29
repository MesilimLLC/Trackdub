using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.Worker;

/// <summary>One worker per repair call; do not share speech session residency or
/// keep a native CUDA context alive after the turn. Serializes local repair calls.</summary>
public sealed class LatentSyncDedicatedWorkerClient : IDisposable
{
    private readonly SemaphoreSlim gate = new(1, 1);
    private readonly string? executablePath;

    public LatentSyncDedicatedWorkerClient(string? executablePath = null) => this.executablePath = executablePath;

    public bool IsInstalled
    {
        get
        {
            using var client = new InferenceWorkerClient(executablePath, latentsyncOnly: true);
            return client.IsInstalled;
        }
    }

    public async Task<WorkerLatentSyncResult> RepairAsync(FrameExtractionResult frames, string audioPath,
        string stagedFramesDirectory, StageRuntimePlan plan, CancellationToken cancellationToken,
        LipSynthesisFaceAnchor? approvedFaceAnchor = null, LipSynthesisOptions? options = null)
    {
        await gate.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            await using var client = new InferenceWorkerClient(executablePath, latentsyncOnly: true);
            return await client.RepairLatentSyncAsync(frames, audioPath, stagedFramesDirectory, plan, cancellationToken, approvedFaceAnchor, options)
                .ConfigureAwait(false);
        }
        finally
        {
            gate.Release();
        }
    }

    public void Dispose() => gate.Dispose();
}
