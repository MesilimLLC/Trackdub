using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Onnx.Pool;

namespace Trackdub.Inference.Onnx.SamAudio;

/// <summary>
/// Runs the windowed separation on pooled ONNX sessions. The runner works in three passes, and the sessions are leased one
/// graph at a time (never two held together), so memory admission only ever has to fit one of these graphs plus whatever
/// else is already loaded.
/// </summary>
/// <param name="ownsGpuProcess">
/// True in the inference worker, whose GPU memory the application cannot see: each graph is unloaded as soon as its pass
/// ends, and a session that landed on another provider than the plan's fails instead of running for hours on the CPU.
/// </param>
internal sealed class SamAudioOnnxSeparator(bool ownsGpuProcess = false) : ISamAudioSeparator
{
    /// <summary>Unloads every idle SAM-Audio graph of this process.</summary>
    public static async Task ReleaseModelAsync()
    {
        foreach (SamAudioGraph graph in Enum.GetValues<SamAudioGraph>())
        {
            await InferenceSessionPool.Shared.EvictModelAsync(SamAudioGraphInfo.PoolKey(graph)).ConfigureAwait(false);
        }
    }

    public async Task<SamAudioSeparation> SeparateAsync(
        SamAudioSeparatorRequest request,
        IProgress<StemSeparationProgress>? progress,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        PooledProviderRequest providerRequest = PooledProviderRequest.ForPlan(request.Plan);
        bool isSmallTv = File.Exists(Path.Join(request.ModelRootPath, SamAudioGraphInfo.FileName(SamAudioGraph.Vision)));
        if (!isSmallTv && request.Prompt is not null)
        {
            throw new InvalidOperationException("This SAM-Audio model does not support custom separation prompts.");
        }

        // The runner executes on a worker thread (Task.Run below), so waiting on the async lease there blocks nothing else.
        using SamAudioSessionLeases leases = new(
            graph => OnnxExecutionSessionFactory
                .CreatePooledSingleAsync(
                    providerRequest.ToSessionRequest(SamAudioGraphInfo.PoolKey(graph), cancellationToken),
                    SamAudioModelConstants.ResolveModelPath(request.ModelRootPath, SamAudioGraphInfo.FileName(graph)))
                .GetAwaiter()
                .GetResult(),
            ownsGpuProcess ? ProviderNames.FormatProviderLabel(providerRequest.Provider) : null,
            ownsGpuProcess ? static () => ReleaseModelAsync().GetAwaiter().GetResult() : null);
        SamAudioSeparation separation = await Task
            .Run(() =>
            {
                SamAudioTvConditioning? conditioning = isSmallTv
                    ? SamAudioTvConditioning.Load(request.ModelRootPath, request.Prompt, request.Channels.Single().Length, leases.Open, cancellationToken)
                    : null;
                SamAudioPrompt prompt = conditioning?.Text ?? SamAudioPrompt.Load(request.ModelRootPath);
                OrtSamAudioGraphs graphs = new(leases.Open, prompt, conditioning);
                return SamAudioSeparationRunner.Run(request.Channels, graphs, progress, cancellationToken);
            }, cancellationToken)
            .ConfigureAwait(false);

        return separation with { Metadata = BuildMetadata(leases) };
    }

    private static Dictionary<string, string> BuildMetadata(SamAudioSessionLeases leases)
    {
        Dictionary<string, string> metadata = new(StringComparer.Ordinal)
        {
            ["selected_provider"] = leases.SelectedProvider ?? string.Empty,
            ["window_seconds"] = "30",
            ["window_overlap_seconds"] = "5",
            ["window_semantics"] = "official-model-card-30s-5s",
        };
        if (!string.IsNullOrWhiteSpace(leases.BootstrapDetail))
        {
            metadata["bootstrap_detail"] = leases.BootstrapDetail;
        }

        return metadata;
    }
}
