using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Onnx.Pool;
using Trackdub.Inference.SamAudio;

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
        if (request.Prompt?.Temporal is { } temporal)
        {
            SamAudioTemporalAnchors.Validate(temporal, request.Channels.Single().Length);
        }
        if (!isSmallTv && request.Prompt is not null &&
            (request.Prompt.Temporal is null || request.Prompt.Video is not null ||
                request.Prompt.Text is not (null or "speech")))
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
        (SamAudioSeparation Separation, Dictionary<string, string> PromptMetadata) outcome = await Task
            .Run(() => SeparateWithVisualFallback(request, isSmallTv, leases, progress, cancellationToken), cancellationToken)
            .ConfigureAwait(false);

        var metadata = BuildMetadata(leases);
        if (request.Prompt?.Temporal is { } anchors)
        {
            metadata["temporal_anchor_count"] = anchors.Spans.Count.ToString(System.Globalization.CultureInfo.InvariantCulture);
            metadata["temporal_anchor_clock"] = "48000hz-source-audio";
        }
        // The runner records the actual seed and residual-collapse state; do not discard it when
        // adding session metadata.
        foreach ((string key, string value) in outcome.Separation.Metadata ?? new Dictionary<string, string>())
        {
            metadata[key] = value;
        }
        foreach ((string key, string value) in outcome.PromptMetadata)
        {
            metadata[key] = value;
        }
        return outcome.Separation with { Metadata = metadata };
    }

    private static (SamAudioSeparation Separation, Dictionary<string, string> PromptMetadata) SeparateWithVisualFallback(
        SamAudioSeparatorRequest request, bool isSmallTv, SamAudioSessionLeases leases,
        IProgress<StemSeparationProgress>? progress, CancellationToken cancellationToken)
    {
        bool hasVisual = isSmallTv && request.Prompt?.Video is { Frames.Count: > 0 };
        // The visual path can use the bounded seed retry plus one text-only fallback attempt.
        int totalAttempts = hasVisual
            ? SamAudioSeparationRunner.MaxAttempts + 1
            : SamAudioSeparationRunner.MaxAttempts;
        SamAudioProgressTracker tracker = new(
            progress,
            SamAudioSeparationRunner.StepsPerAttempt(request.Channels),
            totalAttempts);
        (SamAudioSeparation Separation, Dictionary<string, string> PromptMetadata) outcome = SeparateWithVisualFallback(
            request.Prompt, isSmallTv, (prompt, maxAttempts) =>
            {
                SamAudioTvConditioning? conditioning = isSmallTv
                    ? SamAudioTvConditioning.Load(request.ModelRootPath, prompt, request.Channels.Single().Length, leases.Open, cancellationToken)
                    : null;
                SamAudioPrompt text = conditioning?.Text ?? SamAudioPrompt.Load(request.ModelRootPath);
                OrtSamAudioGraphs graphs = new(leases.Open, text, conditioning, prompt?.Temporal);
                return SamAudioSeparationRunner.RunWithProgress(
                    request.Channels, graphs, tracker, maxAttempts, cancellationToken);
            });
        tracker.Complete();
        return outcome;
    }

    internal static (SamAudioSeparation Separation, Dictionary<string, string> PromptMetadata) SeparateWithVisualFallback(
        StemSeparationPrompt? requestPrompt, bool isSmallTv, Func<StemSeparationPrompt?, SamAudioSeparation> runPrompt) =>
        SeparateWithVisualFallback(requestPrompt, isSmallTv, (prompt, _) => runPrompt(prompt));

    internal static (SamAudioSeparation Separation, Dictionary<string, string> PromptMetadata) SeparateWithVisualFallback(
        StemSeparationPrompt? requestPrompt, bool isSmallTv, Func<StemSeparationPrompt?, int, SamAudioSeparation> runPrompt)
    {
        bool hasVisual = isSmallTv && requestPrompt?.Video is { Frames.Count: > 0 };
        string resolvedText = SamAudioTvConditioning.ResolveText(requestPrompt);
        Dictionary<string, string> promptMetadata = new(StringComparer.Ordinal)
        {
            ["sam_audio_prompt_mode"] = hasVisual
                ? (string.IsNullOrEmpty(resolvedText) ? "visual-only" : "text+visual")
                : "text-only",
        };

        SamAudioSeparation primary = runPrompt(requestPrompt, SamAudioSeparationRunner.MaxAttempts);
        if (!hasVisual || !SamAudioResidualHealth.IsAnomalouslySilent(primary) ||
            SamAudioVisualFallback.CreateTextOnly(requestPrompt) is not { } fallbackPrompt)
        {
            return (primary, promptMetadata);
        }

        // The visual run already used the bounded seed retry. A persistent collapse is a conditioning
        // failure, not a reason to keep rerolling noise; retry the same generic description without video
        // once, so a collapsed visual run never costs more than MaxAttempts + 1 passes.
        SamAudioSeparation fallback = runPrompt(fallbackPrompt, 1);
        promptMetadata["sam_audio_visual_seed"] =
            primary.Metadata?.GetValueOrDefault(SamAudioSeparationRunner.SeedMetadataKey) ?? string.Empty;
        promptMetadata["sam_audio_visual_residual_rms_dbfs"] =
            primary.Metadata?.GetValueOrDefault(SamAudioSeparationRunner.ResidualRmsDbfsMetadataKey) ?? string.Empty;
        if (!SamAudioResidualHealth.IsAnomalouslySilent(fallback))
        {
            promptMetadata["sam_audio_prompt_mode"] = "text-only-fallback";
            promptMetadata["sam_audio_visual_fallback_reason"] = "native-residual-anomalously-silent";
            promptMetadata["sam_audio_visual_fallback_text"] = fallbackPrompt.Text ?? string.Empty;
            return (fallback, promptMetadata);
        }

        // Keep the visual result when neither condition is healthy; never hide a failed fallback by
        // switching to a fabricated residual.
        promptMetadata["sam_audio_visual_fallback"] = "text-only-also-collapsed";
        return (primary, promptMetadata);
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
