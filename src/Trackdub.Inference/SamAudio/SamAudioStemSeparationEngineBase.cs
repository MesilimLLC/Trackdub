using System.Globalization;
using System.Security.Cryptography;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Audio;
using Trackdub.Inference.Runtime.Routing;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.SamAudio;

/// <summary>
/// Speech/bed separation with SAM-Audio small, shared by every runtime that can run the model. Speech is the model's
/// text-prompted target; the bed is its own native residual output, not mix-minus-speech. As in the official processor,
/// all input channels are averaged to one mono 48 kHz stream before one separation run, so both stems are mono.
/// </summary>
public abstract class SamAudioStemSeparationEngineBase : IStemSeparationEngineAdapter, IStageRuntimeExecutionReporter
{
    private readonly SamAudioLane lane;
    private readonly ISamAudioSeparator separator;
    private readonly IRuntimePlanner? runtimePlanner;
    private readonly IRuntimePlanningPreferences? runtimePlanningPreferences;

    private protected SamAudioStemSeparationEngineBase(
        SamAudioLane lane,
        ISamAudioSeparator separator,
        IRuntimePlanner? runtimePlanner,
        IRuntimePlanningPreferences? runtimePlanningPreferences)
    {
        this.lane = lane ?? throw new ArgumentNullException(nameof(lane));
        this.separator = separator ?? throw new ArgumentNullException(nameof(separator));
        this.runtimePlanner = runtimePlanner;
        this.runtimePlanningPreferences = runtimePlanningPreferences;
    }

    public string EngineFamily => lane.EngineFamily;

    public StageRuntimeExecutionSummary? LastExecutionSummary { get; private set; }

    public async Task<StemSeparationResult> SeparateAsync(
        StemSeparationRequest request,
        IProgress<StemSeparationProgress>? progress,
        CancellationToken cancellationToken)
    {
        LastExecutionSummary = null;
        if (runtimePlanner is null)
        {
            throw new InvalidOperationException("SAM-Audio separation requires a planned runtime.");
        }

        StageRuntimePlanningRequest planningRequest = await StageRuntimePlanningRequestFactory.ApplyPreferredModelTierAsync(
            new StageRuntimePlanningRequest(
                RuntimeStage.Separation,
                request.PreferredModelAlias,
                PreferredExecutionProvider: ExecutionProviderRequest.ParsePreferredExecutionProvider(
                    request.PreferredExecutionProvider,
                    request.RequirePreferredExecutionProvider),
                RequirePreferredExecutionProvider: request.RequirePreferredExecutionProvider,
                PreferredModelVariantAlias: request.PreferredModelVariantAlias),
            runtimePlanningPreferences,
            cancellationToken).ConfigureAwait(false);

        StageRuntimePlan plan = await runtimePlanner.PlanAsync(planningRequest, cancellationToken).ConfigureAwait(false);
        return await SeparateAsync(request, plan, progress, cancellationToken).ConfigureAwait(false);
    }

    public async Task<StemSeparationResult> SeparateAsync(
        StemSeparationRequest request,
        StageRuntimePlan plan,
        IProgress<StemSeparationProgress>? progress,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(plan);
        LastExecutionSummary = null;
        EnsurePlanReady(plan);
        if (request.Prompt?.Temporal is { } temporal)
        {
            if (temporal.Spans is null)
            {
                throw new ArgumentException("Temporal span collection is missing.", nameof(request));
            }
            request = request with { Prompt = request.Prompt with { Temporal = temporal with { Spans = temporal.Spans.ToArray() } } };
            await using var audio = File.OpenRead(request.SourceAudioPath);
            string actual = Convert.ToHexString(await SHA256.HashDataAsync(audio, cancellationToken).ConfigureAwait(false));
            if (!string.Equals(actual, temporal.SourceAudioSha256, StringComparison.OrdinalIgnoreCase))
            {
                throw new ArgumentException("Temporal anchors belong to a different audio derivative.", nameof(request));
            }
        }

        string modelRootPath = ResolveModelRootPath(plan);
        LastExecutionSummary = CreateExecutionSummary(plan, FormatProvider(plan), $"{lane.DisplayName} session creation pending.");

        try
        {
            if (await SeparateInHostAsync(request, plan, progress, cancellationToken).ConfigureAwait(false) is { } hosted)
            {
                LastExecutionSummary = hosted.ExecutionSummary
                    ?? CreateExecutionSummary(plan, FormatProvider(plan), $"{lane.DisplayName} separation completed in the inference worker.");
                return hosted.Result;
            }

            (float[] mono, double durationSeconds) = await ReadMonoAsync(request.SourceAudioPath, cancellationToken).ConfigureAwait(false);
            SamAudioSeparation separated = await separator
                .SeparateAsync(new SamAudioSeparatorRequest(modelRootPath, plan, [mono], request.Prompt), progress, cancellationToken)
                .ConfigureAwait(false);

            await WriteOutputsAsync(request, separated, cancellationToken).ConfigureAwait(false);

            IReadOnlyDictionary<string, string> metadata = BuildMetadata(plan, modelRootPath, separated);
            LastExecutionSummary = CreateExecutionSummary(
                plan,
                metadata.TryGetValue("selected_provider", out string? selected) ? selected : FormatProvider(plan),
                metadata.TryGetValue("bootstrap_detail", out string? detail) ? detail : $"{lane.DisplayName} separation completed.");

            // Official processor semantics: wav.mean(0) -> one mono model input, one target and one residual.
            return new StemSeparationResult(durationSeconds, SamAudioConstants.SampleRate, ChannelCount: 1, metadata)
            {
                StemChannelCounts = new Dictionary<string, int>(StringComparer.Ordinal)
                {
                    ["vocals"] = 1,
                    ["ambiance"] = 1,
                    ["music"] = 1,
                    ["raw-vocals"] = 1,
                    ["raw-other"] = 1,
                },
            };
        }
        catch (OperationCanceledException)
        {
            SamAudioStemOutputs.DeleteAll(request);
            throw;
        }
        catch (Exception ex) when (IsSelfDescribingFailure(ex))
        {
            SamAudioStemOutputs.DeleteAll(request);
            throw;
        }
        catch (Exception ex)
        {
            SamAudioStemOutputs.DeleteAll(request);
            throw new InvalidOperationException($"SAM-Audio separation failed: {ex.Message}", ex);
        }
    }

    /// <summary>Runs the plan in a separate host process, or returns null when it runs in this process.</summary>
    private protected virtual Task<SamAudioHostedSeparation?> SeparateInHostAsync(
        StemSeparationRequest request,
        StageRuntimePlan plan,
        IProgress<StemSeparationProgress>? progress,
        CancellationToken cancellationToken) =>
        Task.FromResult<SamAudioHostedSeparation?>(null);

    /// <summary>True for a failure that already says what failed and where, so it is not wrapped again.</summary>
    private protected virtual bool IsSelfDescribingFailure(Exception exception) => false;

    private void EnsurePlanReady(StageRuntimePlan plan)
    {
        if (!plan.IsRunnable())
        {
            throw new InvalidOperationException(plan.Fallback?.Detail ?? "SAM-Audio separation runtime is not ready.");
        }

        if (!string.Equals(plan.EngineFamily, lane.EngineFamily, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidOperationException($"SAM-Audio separation cannot run engine family '{plan.EngineFamily ?? "unknown"}'.");
        }
    }

    private static string ResolveModelRootPath(StageRuntimePlan plan)
    {
        string? root = string.IsNullOrWhiteSpace(plan.ModelEntryPath) ? null : Path.GetDirectoryName(plan.ModelEntryPath);
        return !string.IsNullOrWhiteSpace(root) && Directory.Exists(root)
            ? Path.GetFullPath(root)
            : throw new FileNotFoundException("SAM-Audio model directory unavailable.");
    }

    /// <summary>
    /// Official SAMAudioProcessor semantics: average every input channel (wav.mean(0)) before
    /// resampling to the model's 48 kHz rate. Resampling after the mean is mathematically the same
    /// linear operation as the official loader's resample/mean order, and avoids extra channel buffers.
    /// </summary>
    private static async Task<(float[] Mono, double DurationSeconds)> ReadMonoAsync(
        string sourceAudioPath,
        CancellationToken cancellationToken)
    {
        using IAudioChannelSamples source = await WaveAudioReader.ReadPcm16Async(sourceAudioPath, cancellationToken).ConfigureAwait(false);
        int frames = checked((int)source.SampleFrameCount);
        int channelCount = source.ChannelCount;
        float[] mono = new float[frames];
        float[] channel = new float[frames];
        for (int c = 0; c < channelCount; c++)
        {
            source.ReadChannelSamples(0, c, channel);
            for (int i = 0; i < mono.Length; i++)
            {
                mono[i] += channel[i];
            }
        }

        if (channelCount > 1)
        {
            for (int i = 0; i < mono.Length; i++)
            {
                mono[i] /= channelCount;
            }
        }

        if (source.SampleRate != SamAudioConstants.SampleRate)
        {
            mono = AudioResampler.Resample(mono, source.SampleRate, SamAudioConstants.SampleRate);
        }

        return (mono, frames / (double)source.SampleRate);
    }

    private static async Task WriteOutputsAsync(StemSeparationRequest request, SamAudioSeparation separated, CancellationToken cancellationToken)
    {
        if (separated.Speech.Length != 1 || separated.Bed.Length != 1)
        {
            throw new InvalidOperationException(
                $"Official SAM-Audio separation must produce one mono target/residual pair, but got {separated.Speech.Length}/{separated.Bed.Length} channels.");
        }

        await SamAudioStemOutputs.WriteAsync(
            request, separated.Speech[0], separated.Bed[0], cancellationToken).ConfigureAwait(false);
    }

    private Dictionary<string, string> BuildMetadata(StageRuntimePlan plan, string modelRootPath, SamAudioSeparation separated)
    {
        Dictionary<string, string> metadata = new(StringComparer.Ordinal)
        {
            ["runner"] = lane.Runner,
            ["engine_family"] = lane.EngineFamily,
            ["model"] = plan.ModelAlias ?? string.Empty,
            ["model_root"] = modelRootPath,
            ["selected_provider"] = FormatProvider(plan),
            ["variant"] = plan.Variant ?? "default",
            ["chunk_count"] = separated.WindowCount.ToString(CultureInfo.InvariantCulture),
            ["bed"] = "native-residual",
            ["residual_semantics"] = "native-residual",
            ["channel_layout"] = "mono",
            ["input_channel_mixing"] = "mean-all-channels",
            ["raw_stems"] = "vocals,other",
        };

        foreach ((string key, string value) in separated.Metadata ?? new Dictionary<string, string>())
        {
            metadata[key] = value;
        }

        return metadata;
    }

    private static StageRuntimeExecutionSummary CreateExecutionSummary(StageRuntimePlan plan, string selectedProvider, string detail) =>
        new(
            FormatProvider(plan),
            selectedProvider,
            plan.ModelId ?? string.Empty,
            plan.ModelAlias ?? string.Empty,
            plan.Variant,
            detail,
            plan.BackendId,
            plan.BackendVersion);

    private static string FormatProvider(StageRuntimePlan plan) =>
        (plan.ExecutionProvider ?? ExecutionProviderKind.Cpu) switch
        {
            ExecutionProviderKind.Cpu => "cpu",
            ExecutionProviderKind.DirectMl => "dml",
            ExecutionProviderKind.Migraphx => "migraphx",
            ExecutionProviderKind.TensorRTRtx => "tensorrt-rtx",
            ExecutionProviderKind other => other.ToString().ToLowerInvariant(),
        };
}

/// <summary>Which runtime executes SAM-Audio: its manifest engine family, runner name and display name for messages.</summary>
internal sealed record SamAudioLane(string EngineFamily, string Runner, string DisplayName);

internal sealed record SamAudioHostedSeparation(StemSeparationResult Result, StageRuntimeExecutionSummary? ExecutionSummary);
