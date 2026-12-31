using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Contracts.ApplicationContracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Audio;
using Trackdub.Inference.Onnx.Audio;
using Trackdub.Inference.Onnx.Pool;
using Trackdub.Inference.Onnx.Worker;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Inference.Runtime.Routing;

namespace Trackdub.Inference.Onnx.OverlapRescue;

/// <summary>
/// Native fixed-window overlap rescue adapters. The planner must resolve a verified manifest
/// entry before these graph contracts can be used; neither candidate is selected automatically.
/// </summary>
public abstract class FixedWindowOverlapRescueEngine(IInferenceWorkerClient? workerClient = null) : IOverlapRescueEngineAdapter, IStageRuntimeExecutionReporter
{
    public abstract string EngineFamily { get; }
    protected abstract int SampleRate { get; }
    protected abstract int WindowSamples { get; }
    protected abstract bool Targeted { get; }
    protected virtual bool UsesFalconMouthLayout => false;
    public StageRuntimeExecutionSummary? LastExecutionSummary { get; private set; }

    public Task<OverlapRescueResult> RescueAsync(OverlapRescueRequest request,
        IProgress<OverlapRescueProgress>? progress, CancellationToken cancellationToken) =>
        throw new InvalidOperationException("A verified runtime plan is required for this overlap rescue adapter.");

    public async Task<OverlapRescueResult> RescueAsync(
        OverlapRescueRequest request, StageRuntimePlan plan,
        IProgress<OverlapRescueProgress>? progress, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(plan);
        if (!plan.IsRunnable() || plan.Stage != RuntimeStage.OverlapRescue ||
            !string.Equals(plan.EngineFamily, EngineFamily, StringComparison.OrdinalIgnoreCase) ||
            string.IsNullOrWhiteSpace(plan.ModelEntryPath))
        {
            throw new InvalidOperationException("The overlap rescue runtime plan does not match the native graph.");
        }

        IReadOnlyList<OverlapRescueSourceRequest> sources = request.GetSources();
        if ((Targeted && sources.Any(static source => source.Target is null)) ||
            (!Targeted && sources.Any(static source => source.Target is not null)) ||
            (!Targeted && sources.Count != 3))
        {
            throw new NotSupportedException("Requested conditioning or source count is not supported by this native overlap rescue graph.");
        }

        if (sources.Any(static source => File.Exists(source.OutputPath)))
        {
            throw new IOException("Overlap rescue output paths must be new.");
        }

        if (CudaSpeechWorkerRoutes.UseWorker(plan, workerClient))
        {
            OverlapRescueRequest workerRequest = WithFullPaths(request, sources);
            WorkerSpeechAnalysisResult<OverlapRescueResult> result = await workerClient!
                .RunSpeechAnalysisAsync<OverlapRescueRequest, OverlapRescueResult>(workerRequest, plan, cancellationToken)
                .ConfigureAwait(false);
            _ = result.Result.GetCandidateOutcomes(sources);
            LastExecutionSummary = result.ExecutionSummary;
            if (!string.Equals(LastExecutionSummary?.SelectedProvider, "cuda", StringComparison.OrdinalIgnoreCase))
            {
                throw new InvalidOperationException("The CUDA overlap worker did not report CUDA execution.");
            }

            progress?.Report(new(1, 1, 0, request.RegionStartSeconds, request.RegionEndSeconds));
            return result.Result;
        }

        using IAudioSamples region = await WaveAudioReader
            .ReadMonoPcm16Async(request.RegionAudioPath, cancellationToken).ConfigureAwait(false);
        int sampleCount = checked((int)region.SampleFrameCount);
        float[] samples = new float[sampleCount];
        region.ReadMonoSamples(0, samples);
        if (region.SampleRate != SampleRate)
        {
            samples = AudioResampler.Resample(samples, region.SampleRate, SampleRate);
        }

        if (samples.Length == 0 || samples.Length > 30 * SampleRate)
        {
            throw new InvalidOperationException("Native overlap rescue requires a nonempty region no longer than 30 seconds.");
        }

        using OnnxExecutionSessionFactory.SingleSessionLease lease = await OnnxExecutionSessionFactory.CreatePooledSingleAsync(
            PooledProviderRequest.ForPlan(plan).ToSessionRequest(EngineFamily, cancellationToken), plan.ModelEntryPath)
            .ConfigureAwait(false);
        LastExecutionSummary = new StageRuntimeExecutionSummary(
            (plan.ExecutionProvider ?? ExecutionProviderKind.Cpu).ToString(),
            lease.SelectedProvider, plan.ModelId ?? string.Empty, plan.ModelAlias ?? string.Empty,
            plan.Variant, lease.BootstrapDetail ?? "Native overlap rescue session initialized.");

        var results = new List<OverlapRescueCandidateOutcome>(sources.Count);
        var writtenPaths = new List<string>();
        bool permutationWarning = false;
        try
        {
            if (Targeted)
            {
                float inputPeak = UsesFalconMouthLayout ? 1f : Math.Max(1e-6f, samples.Max(static sample => MathF.Abs(sample)));
                float[] normalized = samples.Select(sample => sample / inputPeak).ToArray();
                foreach (OverlapRescueSourceRequest source in sources)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    if (!OverlapMouthFrames.TryRead(source.Target!, samples.Length, SampleRate,
                            out float[]? video, out string reason, UsesFalconMouthLayout))
                    {
                        results.Add(new(source.CandidateIndex, OverlapRescueCandidateStatus.Skipped, reason));
                        continue;
                    }

                    float[][] stems = FixedWindowOverlapStitcher.Run(normalized, WindowSamples, SampleRate,
                        1, (audio, start) =>
                        {
                            float[] frames = OverlapMouthFrames.Window(video!, start, WindowSamples, SampleRate, UsesFalconMouthLayout);
                            return RunGraph(lease, audio, frames, 1, cancellationToken);
                        }, false, cancellationToken, out _);
                    float[] restored = stems[0].Select(sample => sample * inputPeak).ToArray();
                    if (!HasSignal(restored))
                    {
                        results.Add(new(source.CandidateIndex, OverlapRescueCandidateStatus.Skipped, "Target output is silent."));
                        continue;
                    }

                    LimitPeaks([restored]);
                    await WriteCandidateAsync(source, restored, writtenPaths, cancellationToken).ConfigureAwait(false);
                    results.Add(new(source.CandidateIndex, OverlapRescueCandidateStatus.Completed));
                }
            }
            else
            {
                float[][] stems = FixedWindowOverlapStitcher.Run(samples, WindowSamples, SampleRate,
                    sources.Count, (audio, _) => RunGraph(lease, audio, null, sources.Count, cancellationToken),
                    true, cancellationToken, out permutationWarning);
                LimitPeaks(stems);
                for (int index = 0; index < sources.Count; index++)
                {
                    if (!HasSignal(stems[index]))
                    {
                        results.Add(new(index, OverlapRescueCandidateStatus.Skipped, "Blind source output is silent."));
                        continue;
                    }

                    await WriteCandidateAsync(sources[index], stems[index], writtenPaths, cancellationToken).ConfigureAwait(false);
                    results.Add(new(index, OverlapRescueCandidateStatus.Completed));
                }
            }

            progress?.Report(new(1, 1, 0, request.RegionStartSeconds, request.RegionEndSeconds));
            return new OverlapRescueResult(samples.Length / (double)SampleRate, SampleRate, 1,
                permutationWarning, new Dictionary<string, string>(StringComparer.Ordinal)
                {
                    ["runner"] = "onnx",
                    ["engine_family"] = EngineFamily,
                    ["selected_provider"] = lease.SelectedProvider,
                    ["conditioning"] = Targeted ? "verified-mouth-track" : "blind-three-source"
                })
            {
                CandidateOutcomes = results
            };
        }
        catch
        {
            foreach (string path in writtenPaths)
            {
                try
                {
                    File.Delete(path);
                }
                catch (IOException)
                {
                    // Best-effort cleanup of this run's newly created output.
                }
                catch (UnauthorizedAccessException)
                {
                    // Best-effort cleanup of this run's newly created output.
                }
            }

            throw;
        }
    }

    internal static OverlapRescueRequest WithFullPaths(
        OverlapRescueRequest request, IReadOnlyList<OverlapRescueSourceRequest> sources) =>
        request with
        {
            RegionAudioPath = Path.GetFullPath(request.RegionAudioPath),
            SourceCandidate0OutputPath = Path.GetFullPath(request.SourceCandidate0OutputPath),
            SourceCandidate1OutputPath = sources.Count > 1 ? Path.GetFullPath(request.SourceCandidate1OutputPath) : string.Empty,
            Sources = sources.Select(source => source with
            {
                OutputPath = Path.GetFullPath(source.OutputPath),
                Target = source.Target is { } target ? target with
                {
                    EnrollmentAudioPath = string.IsNullOrWhiteSpace(target.EnrollmentAudioPath)
                        ? null
                        : Path.GetFullPath(target.EnrollmentAudioPath),
                    MouthFrames = target.MouthFrames?.Select(frame => frame with
                    {
                        PixelsPath = string.IsNullOrWhiteSpace(frame.PixelsPath)
                            ? frame.PixelsPath
                            : Path.GetFullPath(frame.PixelsPath)
                    }).ToArray(),
                    MaskedVideo = target.MaskedVideo is { } video ? new StemSeparationVideoPrompt(
                        video.Frames.Select(frame => frame with
                        {
                            PixelsPath = string.IsNullOrWhiteSpace(frame.PixelsPath)
                                ? frame.PixelsPath
                                : Path.GetFullPath(frame.PixelsPath)
                        }).ToArray()) : null
                } : null
            }).ToArray()
        };

    private static bool HasSignal(float[] track) => track.Any(static sample => MathF.Abs(sample) > 1f / 32768f);

    private static void LimitPeaks(float[][] tracks)
    {
        float peak = tracks.Max(static track => track.Max(static sample => MathF.Abs(sample)));
        if (peak <= 0.999f)
        {
            return;
        }

        float gain = 0.999f / peak;
        foreach (float[] track in tracks)
        {
            for (int i = 0; i < track.Length; i++)
            {
                track[i] *= gain;
            }
        }
    }

    private async Task WriteCandidateAsync(OverlapRescueSourceRequest source, float[] audio,
        List<string> writtenPaths, CancellationToken cancellationToken)
    {
        string path = Path.GetFullPath(source.OutputPath);
        Directory.CreateDirectory(Path.GetDirectoryName(path)!);
        await using var stream = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None,
            bufferSize: 8192, FileOptions.Asynchronous);
        writtenPaths.Add(path);
        byte[] bytes = WaveAudioWriter.EncodeMonoPcm16(audio, SampleRate);
        await stream.WriteAsync(bytes, cancellationToken).ConfigureAwait(false);
    }

    private float[][] RunGraph(OnnxExecutionSessionFactory.SingleSessionLease lease,
        float[] audio, float[]? video, int count, CancellationToken cancellationToken)
    {
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("mix", new DenseTensor<float>(audio, [1, audio.Length]))
        };
        if (video is not null)
        {
            int frameValues = OverlapMouthFrames.ValuesPerFrame(UsesFalconMouthLayout);
            if (video.Length == 0 || video.Length % frameValues != 0)
            {
                throw new ArgumentException(
                    $"Mouth video tensor length {video.Length} must be a positive multiple of {frameValues}.",
                    nameof(video));
            }

            int frameCount = video.Length / frameValues;
            int[] dimensions = UsesFalconMouthLayout
                ? [1, 1, frameCount, OverlapMouthFrames.FalconSize, OverlapMouthFrames.FalconSize]
                : [1, frameCount, OverlapMouthFrames.ModelSize, OverlapMouthFrames.ModelSize];
            inputs.Add(NamedOnnxValue.CreateFromTensor(
                "mouth",
                new DenseTensor<float>(video, dimensions)));
        }

        using IDisposableReadOnlyCollection<DisposableNamedOnnxValue> outputs =
            lease.Session.RunWithRetry(inputs, cancellationToken: cancellationToken);
        var result = new float[count][];
        for (int i = 0; i < count; i++)
        {
            string name = video is not null ? "target" : $"source_{i}";
            result[i] = outputs.Single(output => output.Name == name).AsTensor<float>().ToArray();
        }

        return result;
    }
}

public sealed class Libri3MixOverlapRescueEngine(IInferenceWorkerClient? workerClient = null) : FixedWindowOverlapRescueEngine(workerClient)
{
    public const string EngineFamilyName = "sepformer-libri3mix";
    public override string EngineFamily => EngineFamilyName;
    protected override int SampleRate => 8000;
    protected override int WindowSamples => 32000;
    protected override bool Targeted => false;
}

public sealed class AvMossFormerOverlapRescueEngine(IInferenceWorkerClient? workerClient = null) : FixedWindowOverlapRescueEngine(workerClient)
{
    public const string EngineFamilyName = "av-mossformer2-tse";
    public override string EngineFamily => EngineFamilyName;
    protected override int SampleRate => 16000;
    protected override int WindowSamples => 48000;
    protected override bool Targeted => true;
}

public sealed class FalconOverlapRescueEngine(IInferenceWorkerClient? workerClient = null) : FixedWindowOverlapRescueEngine(workerClient)
{
    public const string EngineFamilyName = "falcon-av-tse";
    public override string EngineFamily => EngineFamilyName;
    protected override int SampleRate => 16000;
    protected override int WindowSamples => 32000;
    protected override bool Targeted => true;
    protected override bool UsesFalconMouthLayout => true;
}
