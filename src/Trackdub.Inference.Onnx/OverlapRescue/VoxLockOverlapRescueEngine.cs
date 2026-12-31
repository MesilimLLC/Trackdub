using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Audio;
using Trackdub.Inference.Onnx.Audio;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Inference.Runtime.Routing;

namespace Trackdub.Inference.Onnx.OverlapRescue;

/// <summary>Audio-conditioned, one-target-per-pass native CPU overlap rescue.</summary>
public sealed class VoxLockOverlapRescueEngine : IOverlapRescueEngineAdapter, IStageRuntimeExecutionReporter
{
    public const string EngineFamilyName = "voxlock";
    public string EngineFamily => EngineFamilyName;
    public StageRuntimeExecutionSummary? LastExecutionSummary { get; private set; }

    public Task<OverlapRescueResult> RescueAsync(OverlapRescueRequest request,
        IProgress<OverlapRescueProgress>? progress, CancellationToken cancellationToken) =>
        throw new InvalidOperationException("A verified runtime plan is required for VoxLock.");

    public async Task<OverlapRescueResult> RescueAsync(OverlapRescueRequest request, StageRuntimePlan plan,
        IProgress<OverlapRescueProgress>? progress, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(plan);
        LastExecutionSummary = null;
        if (!plan.IsRunnable() || plan.Stage != RuntimeStage.OverlapRescue ||
            !string.Equals(plan.EngineFamily, EngineFamily, StringComparison.OrdinalIgnoreCase) ||
            string.IsNullOrWhiteSpace(plan.ModelEntryPath))
        {
            throw new InvalidOperationException("The runtime plan does not match the VoxLock adapter.");
        }

        if (plan.ExecutionProvider is not (null or ExecutionProviderKind.Cpu))
        {
            throw new NotSupportedException("VoxLock has only been qualified on CPU.");
        }

        IReadOnlyList<OverlapRescueSourceRequest> sources = request.GetSources();
        if (sources.Any(static source => source.Target is null))
        {
            throw new NotSupportedException("VoxLock requires independently identified enrollment targets.");
        }

        if (sources.Any(static source => File.Exists(source.OutputPath)))
        {
            throw new IOException("VoxLock output paths must be new.");
        }

        string entry = Path.GetFullPath(plan.ModelEntryPath);
        string expectedEntry = Path.GetFileName(entry);
        if (expectedEntry is not ("chunk_int8.onnx" or "chunk.onnx"))
        {
            throw new InvalidOperationException("Unrecognized VoxLock chunk graph.");
        }

        string enrollmentPath = Path.Join(Path.GetDirectoryName(entry)!, "enroll.onnx");
        using IAudioSamples region = await WaveAudioReader.ReadMonoPcm16Async(request.RegionAudioPath, cancellationToken)
            .ConfigureAwait(false);
        if (region.SampleFrameCount > 30L * region.SampleRate)
        {
            throw new InvalidOperationException("VoxLock region exceeds the maximum thirty-second duration.");
        }

        float[] mixture = new float[checked((int)region.SampleFrameCount)];
        region.ReadMonoSamples(0, mixture);
        if (region.SampleRate != VoxLockOnnxIsolation.SampleRate)
        {
            mixture = AudioResampler.Resample(mixture, region.SampleRate, VoxLockOnnxIsolation.SampleRate);
        }

        if (mixture.Length <= 256)
        {
            throw new InvalidOperationException("VoxLock region is too short for reflected input padding.");
        }

        PooledProviderRequest provider = PooledProviderRequest.ForPlan(plan);
        using OnnxExecutionSessionFactory.SingleSessionLease enrollment = await OnnxExecutionSessionFactory
            .CreatePooledSingleAsync(provider.ToSessionRequest("voxlock-enroll", cancellationToken), enrollmentPath).ConfigureAwait(false);
        using OnnxExecutionSessionFactory.SingleSessionLease chunk = await OnnxExecutionSessionFactory
            .CreatePooledSingleAsync(provider.ToSessionRequest("voxlock-chunk", cancellationToken), entry).ConfigureAwait(false);
        if (!string.Equals(enrollment.SelectedProvider, "cpu", StringComparison.OrdinalIgnoreCase) ||
            !string.Equals(chunk.SelectedProvider, "cpu", StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidOperationException("VoxLock requires CPU execution for both graphs.");
        }

        LastExecutionSummary = new StageRuntimeExecutionSummary("cpu", chunk.SelectedProvider,
            plan.ModelId, plan.ModelAlias, plan.Variant, "Both VoxLock CPU sessions initialized.");
        var outcomes = new List<OverlapRescueCandidateOutcome>(sources.Count);
        var paths = new List<string>();
        var usedEnrollmentDigests = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        try
        {
            foreach (OverlapRescueSourceRequest source in sources)
            {
                cancellationToken.ThrowIfCancellationRequested();
                (float[]? reference, string reason) = await VoxLockEnrollment.ReadAsync(source.Target!, cancellationToken)
                    .ConfigureAwait(false);
                if (reference is null)
                {
                    outcomes.Add(new(source.CandidateIndex, OverlapRescueCandidateStatus.Skipped, reason));
                    continue;
                }

                if (!usedEnrollmentDigests.Add(source.Target!.EnrollmentAudioSha256!))
                {
                    outcomes.Add(new(source.CandidateIndex, OverlapRescueCandidateStatus.Skipped,
                        "The same enrollment is already assigned to another candidate."));
                    continue;
                }

                float[] isolated = VoxLockOnnxIsolation.Isolate(enrollment, chunk, mixture, reference, cancellationToken);
                float peak = isolated.Max(static value => MathF.Abs(value));
                if (peak <= 1f / 32768f)
                {
                    outcomes.Add(new(source.CandidateIndex, OverlapRescueCandidateStatus.Skipped, "Target output is silent."));
                    continue;
                }

                if (peak > 0.999f)
                {
                    float scale = 0.999f / peak;
                    for (int i = 0; i < isolated.Length; i++)
                    {
                        isolated[i] *= scale;
                    }
                }

                string path = Path.GetFullPath(source.OutputPath);
                Directory.CreateDirectory(Path.GetDirectoryName(path)!);
                await using (var file = new FileStream(path, FileMode.CreateNew, FileAccess.Write, FileShare.None,
                    bufferSize: 8192, FileOptions.Asynchronous))
                {
                    paths.Add(path);
                    await file.WriteAsync(WaveAudioWriter.EncodeMonoPcm16(isolated, VoxLockOnnxIsolation.SampleRate), cancellationToken)
                        .ConfigureAwait(false);
                }

                outcomes.Add(new(source.CandidateIndex, OverlapRescueCandidateStatus.Completed));
            }

            progress?.Report(new(1, 1, 0, request.RegionStartSeconds, request.RegionEndSeconds));
            return new OverlapRescueResult(mixture.Length / (double)VoxLockOnnxIsolation.SampleRate,
                VoxLockOnnxIsolation.SampleRate, 1, false, new Dictionary<string, string>(StringComparer.Ordinal)
                {
                    ["runner"] = "onnx",
                    ["engine_family"] = EngineFamily,
                    ["selected_provider"] = "cpu",
                    ["conditioning"] = "pinned-independent-enrollment"
                })
            {
                CandidateOutcomes = outcomes
            };
        }
        catch
        {
            foreach (string path in paths)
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
}
