using Trackdub.Contracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Inference.Runtime.Routing;

namespace Trackdub.Inference.OpenVino;

public sealed class OpenVinoWhisperEngine(
    IOpenVinoWorker worker, OpenVinoRuntimePlanContributor planner, IAudioClipExtractor clipExtractor,
    IAudioSegmentExtractor? normalizer = null)
    : IAudioTranscriptionEngineAdapter, IStageRuntimeExecutionReporter
{
    // Each command loads a separate native pipeline. Serialize process-local admissions.
    private static readonly SemaphoreSlim Admission = new(1, 1);

    public string EngineFamily => OpenVinoRuntimePlanContributor.WhisperFamily;
    public StageRuntimeExecutionSummary? LastExecutionSummary { get; private set; }

    public Task<IReadOnlyList<RecognizedTranscriptSegment>> TranscribeAsync(
        string normalizedAudioPath, IReadOnlyList<SpeechRegion> regions, CancellationToken cancellationToken) =>
        throw new InvalidOperationException("Native OpenVINO requires an explicit runtime plan.");

    public async Task<IReadOnlyList<RecognizedTranscriptSegment>> TranscribeAsync(
        AudioTranscriptionRequest request, StageRuntimePlan plan, CancellationToken cancellationToken)
    {
        LastExecutionSummary = null;
        if (plan.Status != StageRuntimePlanStatus.Ready || plan.Stage != RuntimeStage.Asr ||
            plan.BackendId != planner.BackendId || plan.EngineFamily != EngineFamily ||
            plan.ModelId != OpenVinoWhisperModel.Pinned.ModelId || plan.ModelRootPath != planner.ModelDirectory ||
            plan.PlannedAcceleration != RuntimeAccelerationKind.Cpu || plan.ExecutionProvider is not null)
        {
            throw new InvalidOperationException("Native OpenVINO requires a ready plan for the pinned Whisper CPU model.");
        }

        const string device = "CPU";
        string language = OpenVinoRuntimePlanContributor.NormalizeLanguage(request.SourceLanguage);
        if (!OpenVinoRuntimePlanContributor.IsSupportedLanguage(language))
        {
            throw new InvalidOperationException("Invalid native Whisper source language.");
        }

        var segments = new List<RecognizedTranscriptSegment>();
        if (request.Regions.Count == 0)
        {
            return segments;
        }

        await Admission.WaitAsync(cancellationToken).ConfigureAwait(false);
        try
        {
            OpenVinoProbe probe = await worker.ProbeAsync(cancellationToken).ConfigureAwait(false);
            OpenVinoDevice selected = OpenVinoRuntimePlanContributor.ValidateProbe(probe, device);
            DirectoryInfo scratch = Directory.CreateTempSubdirectory("trackdub-openvino-");
            string clipPath = Path.Join(scratch.FullName, "clip.wav");
            try
            {
                planner.EnsureMemory();
                string modelSnapshot = Path.Join(scratch.FullName, "model");
                await OpenVinoWhisperModel.Pinned.VerifyAsync(
                    planner.ModelDirectory, cancellationToken, snapshotDirectory: modelSnapshot).ConfigureAwait(false);

                foreach (SpeechRegion region in request.Regions)
                {
                    AudioClipExtractionResult clip = await clipExtractor.ExtractAsync(
                        request.NormalizedAudioPath, region.StartSeconds, region.EndSeconds, clipPath, cancellationToken).ConfigureAwait(false);
                    string wavePath = clipPath;
                    if (clip.SampleRate != 16000 || clip.ChannelCount != 1)
                    {
                        if (normalizer is null)
                        {
                            throw new InvalidOperationException("Native Whisper requires a 16 kHz mono clip.");
                        }

                        wavePath = await normalizer.ExtractSegmentAsync(
                            clipPath, TimeSpan.Zero, TimeSpan.FromSeconds(clip.DurationSeconds),
                            Path.Join(scratch.FullName, "normalized.wav"), cancellationToken).ConfigureAwait(false);
                    }

                    OpenVinoTranscript result = await worker.TranscribeWhisperAsync(
                        modelSnapshot, wavePath, device, language, cancellationToken).ConfigureAwait(false);
                    if (result.RequestedDevice != device || result.DeviceName != selected.Name ||
                        result.RuntimeVersion != probe.RuntimeVersion || result.ExecutionVerificationLevel != "SelectedDeviceOnly" ||
                        string.IsNullOrWhiteSpace(result.Text) || result.Segments is not { Length: > 0 })
                    {
                        throw new InvalidOperationException("Native OpenVINO returned incomplete or mismatched execution evidence.");
                    }

                    double offset = Math.Floor(region.StartSeconds * clip.SampleRate) / clip.SampleRate;
                    foreach (OpenVinoSegment segment in result.Segments)
                    {
                        if (!double.IsFinite(segment.StartSeconds) || !double.IsFinite(segment.EndSeconds) ||
                            segment.StartSeconds < 0 || segment.EndSeconds < segment.StartSeconds ||
                            segment.EndSeconds > clip.DurationSeconds + 0.001)
                        {
                            throw new InvalidOperationException("Native OpenVINO returned an invalid clip timestamp.");
                        }
                    }

                    segments.Add(new RecognizedTranscriptSegment(region.Index,
                        Math.Clamp(offset + result.Segments.Min(static segment => segment.StartSeconds), region.StartSeconds, region.EndSeconds),
                        Math.Clamp(offset + result.Segments.Max(static segment => segment.EndSeconds), region.StartSeconds, region.EndSeconds),
                        result.Text.Trim(), result.Language?.Trim('<', '|', '>')));
                }
            }
            finally
            {
                scratch.Delete(recursive: true);
            }

            LastExecutionSummary = new StageRuntimeExecutionSummary(
                device, device, plan.ModelId, plan.ModelAlias, BackendId: planner.BackendId,
                BackendVersion: probe.RuntimeVersion, RequestedAcceleration: RuntimeAccelerationKind.Cpu,
                PlannedAcceleration: RuntimeAccelerationKind.Cpu,
                ExecutionVerificationLevel: RuntimeExecutionVerificationLevels.SelectedProviderOnly);
            return segments;
        }
        finally
        {
            Admission.Release();
        }
    }
}
