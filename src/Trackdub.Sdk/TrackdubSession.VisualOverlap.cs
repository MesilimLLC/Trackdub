using System.Collections.Immutable;
using System.Diagnostics;
using System.Security.Cryptography;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Trackdub.Application.Transcripts;
using Trackdub.Contracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.SemanticPrompts;
using Trackdub.Contracts.VisualTracking;
using Trackdub.Domain;
using Trackdub.Domain.VisualTracking;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Sdk;

public sealed record ReviewedVisualOverlapRequest(Guid RevisionId, Guid SpeakerId, Guid TrackId, VisualInterval Region, string ModelAlias);
public sealed record ReviewedVisualOverlapResult(string OutputDirectory, ReviewedVisualOverlapRequest Request, VisualSourceKey Source,
    string MapSha256, string TrackSha256, ImmutableArray<VisualConditioningArtifact> MouthFrames, RegionalSourceAudioReceipt Audio,
    string ModelSha256, StageRuntimeExecutionSummary Runtime, IReadOnlyDictionary<string, string> Metadata,
    RegionalSeparationWave Input, RegionalSeparationWave Candidate, int CandidateSampleRate, long CandidateSampleCount, TimeSpan Elapsed);

public sealed partial class TrackdubSession
{
    /// <summary>Run one explicitly reviewed mouth-conditioned rescue. Publishes an audition candidate, not a transcript or identity change.</summary>
    public async Task<ReviewedVisualOverlapResult> RescueReviewedVisualOverlapAsync(ReviewedVisualOverlapRequest request,
        IProgress<OverlapRescueProgress>? progress = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentException.ThrowIfNullOrWhiteSpace(request.ModelAlias);
        if (request.RevisionId == Guid.Empty || request.SpeakerId == Guid.Empty || request.TrackId == Guid.Empty || request.Region.Start < 0 || request.Region.End <= request.Region.Start)
            throw new ArgumentException("Select an exact reviewed speaker, track, revision and source interval.");
        var registry = Services.GetRequiredService<BundledModelManifestRegistry>();
        if (!registry.TryResolve(request.ModelAlias, out var resolved) || resolved is null || resolved.Entry.Task != "overlap-rescue" ||
            !resolved.Entry.Capabilities.Contains("mouth-conditioning", StringComparer.OrdinalIgnoreCase) || !resolved.Entry.CommercialAllowed ||
            !resolved.Entry.CommercialSafeMode || resolved.Entry.Deprecated || resolved.Entry.RequiresUserConsent)
            throw new ArgumentException("Select a commercially eligible mouth-conditioned overlap model.");
        string? variant = string.IsNullOrWhiteSpace(resolved.VariantAlias) ? resolved.Entry.Variants.FirstOrDefault(v => v.IsDefault)?.Alias : resolved.VariantAlias;
        using var projectLock = ProjectLock.Acquire(ProjectRootPath);
        var (state, media, revision) = await ReadReviewedSourceAsync(request.RevisionId, cancellationToken).ConfigureAwait(false);
        if (!media.HasAudio || !state.Speakers.Any(s => s.Id == request.SpeakerId))
            throw new InvalidOperationException("Original audio or reviewed project speaker is unavailable.");
        var source = revision.Map.Source;
        var sampleRange = source.SampleRangeCovering(request.Region, 48000);
        if (sampleRange.End - sampleRange.Start > 30 * 48000L)
            throw new ArgumentException("Visual overlap regions may not exceed 30 seconds.");
        var selection = VisualConditioningResolver.SelectVisual(revision, source, request.SpeakerId, request.Region, VisualConditioningKind.MouthFrames);
        if (selection.Status != VisualConditioningSelectionStatus.EvidenceSelected || selection.TrackId != request.TrackId)
            throw new InvalidOperationException("Reviewed track lacks complete mouth-frame evidence for the requested region.");
        var track = revision.Map.Tracks.Single(t => t.Id == request.TrackId);
        var stager = Services.GetRequiredService<IVisualConditioningFrameStager>();
        await using var lease = await stager.StageAsync(new(source, revision.Id, request.SpeakerId, request.Region, request.Region.Start, VisualConditioningKind.MouthFrames), cancellationToken).ConfigureAwait(false);
        if (lease.TrackId != request.TrackId || lease.RevisionId != revision.Id || lease.Kind != VisualConditioningKind.MouthFrames || lease.Frames.Count != selection.Artifacts.Length)
            throw new InvalidDataException("Mouth conditioning lease does not match reviewed source evidence.");
        var target = await lease.CreateMouthOverlapTargetAsync(cancellationToken).ConfigureAwait(false);
        if (target.SpeakerId != request.SpeakerId || target.VisualTrackId != request.TrackId || target.MouthFrames?.Count != lease.Frames.Count)
            throw new InvalidDataException("Mouth conditioning target identity or coverage changed.");

        string root = Path.Join(ProjectRootPath, "artifacts", "regional-overlap");
        string id = Guid.NewGuid().ToString("N");
        string pending = Path.Join(root, "." + id + ".pending"), output = Path.Join(root, id);
        Directory.CreateDirectory(pending);
        try
        {
            const string inputName = "input.wav", candidateName = "candidate.wav";
            string input = Path.Join(pending, inputName), candidate = Path.Join(pending, candidateName);
            var decoder = Services.GetRequiredService<IRegionalSourceAudioDecoder>();
            var audio = await decoder.DecodeRegionAsync(media.SourceFilePath, source, request.Region, input, cancellationToken).ConfigureAwait(false);
            if (audio.StartSample48Khz != sampleRange.Start || audio.EndSample48Khz != sampleRange.End || audio.SampleCount48Khz % 3 != 0)
                throw new InvalidDataException("Original audio must cover the exact mouth-frame region and native 16 kHz clock.");
            await VerifyOverlapEvidenceAsync(revision, lease, media.SourceFilePath, input, audio, decoder, cancellationToken).ConfigureAwait(false);
            var engine = Services.GetRequiredService<IOverlapRescueEngine>();
            var (preferred, required) = await ResolveExplicitOverlapProviderAsync(cancellationToken).ConfigureAwait(false);
            double startSeconds = (double)(request.Region.Start - source.OriginPts) * source.TimeBaseNumerator / source.TimeBaseDenominator;
            double endSeconds = (double)(request.Region.End - source.OriginPts) * source.TimeBaseNumerator / source.TimeBaseDenominator;
            var engineRequest = new OverlapRescueRequest(input, candidate, string.Empty, startSeconds, endSeconds, resolved.Alias,
                PreferredExecutionProvider: preferred is { } provider ? RuntimeModelRequestFactory.FormatExecutionProviderLabel(provider) : null,
                RequirePreferredExecutionProvider: required, PreferredModelVariantAlias: variant)
            { Sources = [new(0, candidate, target)], RequiredModelId = resolved.Entry.ModelId };
            long started = Stopwatch.GetTimestamp();
            var result = await engine.RescueAsync(engineRequest, progress, cancellationToken).ConfigureAwait(false);
            TimeSpan elapsed = Stopwatch.GetElapsedTime(started);
            var outcome = result.GetCandidateOutcomes(engineRequest.GetSources()).Single();
            if (outcome.Status != OverlapRescueCandidateStatus.Completed)
                throw new InvalidOperationException("Visual overlap candidate skipped: " + (outcome.Reason ?? "No usable output."));
            var runtime = (engine as IStageRuntimeExecutionReporter)?.LastExecutionSummary;
            long count = audio.SampleCount48Khz / 3;
            if (runtime is null || !string.Equals(runtime.ModelId, resolved.Entry.ModelId, StringComparison.OrdinalIgnoreCase) ||
                !string.Equals(runtime.ModelVariant, variant, StringComparison.OrdinalIgnoreCase) || string.IsNullOrWhiteSpace(runtime.SelectedProvider) || result.Metadata is not { } metadata ||
                !metadata.TryGetValue("model_sha256", out string? modelHash) || string.IsNullOrWhiteSpace(modelHash) || !SameRegionalHash(resolved.Entry.Sha256, modelHash) ||
                result.SampleRate != 16000 || result.ChannelCount != 1 || result.PermutationWarning || Math.Abs(result.DurationSeconds - (count / 16000d)) > 1e-9)
                throw new InvalidDataException("Visual rescue lacks exact model, provider or output-clock evidence.");
            string candidateHash = await decoder.VerifyCandidateWaveAsync(candidate, 16000, count, cancellationToken).ConfigureAwait(false);
            await VerifyOverlapEvidenceAsync(revision, lease, media.SourceFilePath, input, audio, decoder, cancellationToken).ConfigureAwait(false);
            var receipt = new ReviewedVisualOverlapResult(output, request, source, RecordHash(revision), RecordHash(track), selection.Artifacts,
                audio, modelHash, runtime, metadata, new(inputName, audio.Sha256), new(candidateName, candidateHash), 16000, count, elapsed);
            await File.WriteAllBytesAsync(Path.Join(pending, "receipt.json"), JsonSerializer.SerializeToUtf8Bytes(receipt), cancellationToken).ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();
            Directory.Move(pending, output);
            return receipt;
        }
        finally { if (Directory.Exists(pending)) Directory.Delete(pending, recursive: true); }
    }

    private async Task VerifyOverlapEvidenceAsync(VisualMapRevision revision, IVisualConditioningFrameLease lease, string sourcePath,
        string input, RegionalSourceAudioReceipt audio, IRegionalSourceAudioDecoder decoder, CancellationToken token)
    {
        var source = revision.Map.Source;
        if (await VisualMaps.GetCurrentIdAsync(source.ProjectId, source.MediaAssetId, token).ConfigureAwait(false) != revision.Id)
            throw new InvalidOperationException("Reviewed visual map changed during overlap rescue.");
        if (!SameRegionalHash(audio.Sha256, await decoder.VerifyRegionWaveAsync(input, audio.SampleCount48Khz, token).ConfigureAwait(false)))
            throw new InvalidDataException("Regional input wave changed.");
        foreach (var frame in lease.Frames)
        {
            await using var file = File.OpenRead(frame.Path);
            if (!SameRegionalHash(frame.Sha256, Convert.ToHexString(await SHA256.HashDataAsync(file, token).ConfigureAwait(false))))
                throw new InvalidDataException("Staged mouth frame changed.");
        }
        await using var original = File.OpenRead(sourcePath);
        if (!SameRegionalHash(source.Sha256, Convert.ToHexString(await SHA256.HashDataAsync(original, token).ConfigureAwait(false))))
            throw new InvalidDataException("Original source changed.");
    }
}
