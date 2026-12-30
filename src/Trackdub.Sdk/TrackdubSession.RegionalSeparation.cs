using System.Collections.Immutable;
using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text.Json;
using Microsoft.Extensions.DependencyInjection;
using Trackdub.Application.SemanticPrompts;
using Trackdub.Application.Transcripts;
using Trackdub.Contracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Contracts.SemanticPrompts;
using Trackdub.Domain;
using Trackdub.Domain.SemanticPrompts;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Sdk;

public enum RegionalSeparationConditioning
{
    Combined,
    GenericText,
    SemanticText,
    VisualOnly,
    CombinedWithAnchors
}

public sealed record RegionalSeparationRequest(
    Guid RevisionId, Guid SpeakerId, Guid TrackId, VisualInterval Region, long FramePts,
    RegionalSeparationConditioning Conditioning = RegionalSeparationConditioning.Combined,
    SemanticAnchorAudioClockEvidence? AnchorEvidence = null, VisualInterval? SemanticAudioRange = null);

public sealed record RegionalSeparationWave(string FileName, string Sha256);

public sealed record RegionalSeparationResult(
    string OutputDirectory, RegionalSeparationRequest Request, VisualSourceKey Source, string MapSha256,
    string TrackSha256, ImmutableArray<VisualConditioningArtifact> Masks, SemanticPromptInputReceipt SemanticInputs,
    RegionalSourceAudioReceipt Audio, string? PromptText, StemSeparationTemporalPrompt? TemporalPrompt,
    SemanticTargetDescription? SemanticTarget, ImmutableArray<string> SemanticFallbackReasons,
    string ModelSha256, StageRuntimeExecutionSummary Runtime, IReadOnlyDictionary<string, string> RuntimeMetadata,
    RegionalSeparationWave Input, RegionalSeparationWave Target, RegionalSeparationWave NativeResidual,
    TimeSpan SeparationElapsed);

public sealed partial class TrackdubSession
{
    private const string RegionalSeparationModel = "sam-audio-small-tv-onnx";
    private const string RegionalSeparationModelId = "tonythethompson/" + RegionalSeparationModel;

    /// <summary>Runs explicit source-aligned separation and publishes the input, target, residual and receipt
    /// in a new project artifact directory. The result does not confer video synthesis permissions.</summary>
    public async Task<RegionalSeparationResult> SeparateReviewedRegionAsync(RegionalSeparationRequest request,
        IProgress<StemSeparationProgress>? progress = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (!Enum.IsDefined(request.Conditioning) ||
            (request.Conditioning == RegionalSeparationConditioning.CombinedWithAnchors) != (request.AnchorEvidence is not null))
            throw new ArgumentException("Choose a supported conditioning mode and supply independent evidence only for the anchor run.");
        if (request.AnchorEvidence is { } anchorEvidence &&
            (anchorEvidence.Turns is null || anchorEvidence.SpeechRegions is null ||
             anchorEvidence.Turns.Any(static turn => turn is null) ||
             anchorEvidence.SpeechRegions.Any(static region => region is null)))
            throw new ArgumentException("Anchor evidence contains a null diarization turn or speech region.");

        var semanticRange = request.SemanticAudioRange ?? request.Region;
        if (!semanticRange.Contains(request.Region))
            throw new ArgumentException("Semantic audio context must contain the entire separation region.");

        var providerPreference = await ResolveRegionalExecutionProviderAsync(cancellationToken).ConfigureAwait(false);
        await using var staged = await StageCurrentNativeSemanticPromptAsync(request.RevisionId, request.SpeakerId,
            request.TrackId, request.Region, request.FramePts, semanticRange, cancellationToken).ConfigureAwait(false);
        var source = staged.Revision.Map.Source;
        var track = staged.Revision.Map.Tracks.Single(x => x.Id == request.TrackId);
        ValidateRegionalMasks(staged, request.Region);

        string root = Path.Join(ProjectRootPath, "artifacts", "regional-separation");
        string id = Guid.NewGuid().ToString("N");
        string pending = Path.Join(root, "." + id + ".pending");
        string output = Path.Join(root, id);
        Directory.CreateDirectory(pending);
        try
        {
            const string inputName = "input.wav", targetName = "target.wav", residualName = "native-residual.wav";
            string inputPath = Path.Join(pending, inputName);
            string targetPath = Path.Join(pending, targetName);
            string residualPath = Path.Join(pending, residualName);
            var decoder = Services.GetRequiredService<IRegionalSourceAudioDecoder>();
            var audio = await decoder.DecodeRegionAsync(staged.SourcePath, source, request.Region, inputPath,
                cancellationToken).ConfigureAwait(false);
            var prompt = CreateRegionalPrompt(request, staged, audio);
            await VerifyRegionalEvidenceAsync(staged, inputPath, audio, decoder, cancellationToken).ConfigureAwait(false);

            var engine = Services.GetRequiredService<IStemSeparationEngine>();
            long started = Stopwatch.GetTimestamp();
            var result = await engine.SeparateAsync(new(inputPath, targetPath, residualPath,
                PreferredModelAlias: RegionalSeparationModel,
                PreferredExecutionProvider: providerPreference.PreferredProvider,
                RequirePreferredExecutionProvider: providerPreference.RequirePreferredProvider,
                Prompt: prompt, RequireVerifiedModelIntegrity: true),
                progress, cancellationToken).ConfigureAwait(false);
            TimeSpan elapsed = Stopwatch.GetElapsedTime(started);
            var runtime = (engine as IStageRuntimeExecutionReporter)?.LastExecutionSummary;
            if (runtime is null || !string.Equals(runtime.ModelId, RegionalSeparationModelId, StringComparison.OrdinalIgnoreCase) ||
                string.IsNullOrWhiteSpace(runtime.SelectedProvider) || result.Metadata is not { } metadata ||
                !metadata.TryGetValue("model_sha256", out string? modelHash) || modelHash.Length != 64 ||
                !modelHash.All(char.IsAsciiHexDigit) ||
                !metadata.TryGetValue("residual_semantics", out string? residual) || residual != "native-residual" ||
                result.SampleRate != 48000 || result.ChannelCount != 1 ||
                Math.Abs(result.DurationSeconds - (audio.SampleCount48Khz / 48000d)) > 1e-9d)
                throw new InvalidDataException("The separation result lacks verified Small TV execution or exact residual evidence.");
            if (providerPreference.RequirePreferredProvider && providerPreference.PreferredProvider is not null &&
                !string.Equals(runtime.SelectedProvider, providerPreference.PreferredProvider, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException("The separation result does not use the required execution provider.");

            string targetHash = await decoder.VerifyRegionWaveAsync(targetPath, audio.SampleCount48Khz, cancellationToken).ConfigureAwait(false);
            string residualHash = await decoder.VerifyRegionWaveAsync(residualPath, audio.SampleCount48Khz, cancellationToken).ConfigureAwait(false);
            await VerifyRegionalEvidenceAsync(staged, inputPath, audio, decoder, cancellationToken).ConfigureAwait(false);

            string? resultPromptText = request.Conditioning is RegionalSeparationConditioning.VisualOnly ? null : prompt.Text;
            var receipt = new RegionalSeparationResult(output, request, source, RecordHash(staged.Revision),
                RecordHash(track), staged.Masks, staged.Inputs, audio, resultPromptText, prompt.Temporal, staged.Target,
                staged.FallbackReasons, modelHash, runtime,
                metadata, new(inputName, audio.Sha256), new(targetName, targetHash), new(residualName, residualHash), elapsed);
            await File.WriteAllBytesAsync(Path.Join(pending, "receipt.json"),
                JsonSerializer.SerializeToUtf8Bytes(receipt), cancellationToken).ConfigureAwait(false);
            cancellationToken.ThrowIfCancellationRequested();
            Directory.Move(pending, output);
            return receipt;
        }
        finally
        {
            if (Directory.Exists(pending)) Directory.Delete(pending, recursive: true);
        }
    }

    private async Task<(string? PreferredProvider, bool RequirePreferredProvider)> ResolveRegionalExecutionProviderAsync(
        CancellationToken cancellationToken)
    {
        StudioSettings settings = await Services.GetRequiredService<IStudioSettingsService>()
            .LoadAsync(cancellationToken).ConfigureAwait(false);
        RuntimeModelRequestOptions options = RuntimeModelRequestFactory.CreateOptions(
            RuntimeModelRequestFactory.CreateSelectionsFromSettings(settings));
        ExecutionProviderKind? preferred = RuntimeModelRequestFactory.ResolvePreferredExecutionProvider(
            options, RuntimeStage.Separation);
        return (preferred is { } kind ? RuntimeModelRequestFactory.FormatExecutionProviderLabel(kind) : null,
            RuntimeModelRequestFactory.IsPreferredExecutionProviderRequired(options, RuntimeStage.Separation));
    }

    private static StemSeparationPrompt CreateRegionalPrompt(RegionalSeparationRequest request,
        CurrentNativeSemanticPromptLease staged, RegionalSourceAudioReceipt audio)
    {
        var prompt = staged.Prompt;
        if (request.Conditioning is RegionalSeparationConditioning.GenericText) return new("speech");
        if (request.Conditioning is RegionalSeparationConditioning.VisualOnly) return new(Text: string.Empty, Video: prompt.Video);

        if (staged.Target is null || string.IsNullOrWhiteSpace(prompt.Text) || prompt.Text == "speech")
            throw new InvalidOperationException("Aligned Florence/CED text is unavailable: " + string.Join(", ", staged.FallbackReasons));
        if (request.Conditioning is RegionalSeparationConditioning.SemanticText) return new(prompt.Text);
        if (request.AnchorEvidence is not { } evidence) return prompt;

        if (evidence.SpeakerId != request.SpeakerId || evidence.AudioSourceRange != request.Region ||
            evidence.SampleCount48Khz != audio.SampleCount48Khz || !SameRegionalHash(evidence.SourceAudioSha256, audio.Sha256))
            throw new InvalidDataException("Independent anchor evidence belongs to a different speaker or audio clock.");
        var temporal = SemanticTemporalAnchorPlanner.PlanFromAudioClock(staged.Revision, evidence);
        if (temporal.Spans.Count == 0)
            throw new InvalidOperationException("Independent audio and reviewed activity do not support an anchor in this region.");
        return prompt with { Temporal = temporal };
    }

    private static void ValidateRegionalMasks(CurrentNativeSemanticPromptLease staged, VisualInterval region)
    {
        if (staged.Prompt.Video is not { } video || video.Frames.Count == 0 || staged.Masks.Length != staged.Frames.Count ||
            staged.Frames.Count != video.Frames.Count)
            throw new InvalidDataException("The reviewed region requires a complete mask prompt.");
        var source = staged.Revision.Map.Source;
        long previousPts = -1;
        for (int i = 0; i < staged.Masks.Length; i++)
        {
            var mask = staged.Masks[i];
            var frame = staged.Frames[i];
            string[] provenance = mask.ProducerVersion.Split(';');
            if (mask.ModelSha256 is not { Length: 64 } hash || !hash.All(char.IsAsciiHexDigit) ||
                !provenance[0].Contains("sam3", StringComparison.OrdinalIgnoreCase) ||
                !TryReadMaskSourcePts(provenance, out long originalPts) || originalPts <= previousPts ||
                mask.Range.Start < region.Start || mask.Range.End > region.End ||
                originalPts < source.OriginPts || (Int128)originalPts - source.OriginPts >= source.DurationPts ||
                Int128.Abs((Int128)originalPts - mask.Range.Start) > (mask.Range.End - mask.Range.Start) / 2 ||
                mask.Range.Start != frame.SourcePts || !SameRegionalHash(mask.Sha256, frame.Sha256) ||
                video.Frames[i].PixelsPath != frame.Path || video.Frames[i].TimestampSeconds != frame.RegionTimestampSeconds)
                throw new InvalidDataException("Expected verified SAM3 mask provenance for the selected track and exact frame.");
            previousPts = originalPts;
        }
    }

    private static bool TryReadMaskSourcePts(string[] provenance, out long pts)
    {
        const string ptsPrefix = "frame-pts=";
        const string digestPrefix = "source-pts-sha256=";
        pts = -1;
        if (provenance.Length < 3 || !provenance[^2].StartsWith(digestPrefix, StringComparison.Ordinal) ||
            provenance[^2].Length != digestPrefix.Length + 64 ||
            !provenance[^2][digestPrefix.Length..].All(char.IsAsciiHexDigitLower) ||
            !provenance[^1].StartsWith(ptsPrefix, StringComparison.Ordinal))
            return false;
        return long.TryParse(provenance[^1].AsSpan(ptsPrefix.Length), NumberStyles.None, CultureInfo.InvariantCulture, out pts);
    }

    private async Task VerifyRegionalEvidenceAsync(CurrentNativeSemanticPromptLease staged, string inputPath,
        RegionalSourceAudioReceipt audio, IRegionalSourceAudioDecoder decoder, CancellationToken cancellationToken)
    {
        var source = staged.Revision.Map.Source;
        if (await VisualMaps.GetCurrentIdAsync(source.ProjectId, source.MediaAssetId, cancellationToken).ConfigureAwait(false) != staged.Revision.Id)
            throw new InvalidOperationException("The reviewed map changed during regional separation.");
        if (!SameRegionalHash(audio.Sha256, await decoder.VerifyRegionWaveAsync(inputPath, audio.SampleCount48Khz,
            cancellationToken).ConfigureAwait(false)))
            throw new InvalidDataException("The regional input wave changed.");
        foreach (var frame in staged.Frames)
        {
            await using var file = File.OpenRead(frame.Path);
            if (!SameRegionalHash(frame.Sha256, Convert.ToHexString(await SHA256.HashDataAsync(file, cancellationToken).ConfigureAwait(false))))
                throw new InvalidDataException("A staged regional mask changed.");
        }
        await using var original = File.OpenRead(staged.SourcePath);
        if (!SameRegionalHash(source.Sha256, Convert.ToHexString(await SHA256.HashDataAsync(original, cancellationToken).ConfigureAwait(false))))
            throw new InvalidDataException("The original source changed.");
    }

    private static string RecordHash<T>(T value) =>
        Convert.ToHexString(SHA256.HashData(JsonSerializer.SerializeToUtf8Bytes(value)));

    private static bool SameRegionalHash(string? expected, string actual) =>
        string.Equals(expected, actual, StringComparison.OrdinalIgnoreCase);
}
