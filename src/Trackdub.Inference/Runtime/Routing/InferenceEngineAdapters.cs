using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Runtime.Routing;

public interface IInferenceEngineAdapter
{
    string EngineFamily { get; }
}

public interface ISpeechRegionDetectorAdapter : IInferenceEngineAdapter, ISpeechRegionDetector
{
    Task<IReadOnlyList<SpeechRegion>> DetectAsync(
        SpeechRegionDetectionRequest request,
        StageRuntimePlan plan,
        CancellationToken cancellationToken);
}

public interface IAudioTranscriptionEngineAdapter : IInferenceEngineAdapter, IAudioTranscriptionEngine
{
    Task<IReadOnlyList<RecognizedTranscriptSegment>> TranscribeAsync(
        AudioTranscriptionRequest request,
        StageRuntimePlan plan,
        CancellationToken cancellationToken);
}

public interface ISpeakerDiarizationEngineAdapter : IInferenceEngineAdapter, ISpeakerDiarizationEngine
{
    Task<IReadOnlyList<DiarizedSpeakerTurn>> DiarizeAsync(
        SpeakerDiarizationRequest request,
        StageRuntimePlan plan,
        CancellationToken cancellationToken);

    async Task<DiarizationWithActivity> DiarizeWithActivityAsync(
        SpeakerDiarizationRequest request, StageRuntimePlan plan, CancellationToken cancellationToken) =>
        new(await DiarizeAsync(request, plan, cancellationToken).ConfigureAwait(false), null);
}

public interface IStemSeparationEngineAdapter : IInferenceEngineAdapter, IStemSeparationEngine
{
    Task<StemSeparationResult> SeparateAsync(
        StemSeparationRequest request,
        StageRuntimePlan plan,
        IProgress<StemSeparationProgress>? progress,
        CancellationToken cancellationToken);
}

public interface IOverlapRescueEngineAdapter : IInferenceEngineAdapter, IOverlapRescueEngine
{
    Task<OverlapRescueResult> RescueAsync(
        OverlapRescueRequest request,
        StageRuntimePlan plan,
        IProgress<OverlapRescueProgress>? progress,
        CancellationToken cancellationToken);
}

public interface ITranslationEngineAdapter : IInferenceEngineAdapter, ITranslationEngine
{
}

/// <summary>
/// Optional streaming translation capability for local adapters, consumed only when the
/// caller explicitly opts in — batch translation remains the default. Emits one finalized
/// translated segment at a time; implementations must dispose their exclusive model/session
/// lease before each yield so a consumer holding backpressure holds no native resource.
/// </summary>
public interface IStreamingTranslationEngineAdapter : ITranslationEngineAdapter, IStreamingTranslationEngine
{
}

public interface ITextRefinementEngineAdapter : IInferenceEngineAdapter, ITextRefinementEngine
{
    new string EngineFamily { get; }
}

public interface ITextCondensationEngineAdapter : IInferenceEngineAdapter, ITextCondensationEngine
{
    new string EngineFamily { get; }
}

public interface ITtsEngineAdapter : IInferenceEngineAdapter, ITtsEngine
{
    Task<TtsSynthesisResult> SynthesizeAsync(
        TtsSynthesisRequest request,
        StageRuntimePlan plan,
        CancellationToken cancellationToken);
}
