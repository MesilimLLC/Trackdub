using Trackdub.Contracts;
using Trackdub.Contracts.Licensing;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.DeepFilterNet;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Composition.DeepFilterNet;

// DeepFilterNet3 is the shipping speech enhancement backend. NVIDIA AFX is registered as a
// stub (see NvidiaAfxIntegration.IsStubbed()) and must not be treated as ready. When DeepFilterNet
// is not cached the stage is skipped (RequiredModelNotAvailableException) and downstream stages
// use the mix: the ffmpeg denoise/speechnorm chain flagged music as speech for VAD and hurt ASR,
// so it is not a safe fallback.
internal sealed class ResolvingSpeechAudioEnhancementService(
    BundledModelManifestRegistry? registry,
    IModelCacheInventory? modelCacheInventory) : ISpeechAudioEnhancementService
{
    public async Task<SpeechAudioEnhancementResult> EnhanceAsync(
        SpeechAudioEnhancementRequest request,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        DeepFilterNetModelPaths? paths = await DeepFilterNetModelPaths
            .TryResolveAsync(registry, modelCacheInventory, cancellationToken)
            .ConfigureAwait(false);
        if (paths is null || !paths.AllFilesExist())
        {
            throw new RequiredModelNotAvailableException(
                "Rikorose/DeepFilterNet3",
                paths?.RootDirectory ?? string.Empty);
        }

        // Hardware selection arrives on the request options (per-run pin from the
        // generation stage, or the settings-derived override/global preference the
        // stage handler resolved). No preference keeps the historical CPU path.
        ExecutionProviderKind? preferred = request.Options?.PreferredExecutionProvider;
        if (preferred is { } kind && !Enum.IsDefined(kind))
        {
            preferred = null;
        }

        bool requirePreferred = preferred is not null
            && request.Options?.RequirePreferredExecutionProvider == true;

        return await new DeepFilterNetEnhancementEngine(
                paths,
                provider: preferred ?? ExecutionProviderKind.Cpu,
                requirePreferredProvider: requirePreferred,
                hasExplicitProviderPreference: preferred is not null)
            .EnhanceAsync(request, cancellationToken)
            .ConfigureAwait(false);
    }
}
