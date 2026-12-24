using Trackdub.Contracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain;
using Trackdub.Domain.LipSynthesis;

namespace Trackdub.Composition.Tests.LipSynthesis;

internal sealed class StubFaceDetector(Func<bool> isInstalled) : IFaceDetector
{
    public bool IsAvailable => isInstalled();

    public Task<FaceDetectionResult> DetectPrimaryFaceAsync(FaceAnalysisRequest request, CancellationToken cancellationToken) =>
        throw new NotSupportedException();
}

internal sealed class StubFaceLandmarkProvider(Func<bool> isInstalled) : IFaceLandmarkProvider
{
    public bool IsAvailable => isInstalled();

    public Task<FaceLandmarkResult> DetectLandmarksAsync(FaceAnalysisRequest request, CancellationToken cancellationToken) =>
        throw new NotSupportedException();
}

internal sealed class StubLipSynthesisEngine(string providerId, Func<bool> isInstalled) : ILipSynthesisEngine
{
    public bool IsAvailable => isInstalled();

    public bool IsExperimental => false;

    public string ProviderId => providerId;

    public string ModelId => providerId + "-model";

    public Task<LipSynthesisResult> SynthesizeTurnAsync(LipSynthesisRequest request, CancellationToken cancellationToken) =>
        throw new NotSupportedException();
}
