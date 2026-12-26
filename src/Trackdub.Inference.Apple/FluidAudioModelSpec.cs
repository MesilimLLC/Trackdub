namespace Trackdub.Inference.Apple;

public sealed record FluidAudioComponentLicense(
    string ComponentId,
    string License,
    bool CommercialAllowed,
    bool RequiresAttribution,
    bool LicenseVerified,
    string Notes);

/// <summary>
/// Pinned FluidAudio package, CoreML model repository, and license-governance metadata.
/// CampPlus is explicitly excluded due to unknown/other license terms, and Sortformer
/// retains an unresolved CC-BY-4.0 vs NVIDIA Open Model License discrepancy until legal review.
/// </summary>
public static class FluidAudioModelSpec
{
    public const string PackageUrl = "https://github.com/FluidInference/FluidAudio.git";
    public const string PackageRevision = AppleWorkerConstants.FluidAudioPackageRevision;
    public const string ModelRepo = AppleWorkerConstants.FluidAudioModelRepo;
    public const string ModelRevision = AppleWorkerConstants.FluidAudioModelRevision;
    public const string ProvenanceUrl = "https://huggingface.co/FluidInference/speaker-diarization-coreml";

    /// <summary>
    /// Unknown-license model components remain blocked and must never be shipped or qualified.
    /// </summary>
    public static IReadOnlyList<string> ExcludedModels { get; } = ["campplus"];

    public static IReadOnlyList<FluidAudioComponentLicense> ComponentLicenses { get; } =
    [
        new FluidAudioComponentLicense(
            ComponentId: "pyannote-segmentation-3.0",
            License: "MIT (upstream) / CoreML bundle unverified",
            CommercialAllowed: false,
            RequiresAttribution: false,
            LicenseVerified: false,
            Notes: "Upstream pyannote/segmentation-3.0 is MIT, but FluidInference/speaker-diarization-coreml NOTICE.md excludes pyannote_segmentation.mlmodelc from its license-scope confirmation pending legal review."),
        new FluidAudioComponentLicense(
            ComponentId: "wespeaker-voxceleb-resnet34-LM",
            License: "CC-BY-4.0 (upstream) / CoreML bundle unverified",
            CommercialAllowed: false,
            RequiresAttribution: true,
            LicenseVerified: false,
            Notes: "Upstream WeSpeaker is CC-BY-4.0, but FluidInference/speaker-diarization-coreml NOTICE.md excludes wespeaker_v2.mlmodelc from its license-scope confirmation pending legal review."),
        new FluidAudioComponentLicense(
            ComponentId: "sortformer-coreml",
            License: "CC-BY-4.0 (CoreML card) / NVIDIA-Open-Model-License (ONNX)",
            CommercialAllowed: false,
            RequiresAttribution: true,
            LicenseVerified: false,
            Notes: "Unresolved license discrepancy between CoreML model card and upstream NVIDIA ONNX license; blocked from commercial qualification until legal review."),
    ];

    public const bool HasUnresolvedLicenseDiscrepancy = true;
    public const bool IsCommercialAllowed = false;
    public const bool RequiresAttribution = true;
    public const string AggregateLicenseSummary = "Upstream MIT + CC-BY-4.0 (CoreML bundle provenance/license unverified; Sortformer license discrepancy unresolved)";

    public static bool IsExcludedModelPath(string? pathOrName)
    {
        if (string.IsNullOrWhiteSpace(pathOrName))
        {
            return false;
        }

        return ExcludedModels.Any(token =>
            pathOrName.Contains(token, StringComparison.OrdinalIgnoreCase));
    }

    public static string NormalizeComputeUnits(string? requestedAcceleration)
    {
        if (string.IsNullOrWhiteSpace(requestedAcceleration))
        {
            return "automatic";
        }

        return requestedAcceleration.Trim().ToLowerInvariant() switch
        {
            "ane" or "npu" => "ane",
            "gpu" => "gpu",
            "cpu" => "cpu",
            _ => "automatic",
        };
    }
}
