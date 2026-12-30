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
/// CampPlus is explicitly excluded due to unknown/other license terms, and Sortformer remains excluded pending separate license review.
/// </summary>
public static class FluidAudioModelSpec
{
    public const string PackageUrl = "https://github.com/FluidInference/FluidAudio.git";
    public const string PackageRevision = AppleWorkerConstants.FluidAudioPackageRevision;
    public const string ModelRepo = AppleWorkerConstants.FluidAudioModelRepo;
    public const string ModelRevision = AppleWorkerConstants.FluidAudioModelRevision;
    public const string ProvenanceUrl = "https://huggingface.co/FluidInference/speaker-diarization-coreml/blob/df2625ac79a7ac6b65ad868fee6d80f320da4232/NOTICE.md";

    /// <summary>
    /// Unknown-license model components remain blocked and must never be shipped or qualified.
    /// </summary>
    public static IReadOnlyList<string> ExcludedModels { get; } = ["campplus", "sortformer"];

    public static IReadOnlyList<FluidAudioComponentLicense> ComponentLicenses { get; } =
    [
        new FluidAudioComponentLicense(
            ComponentId: "pyannote-segmentation-3.0",
            License: "MIT",
            CommercialAllowed: true,
            RequiresAttribution: true,
            LicenseVerified: true,
            Notes: "CNRS 2023; current FluidInference NOTICE identifies the unchanged legacy CoreML conversion of pyannote/segmentation-3.0 at e66f3d3b. Retain the MIT notice."),
        new FluidAudioComponentLicense(
            ComponentId: "wespeaker-voxceleb-resnet34-LM",
            License: "CC-BY-4.0",
            CommercialAllowed: true,
            RequiresAttribution: true,
            LicenseVerified: true,
            Notes: "Current FluidInference NOTICE identifies the unchanged legacy wespeaker_v2 conversion of pyannote/wespeaker-voxceleb-resnet34-LM at 837717dd. Attribute WeSpeaker, pyannote and Fluid Inference and indicate CoreML modifications."),
        new FluidAudioComponentLicense(
            ComponentId: "sortformer-coreml",
            License: "CC-BY-4.0 (CoreML card) / NVIDIA-Open-Model-License (ONNX)",
            CommercialAllowed: false,
            RequiresAttribution: true,
            LicenseVerified: false,
            Notes: "Unresolved license discrepancy between CoreML model card and upstream NVIDIA ONNX license; blocked from commercial qualification until legal review."),
    ];

    public const bool HasUnresolvedLicenseDiscrepancy = true;
    public const bool IsCommercialAllowed = true;
    public const bool RequiresAttribution = true;
    public const string AggregateLicenseSummary = "MIT (pyannote segmentation) + CC-BY-4.0 (WeSpeaker embedding); modified CoreML conversions by Fluid Inference. Sortformer and CampPlus excluded.";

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
