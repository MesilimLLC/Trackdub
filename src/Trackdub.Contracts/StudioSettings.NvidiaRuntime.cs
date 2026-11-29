namespace Trackdub.Contracts;

public sealed partial record StudioSettings
{
    /// <summary>
    /// User accepted the NVIDIA CUDA / cuDNN / TensorRT redistributable license for the
    /// user-local NVIDIA runtime stack install. Separate from the TensorRT RTX EP license.
    /// Declared as an init property, not a positional parameter, so the primary constructor
    /// does not grow further.
    /// </summary>
    public bool NvidiaRuntimeLicenseAccepted { get; init; }
}
