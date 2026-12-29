namespace Trackdub.Domain;

public enum NvidiaGpuArchitectureBucket
{
    Unknown = 0,
    Turing,
    Ampere,
    Ada,
    Blackwell
}

public static class NvidiaGpuArchitectureClassifier
{
    public static NvidiaGpuArchitectureBucket ClassifyFromGpuDescription(string? gpuDescription)
    {
        if (string.IsNullOrWhiteSpace(gpuDescription))
        {
            return NvidiaGpuArchitectureBucket.Unknown;
        }

        return ClassifyFromName(gpuDescription);
    }

    public static NvidiaGpuArchitectureBucket ClassifyFromName(string gpuName)
    {
        if (gpuName.Contains("Ada", StringComparison.OrdinalIgnoreCase))
        {
            return NvidiaGpuArchitectureBucket.Ada;
        }

        if (gpuName.Contains("Quadro", StringComparison.OrdinalIgnoreCase))
        {
            return NvidiaGpuArchitectureBucket.Turing;
        }

        if (gpuName.Contains("RTX 50", StringComparison.OrdinalIgnoreCase) ||
            gpuName.Contains("Blackwell", StringComparison.OrdinalIgnoreCase) ||
            gpuName.Contains("B200", StringComparison.OrdinalIgnoreCase) ||
            gpuName.Contains("GB200", StringComparison.OrdinalIgnoreCase))
        {
            return NvidiaGpuArchitectureBucket.Blackwell;
        }

        if (gpuName.Contains("RTX 40", StringComparison.OrdinalIgnoreCase) ||
            gpuName.Contains("L40", StringComparison.OrdinalIgnoreCase))
        {
            return NvidiaGpuArchitectureBucket.Ada;
        }

        // RTX A-series workstation cards (A2000..A6000) and the A10/A16/A30/A40/A100 data-center
        // cards are Ampere even though their names carry no "RTX 30" marker.
        if (gpuName.Contains("RTX 30", StringComparison.OrdinalIgnoreCase) ||
            gpuName.Contains("RTX A", StringComparison.OrdinalIgnoreCase) ||
            gpuName.Contains("A100", StringComparison.OrdinalIgnoreCase) ||
            gpuName.Contains("A40", StringComparison.OrdinalIgnoreCase) ||
            gpuName.Contains("A30", StringComparison.OrdinalIgnoreCase) ||
            gpuName.Contains("A16", StringComparison.OrdinalIgnoreCase) ||
            gpuName.Contains("A10", StringComparison.OrdinalIgnoreCase) ||
            gpuName.Contains("Ampere", StringComparison.OrdinalIgnoreCase))
        {
            return NvidiaGpuArchitectureBucket.Ampere;
        }

        if (gpuName.Contains("NVIDIA", StringComparison.OrdinalIgnoreCase) ||
            gpuName.Contains("GeForce", StringComparison.OrdinalIgnoreCase))
        {
            return NvidiaGpuArchitectureBucket.Turing;
        }

        return NvidiaGpuArchitectureBucket.Unknown;
    }

    public static string ToAfxArchitectureBucket(NvidiaGpuArchitectureBucket architecture) =>
        architecture switch
        {
            NvidiaGpuArchitectureBucket.Blackwell => "blackwell",
            NvidiaGpuArchitectureBucket.Ada => "ada",
            NvidiaGpuArchitectureBucket.Ampere => "ampere",
            NvidiaGpuArchitectureBucket.Turing => "turing",
            _ => "unsupported"
        };
}
