using Trackdub.Domain;
namespace Trackdub.Infrastructure.Components;

public enum ComponentPackageResolutionFailure
{
    None,
    UnsupportedPlatform,
    NoNvidiaGpu,
    NoPackageForGpu,
}
/// <summary>Outcome of variant resolution: either Libs+Models, or a typed failure.</summary>
public sealed record ComponentPackageResolution(
    ComponentPackageFile? Libs,
    ComponentPackageFile? Models,
    ComponentPackageResolutionFailure Failure,
    IReadOnlyList<int> DetectedSms,
    IReadOnlyList<int> AvailableSms)
{
    public bool IsSuccess => Failure == ComponentPackageResolutionFailure.None;
    public IReadOnlyList<ComponentPackageFile> Packages => IsSuccess ? [Libs!, Models!] : [];
    public string Describe() => Failure switch
    {
        ComponentPackageResolutionFailure.None => "Resolved.",
        ComponentPackageResolutionFailure.UnsupportedPlatform =>
            "No package is published for this operating system / CPU architecture.",
        ComponentPackageResolutionFailure.NoNvidiaGpu =>
            "No NVIDIA GPU compute capability was detected (nvidia-smi unavailable and TRACKDUB_NVIDIA_SM unset).",
        _ => $"No package for detected NVIDIA GPU SM [{string.Join(", ", DetectedSms)}]; " +
            $"available SM for this platform: [{string.Join(", ", AvailableSms)}].",
    };
}
/// <summary>
/// Pure variant resolution. A models package serves only its own SM and the SMs the catalog lists
/// in <c>compatible_sms</c>; there is no guessed fallback to another SM.
/// </summary>
public static class ComponentPackageResolver
{
    public static ComponentPackageResolution Resolve(
        IReadOnlyList<ComponentPackageFile> packages,
        HostPlatform host,
        IReadOnlyList<int> sms)
    {
        ArgumentNullException.ThrowIfNull(packages);
        ArgumentNullException.ThrowIfNull(host);
        ArgumentNullException.ThrowIfNull(sms);
        List<ComponentPackageFile> platform = [.. packages.Where(p =>
            string.Equals(p.Os, host.Os, StringComparison.OrdinalIgnoreCase)
            && string.Equals(p.Arch, host.Arch, StringComparison.OrdinalIgnoreCase))];
        ComponentPackageFile? libs = platform.FirstOrDefault(p => p.Role == ComponentPackageFile.LibsRole);
        if (libs is null)
        {
            return Fail(ComponentPackageResolutionFailure.UnsupportedPlatform, sms, []);
        }
        List<int> available = [.. platform
            .Where(p => p.Role == ComponentPackageFile.ModelsRole && p.Sm.HasValue)
            .SelectMany(p => (p.CompatibleSms ?? []).Prepend(p.Sm!.Value))
            .Distinct()
            .Order()];
        if (sms.Count == 0)
        {
            return Fail(ComponentPackageResolutionFailure.NoNvidiaGpu, sms, available);
        }
        foreach (int sm in sms)
        {
            // Prefer the package built for this SM over one that lists it as compatible.
            ComponentPackageFile? models =
                platform.FirstOrDefault(p => p.Role == ComponentPackageFile.ModelsRole && p.Sm == sm)
                ?? platform.FirstOrDefault(p => p.Role == ComponentPackageFile.ModelsRole && p.Serves(sm));
            if (models is not null)
            {
                return new ComponentPackageResolution(libs, models, ComponentPackageResolutionFailure.None, sms, available);
            }
        }
        return Fail(ComponentPackageResolutionFailure.NoPackageForGpu, sms, available);
    }
    private static ComponentPackageResolution Fail(
        ComponentPackageResolutionFailure failure,
        IReadOnlyList<int> detected,
        IReadOnlyList<int> available) =>
        new(null, null, failure, detected, available);
}
