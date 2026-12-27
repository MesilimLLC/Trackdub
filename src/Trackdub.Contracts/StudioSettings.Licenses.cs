namespace Trackdub.Contracts;

public sealed partial record StudioSettings
{
    /// <summary>
    /// License flags that hosts must carry forward from the live persisted settings when
    /// saving a snapshot taken earlier (for example a settings dialog opened before the CLI
    /// ran <c>providers ... install --accept-license</c>). The dialog never edits these.
    /// </summary>
    /// <remarks>
    /// <c>NvidiaAfxLicenseAccepted</c> is deliberately excluded: the desktop Settings dialog
    /// edits it directly, so the dialog value is authoritative on save. Every new
    /// <c>*LicenseAccepted</c> flag must be added here or to the dialog-owned list in
    /// <c>StudioSettingsLicenseFlagsTests</c>; that test fails otherwise. Every name listed here
    /// must also be copied in <see cref="WithExternallyAcceptedLicensesFrom"/>, which the same
    /// test checks.
    /// </remarks>
    public static IReadOnlyList<string> ExternallyAcceptedLicenseFlagNames { get; } =
    [
        nameof(AmdRyzenAiLicenseAccepted),
        nameof(AmdGpuLicenseAccepted),
        nameof(NvidiaTensorRtRtxLicenseAccepted),
        nameof(IntelOpenVinoLicenseAccepted),
        nameof(QualcommQnnLicenseAccepted),
        nameof(NvidiaRuntimeLicenseAccepted),
        nameof(MaxineLipSyncLicenseAccepted),
    ];

    /// <summary>
    /// Returns a copy of these settings with every externally accepted license flag
    /// (see <see cref="ExternallyAcceptedLicenseFlagNames"/>) taken from <paramref name="live"/>.
    /// </summary>
    public StudioSettings WithExternallyAcceptedLicensesFrom(StudioSettings live)
    {
        ArgumentNullException.ThrowIfNull(live);
        return this with
        {
            AmdRyzenAiLicenseAccepted = live.AmdRyzenAiLicenseAccepted,
            AmdGpuLicenseAccepted = live.AmdGpuLicenseAccepted,
            NvidiaTensorRtRtxLicenseAccepted = live.NvidiaTensorRtRtxLicenseAccepted,
            IntelOpenVinoLicenseAccepted = live.IntelOpenVinoLicenseAccepted,
            QualcommQnnLicenseAccepted = live.QualcommQnnLicenseAccepted,
            NvidiaRuntimeLicenseAccepted = live.NvidiaRuntimeLicenseAccepted,
            MaxineLipSyncLicenseAccepted = live.MaxineLipSyncLicenseAccepted,
        };
    }

    /// <summary>Whether the named catalog license flag is set; false for an unknown flag name.</summary>
    public bool IsLicenseAccepted(string flagName) => flagName switch
    {
        nameof(NvidiaAfxLicenseAccepted) => NvidiaAfxLicenseAccepted,
        nameof(MaxineLipSyncLicenseAccepted) => MaxineLipSyncLicenseAccepted,
        _ => false,
    };

    /// <summary>
    /// Sets the named catalog license flag. Returns false for an unknown flag name.
    /// </summary>
    public bool TryAcceptLicense(string flagName, out StudioSettings accepted)
    {
        switch (flagName)
        {
            case nameof(NvidiaAfxLicenseAccepted):
                accepted = this with { NvidiaAfxLicenseAccepted = true };
                return true;
            case nameof(MaxineLipSyncLicenseAccepted):
                accepted = this with { MaxineLipSyncLicenseAccepted = true };
                return true;
            default:
                accepted = this;
                return false;
        }
    }
}
