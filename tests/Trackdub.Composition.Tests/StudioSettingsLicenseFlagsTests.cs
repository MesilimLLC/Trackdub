using System.Reflection;

namespace Trackdub.Composition.Tests;

public sealed class StudioSettingsLicenseFlagsTests
{
    // Flags the desktop Settings dialog edits directly; its value wins on save.
    private static readonly string[] DialogOwnedLicenseFlagNames =
    [
        nameof(StudioSettings.NvidiaAfxLicenseAccepted),
    ];

    private static IEnumerable<PropertyInfo> LicenseFlagProperties() =>
        typeof(StudioSettings)
            .GetProperties(BindingFlags.Public | BindingFlags.Instance)
            .Where(p => p.PropertyType == typeof(bool)
                && p.Name.EndsWith("LicenseAccepted", StringComparison.Ordinal));

    [Fact]
    public void Every_license_flag_is_classified()
    {
        string[] unclassified = LicenseFlagProperties()
            .Select(p => p.Name)
            .Where(name => !StudioSettings.ExternallyAcceptedLicenseFlagNames.Contains(name)
                && !DialogOwnedLicenseFlagNames.Contains(name))
            .ToArray();

        Assert.True(
            unclassified.Length == 0,
            "Add these flags to StudioSettings.ExternallyAcceptedLicenseFlagNames (and "
            + "WithExternallyAcceptedLicensesFrom) or to DialogOwnedLicenseFlagNames: "
            + string.Join(", ", unclassified));
    }

    [Fact]
    public void Classification_lists_do_not_overlap_and_name_real_flags()
    {
        string[] real = LicenseFlagProperties().Select(p => p.Name).ToArray();
        Assert.All(StudioSettings.ExternallyAcceptedLicenseFlagNames, name => Assert.Contains(name, real));
        Assert.All(DialogOwnedLicenseFlagNames, name => Assert.Contains(name, real));
        Assert.Empty(StudioSettings.ExternallyAcceptedLicenseFlagNames.Intersect(DialogOwnedLicenseFlagNames));
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void WithExternallyAcceptedLicensesFrom_copies_every_external_flag_from_live(bool liveValue)
    {
        StudioSettings live = SetAll(StudioSettings.Default, StudioSettings.ExternallyAcceptedLicenseFlagNames, liveValue);
        StudioSettings snapshot = SetAll(StudioSettings.Default, StudioSettings.ExternallyAcceptedLicenseFlagNames, !liveValue);

        StudioSettings merged = snapshot.WithExternallyAcceptedLicensesFrom(live);

        foreach (string name in StudioSettings.ExternallyAcceptedLicenseFlagNames)
        {
            Assert.True(
                (bool)typeof(StudioSettings).GetProperty(name)!.GetValue(merged)! == liveValue,
                $"{name} was not copied from live settings.");
        }
    }

    [Fact]
    public void WithExternallyAcceptedLicensesFrom_keeps_dialog_owned_flags_from_snapshot()
    {
        StudioSettings live = SetAll(StudioSettings.Default, DialogOwnedLicenseFlagNames, false);
        StudioSettings snapshot = SetAll(StudioSettings.Default, DialogOwnedLicenseFlagNames, true);

        StudioSettings merged = snapshot.WithExternallyAcceptedLicensesFrom(live);

        Assert.True(merged.NvidiaAfxLicenseAccepted);
    }

    private static StudioSettings SetAll(StudioSettings source, IEnumerable<string> names, bool value)
    {
        // Records expose a protected copy constructor via `with`; clone then set init-only
        // properties through reflection so the test does not hand-list flags.
        StudioSettings copy = source with { };
        foreach (string name in names)
        {
            typeof(StudioSettings).GetProperty(name)!.SetValue(copy, value);
        }

        return copy;
    }
}
