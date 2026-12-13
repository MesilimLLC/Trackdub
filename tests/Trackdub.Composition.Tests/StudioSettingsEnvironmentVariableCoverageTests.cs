using System.Reflection;
using System.Text.RegularExpressions;
using Trackdub.Contracts;
using Trackdub.Contracts.Diagnostics;

namespace Trackdub.Composition.Tests;

/// <summary>
/// Keeps every TRACKDUB_* environment variable classified. The desktop Settings dialog can only
/// toggle what <see cref="StudioSettings"/> persists, so an unclassified variable is either a
/// missing setting or a knob that needs a deliberate "environment only" record.
/// </summary>
public sealed class StudioSettingsEnvironmentVariableCoverageTests
{
    private static readonly Regex QuotedVariable = new(
        "\"(?<name>TRACKDUB_[A-Z0-9_]+)\"",
        RegexOptions.Compiled);

    [Fact]
    public void Every_environment_variable_literal_is_classified()
    {
        string srcRoot = Path.Join(FindRepoRoot(), "src");
        HashSet<string> found = Directory
            .EnumerateFiles(srcRoot, "*.cs", SearchOption.AllDirectories)
            .Where(path => !IsBuildOutput(path))
            .SelectMany(path => QuotedVariable
                .Matches(File.ReadAllText(path))
                .Select(match => match.Groups["name"].Value))
            .ToHashSet(StringComparer.Ordinal);

        Assert.True(found.Count >= 5, $"Expected TRACKDUB_* literals under {srcRoot}.");

        string[] unclassified = found
            .Except(TrackdubEnvironmentVariables.AllNames, StringComparer.Ordinal)
            .OrderBy(name => name, StringComparer.Ordinal)
            .ToArray();

        Assert.True(
            unclassified.Length == 0,
            "Classify these variables in TrackdubEnvironmentVariables.All. Add a StudioSettings "
            + "property and a Settings control when the variable is a user preference, otherwise "
            + "record it as EnvironmentOnly: "
            + string.Join(", ", unclassified));
    }

    /// <summary>
    /// Variable names assembled at runtime are invisible to <see cref="QuotedVariable"/>. Each
    /// known dynamic family must be listed here so a new one cannot bypass classification.
    /// </summary>
    private static readonly Regex InterpolatedVariable = new(
        "\\$\"TRACKDUB_[A-Z0-9_]*\\{",
        RegexOptions.Compiled);

    private static readonly string[] KnownDynamicVariableFiles =
    [
        "EnvironmentCloudApiKeyProvider.cs",
    ];

    [Fact]
    public void Dynamically_built_environment_variable_names_are_known_families()
    {
        string srcRoot = Path.Join(FindRepoRoot(), "src");
        string[] unknown = Directory
            .EnumerateFiles(srcRoot, "*.cs", SearchOption.AllDirectories)
            .Where(path => !IsBuildOutput(path))
            .Where(path => InterpolatedVariable.IsMatch(File.ReadAllText(path)))
            .Select(Path.GetFileName)
            .Where(name => name is not null && !KnownDynamicVariableFiles.Contains(name, StringComparer.Ordinal))
            .Select(name => name!)
            .Order(StringComparer.Ordinal)
            .ToArray();

        Assert.True(
            unknown.Length == 0,
            "These files build TRACKDUB_* names at runtime. Classify the family in "
            + "TrackdubEnvironmentVariables and add the file to KnownDynamicVariableFiles: "
            + string.Join(", ", unknown));
    }

    [Fact]
    public void Every_settings_control_names_a_real_setting_property()
    {
        foreach (TrackdubEnvironmentVariable variable in TrackdubEnvironmentVariables.All.Where(
            candidate => candidate.Exposure == EnvironmentVariableExposure.SettingsControl))
        {
            Assert.False(
                string.IsNullOrWhiteSpace(variable.SettingPropertyName),
                $"{variable.Name} is a SettingsControl without a StudioSettings property.");

            PropertyInfo? property = typeof(StudioSettings).GetProperty(variable.SettingPropertyName!);
            Assert.NotNull(property);
            Assert.Contains(
                property!.PropertyType,
                new[]
                {
                    typeof(bool),
                    typeof(bool?),
                    typeof(int?),
                    typeof(string),
                    typeof(IReadOnlyDictionary<string, bool>),
                });
        }
    }

    [Fact]
    public void Every_environment_only_entry_is_classified_as_such()
    {
        string[] missingReason = TrackdubEnvironmentVariables.All
            .Where(variable => variable.Exposure == EnvironmentVariableExposure.EnvironmentOnly
                && variable.SettingPropertyName is not null)
            .Select(variable => variable.Name)
            .ToArray();

        Assert.True(missingReason.Length == 0,
            "EnvironmentOnly variables must not name a StudioSettings property: "
            + string.Join(", ", missingReason));
    }

    [Fact]
    public void Registry_names_are_unique()
    {
        string[] duplicates = TrackdubEnvironmentVariables.All
            .GroupBy(variable => variable.Name, StringComparer.Ordinal)
            .Where(group => group.Count() > 1)
            .Select(group => group.Key)
            .ToArray();

        Assert.True(duplicates.Length == 0, "Duplicate registry entries: " + string.Join(", ", duplicates));
    }

    private static string FindRepoRoot()
    {
        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        while (directory is not null)
        {
            if (File.Exists(Path.Join(directory.FullName, "Trackdub.slnx")))
            {
                return directory.FullName;
            }

            directory = directory.Parent;
        }

        throw new InvalidOperationException(
            "Could not locate Trackdub.slnx from the test runner base directory.");
    }

    private static bool IsBuildOutput(string path) =>
        path.Contains($"{Path.DirectorySeparatorChar}bin{Path.DirectorySeparatorChar}", StringComparison.OrdinalIgnoreCase)
        || path.Contains($"{Path.DirectorySeparatorChar}obj{Path.DirectorySeparatorChar}", StringComparison.OrdinalIgnoreCase);
}
