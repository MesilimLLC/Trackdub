using System.Xml.Linq;

namespace Trackdub.Architecture.Tests;

/// <summary>
/// Structural guards for the Windows RID handling in <c>Directory.Build.targets</c>. The GenAI
/// CUDA sidecar is only valid for the RID being built, and the stale-RID cleanup target must run
/// for Windows RID builds without ever deleting the matching RID or running for RID-less builds.
/// These targets have no executable coverage of their own, so the tests assert the MSBuild
/// conditions directly; removing a guard fails the suite.
/// </summary>
public sealed class WindowsRidOutputTargetsTests
{
    [Theory]
    [InlineData("_GenAiCudaSidecar")]
    [InlineData("_GenAiCudaSidecarCopy")]
    public void Sidecar_items_are_guarded_by_the_requested_rid(string itemName)
    {
        XDocument targets = LoadTargets();
        XElement[] items = targets.Descendants(itemName).ToArray();

        Assert.Equal(2, items.Length);
        AssertRidCondition(items, "win-x64");
        AssertRidCondition(items, "win-arm64");
    }

    [Fact]
    public void Root_sidecar_copies_only_apply_to_the_matching_rid()
    {
        XDocument targets = LoadTargets();

        XElement[] rootCopies = targets.Descendants("ContentWithTargetPath")
            .Where(item => (string?)item.Attribute("TargetPath") == "onnxruntime-genai-cuda.dll")
            .ToArray();
        Assert.Equal(2, rootCopies.Length);

        XElement ridLess = Assert.Single(rootCopies, item =>
            ((string?)item.Attribute("Condition"))?.Contains("'$(RuntimeIdentifier)' == ''", StringComparison.Ordinal) == true);
        Assert.Contains("'%(_GenAiCudaSidecar.Rid)' == 'win-x64'", (string?)ridLess.Attribute("Condition") ?? string.Empty);

        XElement ridSpecific = Assert.Single(rootCopies, item =>
            ((string?)item.Attribute("Condition"))?.Contains("'$(RuntimeIdentifier)' != ''", StringComparison.Ordinal) == true);
        Assert.Contains(
            "'%(_GenAiCudaSidecar.Rid)' == '$(RuntimeIdentifier)'",
            (string?)ridSpecific.Attribute("Condition") ?? string.Empty);

        XElement[] rootSidecars = targets.Descendants("_GenAiCudaSidecarRoot").ToArray();
        Assert.Equal(2, rootSidecars.Length);
        Assert.Contains(rootSidecars, item => ((string?)item.Attribute("Condition"))?.Contains(
            "'$(RuntimeIdentifier)' == '' AND '%(Rid)' == 'win-x64'", StringComparison.Ordinal) == true);
        Assert.Contains(rootSidecars, item => ((string?)item.Attribute("Condition"))?.Contains(
            "'$(RuntimeIdentifier)' != '' AND '%(Rid)' == '$(RuntimeIdentifier)'", StringComparison.Ordinal) == true);
    }

    [Fact]
    public void Stale_rid_cleanup_runs_only_for_windows_rid_builds()
    {
        XElement target = RequireTarget(LoadTargets(), "RemoveStaleWindowsRuntimeRidFoldersFromOutput");
        string condition = (string?)target.Attribute("Condition") ?? string.Empty;

        Assert.Contains("'$(OS)' == 'Windows_NT'", condition);
        Assert.Contains("'$(TargetFramework)' == 'net11.0-windows10.0.19041.0'", condition);
        Assert.Contains("'$(RuntimeIdentifier)' == 'win-arm64'", condition);
        Assert.Contains("'$(RuntimeIdentifier)' == 'win-x64'", condition);
        // RID-less builds have no RID to clean up after.
        Assert.DoesNotContain("'$(RuntimeIdentifier)' == ''", condition);
    }

    [Theory]
    [InlineData("win-arm64", "win-x64")]
    [InlineData("win-x64", "win-arm64")]
    public void Stale_rid_cleanup_removes_only_the_other_rid_including_the_worker_tree(
        string buildingRid,
        string staleRid)
    {
        XElement target = RequireTarget(LoadTargets(), "RemoveStaleWindowsRuntimeRidFoldersFromOutput");
        XElement removeDir = Assert.Single(target.Elements("RemoveDir"), element =>
            ((string?)element.Attribute("Condition"))?.Contains(
                $"'$(RuntimeIdentifier)' == '{buildingRid}'", StringComparison.Ordinal) == true);
        string directories = (string?)removeDir.Attribute("Directories") ?? string.Empty;

        string[] entries = directories.Split(';', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
        Assert.Equal(
            [
                $@"$(TargetDir)runtimes\{staleRid}",
                $@"$(TargetDir)$(TargetName)\runtimes\{staleRid}",
                $@"$(TargetDir)inference-worker\runtimes\{staleRid}",
                $@"$(TargetDir)$(TargetName)\inference-worker\runtimes\{staleRid}"
            ],
            entries);
        Assert.DoesNotContain($@"runtimes\{buildingRid}", directories);
    }

    private static void AssertRidCondition(IEnumerable<XElement> items, string rid)
    {
        XElement item = Assert.Single(items, element => (string?)element.Attribute("Rid") == rid);
        string condition = (string?)item.Attribute("Condition") ?? string.Empty;

        Assert.Contains("'$(RuntimeIdentifier)' == ''", condition);
        Assert.Contains($"'$(RuntimeIdentifier)' == '{rid}'", condition);
        Assert.Contains("Exists(", condition);
    }

    private static XElement RequireTarget(XDocument targets, string name) =>
        Assert.Single(targets.Descendants("Target"), target => (string?)target.Attribute("Name") == name);

    private static XDocument LoadTargets() =>
        XDocument.Load(Path.Join(FindRepoRoot(), "Directory.Build.targets"));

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

        throw new InvalidOperationException("Could not locate Trackdub.slnx from the test runner base directory.");
    }
}
