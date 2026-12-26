using System.Text.Json;
using Trackdub.Domain;
using Trackdub.Inference.Tests.PlanningGolden;
using Trackdub.TestDoubles;

namespace Trackdub.Inference.Tests;

[CollectionDefinition(Name, DisableParallelization = true)]
public sealed class PlanningGoldenCollection
{
    public const string Name = "PlanningGolden";
}

[Collection(PlanningGoldenCollection.Name)]
public sealed class RuntimePlanGoldenMasterTests
{
    [Fact]
    public void Frozen_hashes_match()
    {
        string root = FixtureRoot();
        string sumsPath = Path.Join(root, "SHA256SUMS.txt");
        Assert.True(File.Exists(sumsPath), $"Missing frozen hash manifest: {sumsPath}");
        var expected = new Dictionary<string, string>(StringComparer.Ordinal);
        foreach (string line in File.ReadAllLines(sumsPath).Where(line => !string.IsNullOrWhiteSpace(line)))
        {
            int separator = line.IndexOf("  ", StringComparison.Ordinal);
            Assert.True(separator > 0, $"Malformed SHA256SUMS line: '{line}'.");
            expected.Add(line[(separator + 2)..], line[..separator]);
        }

        string[] actualFiles = Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories)
            .Where(path => !PlanningGoldenHarness.IsIgnoredFixtureFile(path))
            .Where(path => !string.Equals(Path.GetFileName(path), "SHA256SUMS.txt", StringComparison.Ordinal))
            .Select(path => Path.GetRelativePath(root, path).Replace('\\', '/'))
            .OrderBy(path => path, StringComparer.Ordinal)
            .ToArray();
        Assert.Equal(expected.Keys.OrderBy(path => path, StringComparer.Ordinal), actualFiles);
        foreach ((string relativePath, string expectedHash) in expected)
        {
            string path = Path.Join(root, relativePath.Replace('/', Path.DirectorySeparatorChar));
            Assert.True(File.Exists(path), $"Missing frozen file: {relativePath}");
            Assert.Equal(expectedHash, PlanningGoldenHarness.ComputeSha256(path));
        }
    }

    [Fact]
    public async Task Runtime_plans_match_frozen_observations()
    {
        string root = FixtureRoot();
        GoldenCaseSet cases = PlanningGoldenHarness.LoadCases(Path.Join(root, "runtime-plan-cases.json"));
        Assert.NotEmpty(cases.Cases);
        string actual = await PlanningGoldenHarness.RunRuntimePlansAsync(cases, RepoRoot());
        string expected = File.ReadAllText(Path.Join(root, "runtime-plans.json"));
        AssertPlanDocumentsEqual(expected, actual);
    }

    [Fact]
    public async Task Supporting_characterization_matches_frozen_observations()
    {
        string root = FixtureRoot();
        Assert.Equal(
            Normalize(File.ReadAllText(Path.Join(root, "translation-routes.json"))),
            Normalize(await PlanningGoldenHarness.CaptureTranslationRoutesAsync(RepoRoot())));
        Assert.Equal(
            Normalize(File.ReadAllText(Path.Join(root, "text-refinement.json"))),
            Normalize(await PlanningGoldenHarness.CaptureTextRefinementAsync()));
        Assert.Equal(
            Normalize(File.ReadAllText(Path.Join(root, "smoke-verdict-keys.json"))),
            Normalize(PlanningGoldenHarness.CaptureSmokeVerdictKeys()));
    }

    [Fact]
    public void Frozen_documents_are_path_free_and_complete()
    {
        string root = FixtureRoot();
        foreach (string path in Directory.EnumerateFiles(root, "*", SearchOption.AllDirectories)
                     .Where(path => !PlanningGoldenHarness.IsIgnoredFixtureFile(path))
                     .Where(path => !Path.GetFileName(path).Equals("README.md", StringComparison.OrdinalIgnoreCase))
                     .Where(path => !Path.GetFileName(path).Equals("SHA256SUMS.txt", StringComparison.OrdinalIgnoreCase)))
        {
            string contents = File.ReadAllText(path);
            if (path.EndsWith(".json", StringComparison.OrdinalIgnoreCase))
            {
                _ = JsonDocument.Parse(contents);
            }

            string normalized = PlanningGoldenHarness.NormalizeArtifactPaths(contents, RepoRoot(), null);
            Assert.True(
                contents.Equals(normalized, StringComparison.Ordinal),
                $"Machine-specific path or run-specific identifier remains in '{Path.GetFileName(path)}'.");
        }

        using JsonDocument cases = JsonDocument.Parse(File.ReadAllText(Path.Join(root, "runtime-plan-cases.json")));
        JsonElement caseArray = cases.RootElement.GetProperty("cases");
        Assert.True(caseArray.GetArrayLength() > 0);
        var ids = new HashSet<string>(StringComparer.Ordinal);
        foreach (JsonElement testCase in caseArray.EnumerateArray())
        {
            Assert.True(ids.Add(testCase.GetProperty("id").GetString()!));
        }

        using JsonDocument metadata = JsonDocument.Parse(File.ReadAllText(Path.Join(root, "baseline-metadata.json")));
        Assert.Matches("^[0-9a-f]{40}$", metadata.RootElement.GetProperty("baseCommitSha").GetString());
        Assert.False(string.IsNullOrWhiteSpace(metadata.RootElement.GetProperty("dotnetSdkVersion").GetString()));
        Assert.Equal(
            "2233e1af3e0aa98f2417d84e5bcc6f063100ca7f",
            metadata.RootElement.GetProperty("pr887").GetProperty("mergeCommitSha").GetString());
        Assert.True(metadata.RootElement.GetProperty("packageLocks").GetArrayLength() > 0);
        Assert.Equal(
            "full-pre-refactor-test-report.txt",
            metadata.RootElement.GetProperty("testReport").GetString());
    }

    [Fact]
    public void Artifact_path_normalization_handles_machine_path_forms()
    {
        const string repoRoot = @"C:\work\repo";
        const string runId = "0123456789abcdef0123456789abcdef";
        string[] samples =
        [
            @"C:\Users\alice\AppData\Local\Trackdub\model.onnx",
            @"C:\\Users\\alice\\AppData\\Local\\Trackdub\\model.onnx",
            $@"D:\Temp\TrackdubTests\{runId}\model.onnx",
            $@"D:\\Temp\\TrackdubTests\\{runId}\\model.onnx",
            @"\\server\share\model.onnx",
            "/home/alice/.cache/model.onnx",
            $"/tmp/trackdub-planning-golden-{runId}/model.onnx",
        ];

        foreach (string sample in samples)
        {
            string normalized = PlanningGoldenHarness.NormalizeArtifactPaths(sample, repoRoot, null);
            Assert.Equal(
                normalized,
                PlanningGoldenHarness.NormalizeArtifactPaths(normalized, repoRoot, null));
            Assert.True(
                !normalized.Contains("alice", StringComparison.OrdinalIgnoreCase),
                $"Sample '{sample}' normalized to '{normalized}'.");
            Assert.True(
                !normalized.Contains(runId, StringComparison.OrdinalIgnoreCase),
                $"Sample '{sample}' normalized to '{normalized}'.");
            Assert.True(
                !normalized.Contains("server", StringComparison.OrdinalIgnoreCase),
                $"Sample '{sample}' normalized to '{normalized}'.");
        }
    }

    [Fact]
    public void Artifact_metadata_files_are_ignored()
    {
        Assert.True(PlanningGoldenHarness.IsIgnoredFixtureFile("fixtures/.DS_Store"));
        Assert.True(PlanningGoldenHarness.IsIgnoredFixtureFile("fixtures/Thumbs.db"));
        Assert.True(PlanningGoldenHarness.IsIgnoredFixtureFile("fixtures/desktop.ini"));
        Assert.True(PlanningGoldenHarness.IsIgnoredFixtureFile("fixtures/backup~"));
        Assert.True(PlanningGoldenHarness.IsIgnoredFixtureFile("fixtures/.~lock.file#"));
        Assert.False(PlanningGoldenHarness.IsIgnoredFixtureFile("fixtures/runtime-plans.json"));
    }

    [Fact]
    public void Golden_case_paths_cannot_escape_the_workspace()
    {
        string tempRoot = Path.Join(Path.GetTempPath(), $"trackdub-golden-paths-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempRoot);
        try
        {
            AssertInvalidGoldenPath(tempRoot, "../outside", "model.onnx");
            AssertInvalidGoldenPath(tempRoot, "cache", "../outside.onnx");
            AssertInvalidGoldenPath(tempRoot, "cache", Path.GetFullPath("outside.onnx"));
            AssertInvalidGoldenPath(tempRoot, Path.GetFullPath("outside"), "model.onnx");
            AssertInvalidGoldenPath(tempRoot, "cache", "model.onnx", "/../../../golden-outside");
            AssertInvalidGoldenPath(tempRoot, "cache", "model.onnx", "..\\..\\golden-outside");
        }
        finally
        {
            Directory.Delete(tempRoot, recursive: true);
        }
    }

    [Fact]
    public void Golden_plan_comparison_identifies_the_divergent_case()
    {
        const string expected = """{"plans":[{"id":"case-0001","value":1}]}""";
        const string actual = """{"plans":[{"id":"case-0001","value":2}]}""";
        Exception exception = Assert.ThrowsAny<Exception>(() => AssertPlanDocumentsEqual(expected, actual));
        Assert.Contains("case-0001", exception.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void Generator_is_not_compiled_into_the_normal_test_assembly()
    {
        Assert.DoesNotContain(
            typeof(RuntimePlanGoldenMasterTests).Assembly.GetTypes(),
            type => type.Namespace == "Trackdub.PlanningGolden");
    }

    private static void AssertInvalidGoldenPath(string tempRoot, string cacheRoot, string file, string? cacheScenario = null)
    {
        var cases = new GoldenCaseSet
        {
            Models =
            [
                new GoldenModel
                {
                    ModelId = "model",
                    Stage = RuntimeStage.Asr,
                    EngineFamily = "onnx",
                    Revision = "revision",
                    Sha256 = PlanningGoldenHarness.ValidSha256,
                    CacheRoot = cacheRoot,
                    Files = [file],
                },
            ],
        };
        if (cacheScenario is not null)
        {
            cases.Cases.Add(new GoldenCase
            {
                Id = "case-0001",
                ModelId = "model",
                ModelAlias = "model-alias",
                Stage = RuntimeStage.Asr,
                OperatingSystem = "windows",
                Architecture = "x64",
                CacheScenario = cacheScenario,
                ProviderAvailability = "all",
            });
        }

        string path = Path.Join(tempRoot, $"{Guid.NewGuid():N}.json");
        File.WriteAllText(path, PlanningGoldenHarness.CanonicalJson(cases));
        Assert.Throws<InvalidOperationException>(() => PlanningGoldenHarness.LoadCases(path));
    }

    internal static void AssertPlanDocumentsEqual(string expected, string actual)
    {
        string expectedNormalized = Normalize(expected);
        string actualNormalized = Normalize(actual);
        if (expectedNormalized.Equals(actualNormalized, StringComparison.Ordinal))
        {
            return;
        }

        using JsonDocument expectedDocument = JsonDocument.Parse(expectedNormalized);
        using JsonDocument actualDocument = JsonDocument.Parse(actualNormalized);
        JsonElement expectedPlans = expectedDocument.RootElement.GetProperty("plans");
        JsonElement actualPlans = actualDocument.RootElement.GetProperty("plans");
        int expectedCount = expectedPlans.GetArrayLength();
        int actualCount = actualPlans.GetArrayLength();
        if (expectedCount != actualCount)
        {
            Assert.Fail($"Golden plan count diverged: expected {expectedCount}, actual {actualCount}.");
            return;
        }

        for (int index = 0; index < expectedCount; index++)
        {
            JsonElement expectedCase = expectedPlans[index];
            JsonElement actualCase = actualPlans[index];
            string expectedId = expectedCase.GetProperty("id").GetString() ?? $"index {index}";
            string actualId = actualCase.GetProperty("id").GetString() ?? $"index {index}";
            if (!expectedId.Equals(actualId, StringComparison.Ordinal))
            {
                Assert.Fail($"Golden plan identity diverged at index {index}: expected {expectedId}, actual {actualId}.");
                return;
            }

            string expectedText = expectedCase.GetRawText();
            string actualText = actualCase.GetRawText();
            if (!expectedText.Equals(actualText, StringComparison.Ordinal))
            {
                Assert.Fail(
                    $"Golden case {expectedId} diverged.{Environment.NewLine}Expected: {expectedText}{Environment.NewLine}Actual: {actualText}");
                return;
            }
        }

        Assert.Equal(expectedNormalized, actualNormalized);
    }

    private static string RepoRoot() => TestRepoRootResolver.FindRepoRoot();

    private static string FixtureRoot() => Path.Join(
        RepoRoot(), "tests", "Trackdub.Inference.Tests", "fixtures", "PlanningGolden");

    private static string Normalize(string value) =>
        value.Replace("\r\n", "\n", StringComparison.Ordinal).TrimEnd() + "\n";
}
