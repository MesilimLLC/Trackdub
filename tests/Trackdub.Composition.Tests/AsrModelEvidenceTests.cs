using System.Text.Json;
using Trackdub.Composition.Runtime;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Infrastructure.Persistence.Repositories;
using Trackdub.Infrastructure.Settings;

namespace Trackdub.Composition.Tests;

public sealed class AsrModelEvidenceTests
{
    private static readonly (string ModelId, string EngineFamily)[] WhisperModels =
    [
        ("openai/whisper-tiny", "whisper-genai"),
        ("openai/whisper-base", "whisper-genai"),
        ("openai/whisper-small", "whisper-genai"),
        ("openai/whisper-medium", "whisper-genai"),
        ("openai/whisper-large-v3", "whisper-genai"),
        ("onnx-community/whisper-tiny", "whisper-onnx"),
        ("onnx-community/whisper-base", "whisper-onnx"),
        ("onnx-community/whisper-small", "whisper-onnx"),
        ("Xenova/whisper-medium", "whisper-onnx"),
        ("Xenova/whisper-large-v3", "whisper-onnx"),
    ];

    [Fact]
    public void Every_measured_figure_matches_the_report_it_cites()
    {
        int checkedRuns = 0;
        foreach ((string modelId, ModelEvidence evidence) in AllEvidence())
        {
            foreach (ModelBenchmarkRun run in evidence.Runs)
            {
                using JsonDocument report = ReadRepoJson(run.Source);
                JsonElement root = report.RootElement;
                JsonElement summary = root.GetProperty("performance").GetProperty("summary");
                JsonElement quality = root.GetProperty("quality");
                JsonElement hardware = root.GetProperty("hardwareRuntime");
                int warmRuns = summary.GetProperty("warmSampleCount").GetInt32();

                Assert.Equal(modelId, root.GetProperty("modelIdentity").GetProperty("modelId").GetString());
                Assert.Equal("Pass", root.GetProperty("outcome").GetString());
                Assert.Equal("cpu", hardware.GetProperty("actualProvider").GetString());
                Assert.Equal(ExecutionProviderKind.Cpu, run.Provider);
                Assert.Equal(NullableDouble(quality, "wordErrorRate"), run.WordErrorRate);
                Assert.Equal(NullableDouble(quality, "characterErrorRate"), run.CharacterErrorRate);
                Assert.Equal(summary.GetProperty("coldMs").GetDouble(), run.ColdMilliseconds);
                Assert.Equal(warmRuns, run.WarmRunCount);
                Assert.Equal(warmRuns > 0 ? NullableDouble(summary, "medianMs") : null, run.WarmMedianMilliseconds);
                Assert.Equal(root.GetProperty("memory").GetProperty("peakWorkingSetBytes").GetInt64(), run.PeakWorkingSetBytes);
                Assert.Equal(
                    root.GetProperty("fixtureIdentity").GetProperty("sourceLanguage").GetString(),
                    run.Language);

                string detail = hardware.GetProperty("bootstrapDetail").GetString() ?? "";
                string? expectedProfile = run.DecodingProfile is null
                    ? null
                    : detail.Contains("genai_config.json decoding defaults", StringComparison.Ordinal)
                        ? "model-config"
                        : "beam5-penalty1.2";
                Assert.Equal(expectedProfile, run.DecodingProfile);
                checkedRuns++;
            }
        }

        Assert.Equal(36, checkedRuns);
    }

    [Fact]
    public void Current_genai_figures_follow_the_decoding_the_engine_ships()
    {
        string engine = File.ReadAllText(Path.Join(
            FindRepoRoot(), "src", "Trackdub.Inference.Onnx", "Whisper", "WhisperGenAiAudioTranscriptionEngine.cs"));
        string shipped = engine.Contains("GenAiBeamCount = 5d", StringComparison.Ordinal)
            ? "beam5-penalty1.2"
            : "model-config";

        foreach ((_, ModelEvidence evidence) in AllEvidence())
        {
            Assert.All(
                evidence.Runs,
                run => Assert.Equal(run.DecodingProfile is null || run.DecodingProfile == shipped, run.IsCurrentDecoding));
        }
    }

    [Theory]
    [InlineData("openai/whisper-tiny", 40.07, 41.08)]
    [InlineData("openai/whisper-base", 28.28, 29.63)]
    public void Tiny_and_base_keep_both_sides_of_the_decoding_regression(string modelId, double before, double after)
    {
        ModelEvidence evidence = Find(modelId, "whisper-genai");

        Dictionary<string, double> errorRates = evidence.Runs
            .Where(run => run.Clip == "es-101s")
            .ToDictionary(run => run.DecodingProfile!, run => Math.Round(run.WordErrorRate!.Value * 100, 2));

        Assert.Equal(before, errorRates["beam5-penalty1.2"]);
        Assert.Equal(after, errorRates["model-config"]);
    }

    [Fact]
    public void Genai_models_report_the_providers_the_planner_blocks()
    {
        foreach ((string modelId, string engineFamily) in WhisperModels)
        {
            ExecutionProviderKind[] blocked = Find(modelId, engineFamily).Providers
                .Where(static provider => provider.Status == ModelProviderStatus.Blocked)
                .Select(static provider => provider.Provider)
                .Order()
                .ToArray();

            ExecutionProviderKind[] expected = engineFamily == "whisper-genai"
                ?
                [
                    ExecutionProviderKind.DirectMl,
                    ExecutionProviderKind.TensorRt,
                    ExecutionProviderKind.TensorRTRtx,
                    ExecutionProviderKind.Migraphx,
                    ExecutionProviderKind.AmdGpu,
                ]
                : [];
            Assert.Equal(expected.Order(), blocked);
        }
    }

    [Fact]
    public void Each_provider_appears_once_and_cites_a_file_that_exists()
    {
        foreach ((_, ModelEvidence evidence) in AllEvidence())
        {
            Assert.Equal(evidence.Providers.Count, evidence.Providers.Select(static p => p.Provider).Distinct().Count());
            foreach (ModelProviderEvidence provider in evidence.Providers.Where(static p => p.Status != ModelProviderStatus.Blocked))
            {
                Assert.True(File.Exists(Path.Join(FindRepoRoot(), provider.Source)), provider.Source);
            }
        }
    }

    [Fact]
    public void Unmeasured_whisper_model_is_present_with_nothing_measured()
    {
        ModelEvidence evidence = Find("onnx-community/whisper-base", "whisper-onnx");

        Assert.Empty(evidence.Runs);
        Assert.Empty(evidence.Providers);
    }

    [Fact]
    public async Task Inventory_attaches_evidence_to_the_ten_whisper_models_only()
    {
        Assert.True(BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error), error);
        string tempRoot = Path.Join(Path.GetTempPath(), "Trackdub.AsrModelEvidence.Tests", Guid.NewGuid().ToString("N"));
        var paths = new TrackdubStoragePaths(tempRoot);
        try
        {
            var service = new ModelInventoryService(registry!, new LocalModelCacheRecordStore(paths), paths);

            IReadOnlyList<ModelInventoryEntry> entries =
                await service.GetAllAsync(TestContext.Current.CancellationToken);

            Assert.Equal(
                WhisperModels.Select(static model => model.ModelId).Order(StringComparer.Ordinal),
                entries.Where(static entry => entry.Evidence is not null)
                    .Select(static entry => entry.ModelId)
                    .Order(StringComparer.Ordinal));
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                Directory.Delete(tempRoot, recursive: true);
            }
        }
    }

    private static IEnumerable<(string ModelId, ModelEvidence Evidence)> AllEvidence() =>
        WhisperModels.Select(static model => (model.ModelId, Find(model.ModelId, model.EngineFamily)));

    private static ModelEvidence Find(string modelId, string engineFamily)
    {
        ModelEvidence? evidence = BundledModelEvidence.Find(modelId, engineFamily);
        Assert.NotNull(evidence);
        return evidence;
    }

    private static double? NullableDouble(JsonElement element, string name) =>
        element.TryGetProperty(name, out JsonElement value) && value.ValueKind == JsonValueKind.Number
            ? value.GetDouble()
            : null;

    private static JsonDocument ReadRepoJson(string relativePath) =>
        JsonDocument.Parse(File.ReadAllText(Path.Join(FindRepoRoot(), relativePath)));

    private static string FindRepoRoot()
    {
        for (DirectoryInfo? directory = new(AppContext.BaseDirectory); directory is not null; directory = directory.Parent)
        {
            if (File.Exists(Path.Join(directory.FullName, "Directory.Build.props")) &&
                Directory.Exists(Path.Join(directory.FullName, "docs", "benchmarks")))
            {
                return directory.FullName;
            }
        }

        throw new DirectoryNotFoundException("Repository root not found.");
    }
}
