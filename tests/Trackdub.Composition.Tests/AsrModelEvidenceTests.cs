using System.Text.Json;
using Trackdub.Composition.Runtime;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.Whisper;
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
                Assert.Equal(hardware.GetProperty("cpuModel").GetString(), run.Hardware);
                Assert.Equal(NullableDouble(quality, "wordErrorRate"), run.WordErrorRate);
                Assert.Equal(NullableDouble(quality, "characterErrorRate"), run.CharacterErrorRate);
                Assert.Equal(summary.GetProperty("coldMs").GetDouble(), run.ColdMilliseconds);
                Assert.Equal(warmRuns, run.WarmRunCount);
                Assert.Equal(warmRuns > 0 ? NullableDouble(summary, "medianMs") : null, run.WarmMedianMilliseconds);
                Assert.Equal(warmRuns > 0 ? NullableDouble(summary, "minMs") : null, run.WarmMinMilliseconds);
                Assert.Equal(warmRuns > 0 ? NullableDouble(summary, "maxMs") : null, run.WarmMaxMilliseconds);
                Assert.Equal(root.GetProperty("memory").GetProperty("peakWorkingSetBytes").GetInt64(), run.PeakWorkingSetBytes);
                JsonElement fixture = root.GetProperty("fixtureIdentity");
                Assert.Equal(fixture.GetProperty("sourceLanguage").GetString(), run.Language);
                Assert.Equal(fixture.GetProperty("durationSeconds").GetDouble(), run.AudioSeconds);
                Assert.Equal(ClipOf(fixture.GetProperty("sha256").GetString()), run.Clip);

                string detail = hardware.GetProperty("bootstrapDetail").GetString() ?? "";
                string? expectedProfile = root.GetProperty("modelIdentity").GetProperty("family").GetString() != "whisper-genai"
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
        foreach ((string modelId, ModelEvidence evidence) in AllEvidence())
        {
            string shipped = WhisperGenAiAudioTranscriptionEngine.ResolveSearchOverrides(modelId) is null
                ? "model-config"
                : "beam5-penalty1.2";
            Assert.All(
                evidence.Runs,
                run => Assert.Equal(run.DecodingProfile is null || run.DecodingProfile == shipped, run.IsCurrentDecoding));
        }
    }

    [Fact]
    public void Every_genai_size_has_current_figures_with_warm_runs_for_all_three_clips()
    {
        foreach ((string modelId, string engineFamily) in WhisperModels.Where(static m => m.EngineFamily == "whisper-genai"))
        {
            ModelBenchmarkRun[] current = Find(modelId, engineFamily).Runs
                .Where(static run => run.IsCurrentDecoding)
                .ToArray();

            Assert.Equal(["en-6s", "es-101s", "es-24s"], current.Select(static run => run.Clip).Order(StringComparer.Ordinal));
            Assert.All(current, static run => Assert.Equal(3, run.WarmRunCount));
        }
    }

    [Fact]
    public void Onnx_error_rates_are_confirmed_on_the_current_decoder()
    {
        ModelBenchmarkRun[] runs = WhisperModels
            .Where(static model => model.EngineFamily == "whisper-onnx")
            .SelectMany(static model => Find(model.ModelId, model.EngineFamily).Runs)
            .ToArray();

        Assert.Equal(6, runs.Length);
        Assert.All(runs, static run =>
        {
            Assert.StartsWith("docs/benchmarks/evidence/whisper-onnx-cpu-2026-12-25/raw/", run.Source, StringComparison.Ordinal);
            using JsonDocument recheck = ReadRepoJson(run.Source.Replace("/raw/", "/recheck/", StringComparison.Ordinal));
            JsonElement quality = recheck.RootElement.GetProperty("quality");
            Assert.Equal(NullableDouble(quality, "wordErrorRate"), run.WordErrorRate);
            Assert.Equal(NullableDouble(quality, "characterErrorRate"), run.CharacterErrorRate);
        });
    }

    [Fact]
    public void A_later_run_replaces_the_earlier_one_for_the_same_clip_and_decoding()
    {
        foreach ((_, ModelEvidence evidence) in AllEvidence())
        {
            Assert.Equal(
                evidence.Runs.Count,
                evidence.Runs.Select(static run => (run.Clip, run.DecodingProfile, run.Provider)).Distinct().Count());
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
    public void Whisper_models_report_the_providers_the_planner_blocks()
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
                    ExecutionProviderKind.CoreMl,
                    ExecutionProviderKind.Migraphx,
                    ExecutionProviderKind.AmdGpu,
                    ExecutionProviderKind.Vulkan,
                    .. OperatingSystem.IsWindows() ? [ExecutionProviderKind.Cuda] : Array.Empty<ExecutionProviderKind>(),
                ]
                : [ExecutionProviderKind.Vulkan];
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
                Assert.False(string.IsNullOrWhiteSpace(provider.Hardware));
            }
        }
    }

    [Fact]
    public void Provider_results_agree_with_the_benchmark_report_they_cite()
    {
        Dictionary<string, ExecutionProviderKind> requestedProviders = new()
        {
            ["cpu"] = ExecutionProviderKind.Cpu,
            ["cuda"] = ExecutionProviderKind.Cuda,
            ["directml"] = ExecutionProviderKind.DirectMl,
            ["trt-rtx"] = ExecutionProviderKind.TensorRTRtx,
        };
        int checkedResults = 0;
        foreach ((string modelId, ModelEvidence evidence) in AllEvidence())
        {
            foreach (ModelProviderEvidence provider in evidence.Providers.Where(
                         static p => p.Source?.Contains("/raw/", StringComparison.Ordinal) == true))
            {
                using JsonDocument report = ReadRepoJson(provider.Source!);
                JsonElement root = report.RootElement;

                Assert.Equal(modelId, root.GetProperty("modelIdentity").GetProperty("modelId").GetString());
                Assert.Equal(
                    provider.Provider,
                    requestedProviders[root.GetProperty("hardwareRuntime").GetProperty("requestedProvider").GetString()!]);
                Assert.Equal(
                    provider.Status == ModelProviderStatus.Passed,
                    root.GetProperty("outcome").GetString() == "Pass");
                checkedResults++;
            }
        }

        Assert.Equal(13, checkedResults);
    }

    [Fact]
    public void Curated_provider_results_keep_their_recorded_outcomes()
    {
        // On Windows the planner refuses the pairing that crashed, and the recorded crash stays cited.
        ModelProviderStatus genAiCuda = OperatingSystem.IsWindows() ? ModelProviderStatus.Blocked : ModelProviderStatus.Failed;
        (string, ExecutionProviderKind, ModelProviderStatus)[] recorded =
        [
            ("openai/whisper-tiny", ExecutionProviderKind.Cuda, genAiCuda),
            ("openai/whisper-medium", ExecutionProviderKind.Cuda, genAiCuda),
            ("onnx-community/whisper-small", ExecutionProviderKind.Cpu, ModelProviderStatus.Passed),
            ("onnx-community/whisper-small", ExecutionProviderKind.TensorRTRtx, ModelProviderStatus.Passed),
            ("Xenova/whisper-large-v3", ExecutionProviderKind.TensorRTRtx, ModelProviderStatus.Passed),
        ];

        (string, ExecutionProviderKind, ModelProviderStatus)[] curated = AllEvidence()
            .SelectMany(static model => model.Evidence.Providers
                .Where(static provider => provider.Source?.Contains("/raw/", StringComparison.Ordinal) == false)
                .Select(provider => (model.ModelId, provider.Provider, provider.Status)))
            .ToArray();

        Assert.Equal(recorded.Order(), curated.Order());
    }

    [Theory]
    [InlineData("Xenova/whisper-medium", ExecutionProviderKind.DirectMl, ModelProviderStatus.Failed, "out of GPU memory")]
    [InlineData("onnx-community/whisper-tiny", ExecutionProviderKind.TensorRTRtx, ModelProviderStatus.Partial, "selected CPU instead")]
    [InlineData("onnx-community/whisper-tiny", ExecutionProviderKind.Cuda, ModelProviderStatus.Passed, "off by default on Windows")]
    [InlineData("Xenova/whisper-medium", ExecutionProviderKind.Cuda, ModelProviderStatus.Passed, "off by default on Windows")]
    public void Provider_results_say_why_they_are_qualified(
        string modelId, ExecutionProviderKind provider, ModelProviderStatus status, string reason)
    {
        ModelProviderEvidence result = Assert.Single(
            Find(modelId, "whisper-onnx").Providers, candidate => candidate.Provider == provider);

        Assert.Equal(status, result.Status);
        Assert.Contains(reason, result.Detail, StringComparison.Ordinal);
        Assert.Equal("NVIDIA GeForce RTX 5070", result.Hardware);
    }

    [Fact]
    public void Unmeasured_whisper_model_is_present_with_nothing_measured()
    {
        ModelEvidence evidence = Find("onnx-community/whisper-base", "whisper-onnx");

        Assert.Empty(evidence.Runs);
        Assert.All(evidence.Providers, static provider => Assert.Equal(ModelProviderStatus.Blocked, provider.Status));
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

    private static string ClipOf(string? sha256) =>
        sha256 switch
        {
            "16352ac5560f521531351ab44febc794b9f937e73b10725b0306cf5c6addf5a7" => "en-6s",
            "75b228817faed90a7fad943cf6805c99446ee591d6ebed2bf833c33eb1573080" => "es-24s",
            "eab94c90290b7a563404137bf158aaa7ae8274f4eb3fbd7fb8058bad2a9ac4d8" => "es-101s",
            _ => throw new InvalidOperationException($"Unknown clip fixture: {sha256}"),
        };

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
