using System.Security.Cryptography;
using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;
using Trackdub.Inference.Runtime.Routing;
using Trackdub.TestDoubles;

namespace Trackdub.Inference.Tests;

public sealed class ExplicitOverlapRoutingTests
{
    [Theory]
    [InlineData("other/model", "int8", RuntimeModelIntegrityStatus.Verified, false)]
    [InlineData("arbazsiddiqui/voxlock", "fp32", RuntimeModelIntegrityStatus.Verified, false)]
    [InlineData("arbazsiddiqui/voxlock", "int8", RuntimeModelIntegrityStatus.Unknown, false)]
    [InlineData("arbazsiddiqui/voxlock", "int8", RuntimeModelIntegrityStatus.Verified, true)]
    public async Task ExplicitRescue_RequiresIdentityVariantAndIntegrityBeforeInference(string model, string variant,
        RuntimeModelIntegrityStatus integrity, bool allowed)
    {
        using var fixture = new PackageFixture();
        var planner = new FakeRuntimePlanner
        {
            PlanHandler = _ => fixture.Plan with
            {
                ModelId = model,
                Variant = variant,
                ModelIntegrityStatus = integrity
            }
        };
        var adapter = new CapturingAdapter();
        var engine = new RoutedOverlapRescueEngine(planner, [adapter], manifestRegistry: fixture.Registry);
        var request = fixture.Request;
        if (allowed)
        {
            var result = await engine.RescueAsync(request, null, TestContext.Current.CancellationToken);
            Assert.Equal(fixture.Digest, result.Metadata!["model_sha256"]);
            Assert.Equal("Verified", result.Metadata["model_integrity"]);
        }
        else
            await Assert.ThrowsAsync<InvalidOperationException>(() => engine.RescueAsync(request, null, TestContext.Current.CancellationToken));
        Assert.Equal(allowed ? 1 : 0, adapter.Calls);
    }

    [Theory]
    [InlineData("chunk_int8.onnx")]
    [InlineData("enroll.onnx")]
    public async Task ExplicitRescue_RejectsTamperedGraphOrCompanionBeforeAdapter(string file)
    {
        using var fixture = new PackageFixture();
        await File.WriteAllTextAsync(Path.Join(fixture.Root, file), "bad", TestContext.Current.CancellationToken);
        var adapter = new CapturingAdapter();
        var engine = new RoutedOverlapRescueEngine(new FakeRuntimePlanner { PlanHandler = _ => fixture.Plan }, [adapter], manifestRegistry: fixture.Registry);
        await Assert.ThrowsAsync<InvalidDataException>(() => engine.RescueAsync(fixture.Request, null, TestContext.Current.CancellationToken));
        Assert.Equal(0, adapter.Calls);
    }

    [Fact]
    public async Task ExplicitRescue_RejectsActualProviderSubstitution()
    {
        using var fixture = new PackageFixture();
        var adapter = new CapturingAdapter { Provider = "cuda" };
        var engine = new RoutedOverlapRescueEngine(new FakeRuntimePlanner { PlanHandler = _ => fixture.Plan }, [adapter], manifestRegistry: fixture.Registry);
        await Assert.ThrowsAsync<InvalidDataException>(() => engine.RescueAsync(fixture.Request, null, TestContext.Current.CancellationToken));
        Assert.Equal(1, adapter.Calls);
    }

    private sealed class PackageFixture : IDisposable
    {
        public string Root { get; } = Directory.CreateTempSubdirectory("trackdub-overlap-router-test-").FullName;
        public BundledModelManifestRegistry Registry { get; }
        public StageRuntimePlan Plan { get; }
        public string Digest { get; }
        public OverlapRescueRequest Request { get; } = new("region.wav", "target.wav", string.Empty, 1, 3, "voxlock",
            PreferredExecutionProvider: "cpu", RequirePreferredExecutionProvider: true, PreferredModelVariantAlias: "int8")
        { RequiredModelId = "arbazsiddiqui/voxlock" };

        public PackageFixture()
        {
            Assert.True(BundledModelManifestRegistry.TryLoadDefault(out var bundled, out var error), error);
            var entry = Assert.Single(bundled!.Entries, e => e.ModelId == "arbazsiddiqui/voxlock");
            var hashes = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            foreach (string file in new[] { "chunk_int8.onnx", "enroll.onnx", "LICENSE", "NOTICE" })
            {
                string path = Path.Join(Root, file);
                File.WriteAllText(path, file);
                hashes[file] = Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(path))).ToLowerInvariant();
            }
            Digest = hashes["chunk_int8.onnx"];
            string graph = Path.Join(Root, "chunk_int8.onnx");
            entry = entry with
            {
                RootDirectory = Root,
                DefaultBenchmarkEntryPath = graph,
                Sha256 = Digest,
                DownloadFileHashes = hashes,
                Variants = [entry.Variants.Single(v => v.Alias == "int8") with { EntryPath = graph }]
            };
            Registry = BundledModelManifestRegistry.CreateForTests(Path.Join(Root, "manifest.json"), [entry]);
            Plan = new StageRuntimePlan
            {
                Stage = RuntimeStage.OverlapRescue,
                Status = StageRuntimePlanStatus.Ready,
                EngineFamily = "voxlock",
                ModelId = entry.ModelId,
                Variant = "int8",
                ModelIntegrityStatus = RuntimeModelIntegrityStatus.Verified,
                ModelRevisionHash = Digest,
                ModelRootPath = Root,
                ModelEntryPath = graph,
                ExecutionProvider = ExecutionProviderKind.Cpu
            };
        }

        public void Dispose() => Directory.Delete(Root, recursive: true);
    }

    private sealed class CapturingAdapter : IOverlapRescueEngineAdapter, IStageRuntimeExecutionReporter
    {
        public int Calls { get; private set; }
        public string Provider { get; init; } = "cpu";
        public StageRuntimeExecutionSummary? LastExecutionSummary { get; private set; }
        public string EngineFamily => "voxlock";
        public Task<OverlapRescueResult> RescueAsync(OverlapRescueRequest request, IProgress<OverlapRescueProgress>? progress, CancellationToken cancellationToken) =>
            throw new InvalidOperationException("Requires plan");
        public Task<OverlapRescueResult> RescueAsync(OverlapRescueRequest request, StageRuntimePlan plan, IProgress<OverlapRescueProgress>? progress, CancellationToken cancellationToken)
        {
            Calls++;
            LastExecutionSummary = new("cpu", Provider, plan.ModelId, "voxlock", plan.Variant);
            return Task.FromResult(new OverlapRescueResult(2, 16000, 1, false));
        }
    }
}
