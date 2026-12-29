using System.Security.Cryptography;
using Trackdub.Domain;
using Trackdub.Inference.Onnx.LipSynthesis;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class LatentSyncTemporalBundleTests
{
    [Fact]
    public void Rejects_legacy_or_unverified_plan_before_opening_bundle()
    {
        var plan = new StageRuntimePlan
        {
            Stage = RuntimeStage.LipSynthesis,
            Status = StageRuntimePlanStatus.Ready,
            ModelId = LatentSyncModelPaths.ModelId,
            EngineFamily = LatentSyncModelPaths.EngineFamily,
            ExecutionProvider = ExecutionProviderKind.Cuda,
            ModelIntegrityStatus = RuntimeModelIntegrityStatus.Verified
        };
        Assert.Throws<InvalidOperationException>(() => LatentSyncTemporalBundle.Resolve(plan, null!,
            TestContext.Current.CancellationToken));
        Assert.Throws<InvalidOperationException>(() => LatentSyncTemporalBundle.Resolve(
            plan with
            {
                ModelId = LatentSyncTemporalBundle.ModelId,
                Variant = LatentSyncTemporalBundle.Variant,
                ModelIntegrityStatus = RuntimeModelIntegrityStatus.Skipped
            }, null!, TestContext.Current.CancellationToken));
    }

    [Fact]
    public void Verifies_each_declared_artifact_and_refuses_a_replaced_external_weight()
    {
        // Synthetic local metadata and fake byte payloads only: test fixture, not a commercial model record.
        string root = Path.Join(Path.GetTempPath(), $"trackdub-latentsync-test-{Guid.NewGuid():N}");
        Directory.CreateDirectory(root);
        try
        {
            string[] files = LatentSyncTemporalBundle.RequiredFiles.ToArray();
            foreach (string file in files)
                File.WriteAllText(Path.Join(root, file), $"test only: {file}");
            File.WriteAllBytes(Path.Join(root, "keep-mask.bin"), new byte[256 * 256]);
            File.WriteAllText(Path.Join(root, "model-config.json"), """
                {"schema_version":2,"model_id":"ByteDance/LatentSync-1.5","face_resolution":256,
                 "latent_resolution":32,"frames_per_batch":16,"video_frame_rate":25,"audio_sample_rate_hz":16000,
                 "whisper_embedding_dim":384,"whisper_encoder_states":5,"audio_context_tokens":50,
                 "num_inference_steps":20,"guidance_scale":1.5,"vae_scaling_factor":0.18215,
                 "scheduler":{"beta_start":0.00085,"beta_end":0.012,"num_train_timesteps":1000,
                 "beta_schedule":"scaled_linear","clip_sample":false,"set_alpha_to_one":false,"steps_offset":1}}
                """);
            var hashes = files.ToDictionary(file => file,
                file => Convert.ToHexString(SHA256.HashData(File.ReadAllBytes(Path.Join(root, file)))));
            Assert.True(BundledModelManifestRegistry.TryLoadDefault(out var registry, out string? error), error);
            var entry = new BundledModelManifestEntry(LatentSyncTemporalBundle.ModelId, "lip-synthesis",
                LatentSyncModelPaths.EngineFamily, [], ModelLanguageCoverage.Empty, "test", ModelLane.Commercial,
                "synthetic-only", true, true, false, false, false, true, "https://example.com",
                "test-only", hashes["unet_fp16.onnx"], files, new Dictionary<string, string>(), hashes,
                ["latentsync-test-temporal"], root, Path.Join(root, "unet_fp16.onnx"),
                [new BundledModelManifestVariant(LatentSyncTemporalBundle.Variant, Path.Join(root, "unet_fp16.onnx"), files)]);
            registry!.AddCatalogEntries([entry]);
            var plan = new StageRuntimePlan
            {
                Stage = RuntimeStage.LipSynthesis,
                Status = StageRuntimePlanStatus.Ready,
                ModelId = entry.ModelId,
                EngineFamily = entry.EngineFamily,
                Variant = LatentSyncTemporalBundle.Variant,
                ExecutionProvider = ExecutionProviderKind.Cuda,
                ModelIntegrityStatus = RuntimeModelIntegrityStatus.Verified,
                ModelRootPath = root,
                ModelEntryPath = Path.Join(root, "unet_fp16.onnx"),
                ModelRevisionHash = hashes["unet_fp16.onnx"]
            };
            Assert.Equal(plan.ModelEntryPath, LatentSyncTemporalBundle.Resolve(plan, registry,
                TestContext.Current.CancellationToken).Unet);
            // Presence on disk alone cannot qualify an unlisted native external-data sidecar.
            Assert.True(BundledModelManifestRegistry.TryLoadDefault(out var incompleteRegistry, out error), error);
            string[] incomplete = files.Where(f => f != "unet_fp16.data").ToArray();
            incompleteRegistry!.AddCatalogEntries([entry with
            {
                DownloadFiles = incomplete,
                Variants = [entry.Variants[0] with { DownloadFiles = incomplete }]
            }]);
            Assert.Throws<InvalidDataException>(() => LatentSyncTemporalBundle.Resolve(plan, incompleteRegistry,
                TestContext.Current.CancellationToken));
            File.WriteAllText(Path.Join(root, "unet_fp16.data"), "different");
            var failure = Assert.Throws<InvalidDataException>(() => LatentSyncTemporalBundle.Resolve(plan,
                registry, TestContext.Current.CancellationToken));
            Assert.Contains("unet_fp16.data", failure.Message, StringComparison.Ordinal);
        }
        finally { Directory.Delete(root, recursive: true); }
    }
}
