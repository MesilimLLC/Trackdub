using System.Security.Cryptography;
using System.Text.Json;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.ModelManifest;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Onnx.LipSynthesis;

/// <summary>Accept only the explicitly qualified temporal graph profile from a governed
/// manifest, not the legacy 1.6 single-frame bundle or an arbitrary local graph.</summary>
internal sealed record LatentSyncTemporalBundle(string Unet, string Encoder, string Decoder,
    string Whisper, string KeepMask)
{
    internal const string ModelId = "ByteDance/LatentSync-1.5";
    internal const string Variant = "temporal16-cuda-fp16";
    internal const int Resolution = 256;
    internal const int FixedFrames = 16;
    internal static IReadOnlyList<string> RequiredFiles { get; } = Array.AsReadOnly(new[]
    {
        "unet_fp16.onnx", "unet_fp16.data", "vae_encoder.onnx", "vae_decoder.onnx",
        "whisper_encoder.onnx", "keep-mask.bin", "mask.png", "model-config.json"
    });

    internal static LatentSyncTemporalBundle Resolve(StageRuntimePlan plan, BundledModelManifestRegistry registry,
        CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        if (plan.Stage != RuntimeStage.LipSynthesis || !plan.IsRunnable() ||
            plan.ExecutionProvider != ExecutionProviderKind.Cuda ||
            !string.Equals(plan.EngineFamily, LatentSyncModelPaths.EngineFamily, StringComparison.OrdinalIgnoreCase) ||
            !string.Equals(plan.ModelId, ModelId, StringComparison.OrdinalIgnoreCase) ||
            !string.Equals(plan.Variant, Variant, StringComparison.OrdinalIgnoreCase) ||
            plan.ModelIntegrityStatus != RuntimeModelIntegrityStatus.Verified ||
            string.IsNullOrWhiteSpace(plan.ModelRootPath) || string.IsNullOrWhiteSpace(plan.ModelEntryPath) ||
            string.IsNullOrWhiteSpace(plan.ModelRevisionHash))
            throw new InvalidOperationException("LatentSync requires a verified CUDA temporal model plan.");

        if (!registry.TryResolve($"{ModelId}@{Variant}", out var resolved) || resolved is null ||
            resolved.Entry.Deprecated || !resolved.Entry.CommercialAllowed || !resolved.Entry.CommercialSafeMode ||
            !string.Equals(resolved.Entry.EngineFamily, LatentSyncModelPaths.EngineFamily, StringComparison.OrdinalIgnoreCase))
            throw new InvalidOperationException("The qualified temporal model is not commercially approved in the manifest.");
        var entry = resolved.Entry;
        var variant = entry.Variants.Single(v => string.Equals(v.Alias, Variant, StringComparison.OrdinalIgnoreCase));
        string root = Path.GetFullPath(plan.ModelRootPath);
        string entryPath = (Path.IsPathRooted(resolved.EntryPath)
            ? Path.GetRelativePath(entry.RootDirectory, resolved.EntryPath)
            : resolved.EntryPath).Replace((char)92, '/');
        var files = variant.DownloadFiles.Concat(entry.DownloadFiles)
            .Select(file => file.Replace((char)92, (char)47)).Distinct(StringComparer.OrdinalIgnoreCase).ToArray();
        // The verified graph refers to unet_fp16.data. A sidecar present on disk but
        // absent from the manifest is not verified, even if the graph itself is.
        if (!string.Equals(entryPath, "unet_fp16.onnx", StringComparison.Ordinal) ||
            RequiredFiles.Any(file => !files.Contains(file, StringComparer.Ordinal) ||
                !entry.DownloadFileHashes.TryGetValue(file, out string? expectedHash) ||
                expectedHash.Length != 64) ||
            !entry.DownloadFileHashes.TryGetValue(entryPath, out string? graphHash) ||
            !string.Equals(plan.ModelRevisionHash, graphHash, StringComparison.OrdinalIgnoreCase))
            throw new InvalidDataException("Temporal bundle files and selected graph hash must be pinned in the manifest.");

        string PathOf(string file)
        {
            if (Path.IsPathRooted(file))
                throw new InvalidDataException("A model artifact must be relative to the bundle root.");
            string full = Path.GetFullPath(Path.Join(root, file));
            string relative = Path.GetRelativePath(root, full);
            if (Path.IsPathRooted(relative) || relative == ".." ||
                relative.StartsWith($"..{Path.DirectorySeparatorChar}", StringComparison.Ordinal))
                throw new InvalidDataException("Model artifact escapes the bundle root.");
            return full;
        }

        string unet = PathOf(entryPath);
        if (!string.Equals(unet, Path.GetFullPath(plan.ModelEntryPath),
                OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal))
            throw new InvalidDataException("The planned graph does not match the selected manifest variant.");
        // Revalidate all declared artifacts in the isolated worker before opening a
        // native session. A plan hash identifies the graph, not the external weights.
        foreach (string file in files)
        {
            cancellationToken.ThrowIfCancellationRequested();
            if (!entry.DownloadFileHashes.TryGetValue(file.Replace((char)92, '/'), out string? expected) ||
                expected.Length != 64)
                throw new InvalidDataException($"Temporal artifact is not individually pinned: {file}");
            string path = PathOf(file);
            using var stream = File.OpenRead(path);
            // Cancellation between bounded chunks, including multi-GB external weights.
            using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            byte[] buffer = new byte[1024 * 1024];
            int count;
            while ((count = stream.Read(buffer)) != 0)
            {
                cancellationToken.ThrowIfCancellationRequested();
                hash.AppendData(buffer, 0, count);
            }
            if (!Convert.ToHexString(hash.GetHashAndReset()).Equals(expected, StringComparison.OrdinalIgnoreCase))
                throw new InvalidDataException($"Temporal artifact SHA-256 mismatch: {file}");
        }
        ValidateConfiguration(PathOf("model-config.json"));
        var mask = new FileInfo(PathOf("keep-mask.bin"));
        if (mask.Length != Resolution * Resolution)
            throw new InvalidDataException("Temporal model keep mask has invalid dimensions.");
        return new LatentSyncTemporalBundle(unet, PathOf("vae_encoder.onnx"), PathOf("vae_decoder.onnx"),
            PathOf("whisper_encoder.onnx"), mask.FullName);
    }

    private static void ValidateConfiguration(string path)
    {
        using var json = JsonDocument.Parse(File.ReadAllText(path));
        JsonElement config = json.RootElement;
        JsonElement scheduler = config.GetProperty("scheduler");
        if (config.GetProperty("schema_version").GetInt32() != 2 ||
            config.GetProperty("model_id").GetString() != ModelId ||
            config.GetProperty("face_resolution").GetInt32() != Resolution ||
            config.GetProperty("latent_resolution").GetInt32() != Resolution / 8 ||
            config.GetProperty("frames_per_batch").GetInt32() != FixedFrames ||
            config.GetProperty("video_frame_rate").GetInt32() != LatentSyncTemporalTurnRunner.FrameRate ||
            config.GetProperty("audio_sample_rate_hz").GetInt32() != 16000 ||
            config.GetProperty("whisper_embedding_dim").GetInt32() != LatentSyncWhisperConditioning.HiddenSize ||
            config.GetProperty("whisper_encoder_states").GetInt32() != LatentSyncWhisperConditioning.EncoderStates ||
            config.GetProperty("audio_context_tokens").GetInt32() != LatentSyncWhisperConditioning.ContextTokens ||
            config.GetProperty("num_inference_steps").GetInt32() != LatentSyncTemporalTurnRunner.Steps ||
            Math.Abs(config.GetProperty("guidance_scale").GetDouble() - 1.5) > 1e-9 ||
            Math.Abs(config.GetProperty("vae_scaling_factor").GetDouble() - 0.18215) > 1e-9 ||
            scheduler.GetProperty("num_train_timesteps").GetInt32() != 1000 ||
            scheduler.GetProperty("beta_schedule").GetString() != "scaled_linear" ||
            scheduler.GetProperty("steps_offset").GetInt32() != 1 ||
            scheduler.GetProperty("clip_sample").GetBoolean() || scheduler.GetProperty("set_alpha_to_one").GetBoolean() ||
            Math.Abs(scheduler.GetProperty("beta_start").GetDouble() - 0.00085) > 1e-9 ||
            Math.Abs(scheduler.GetProperty("beta_end").GetDouble() - 0.012) > 1e-9)
            throw new InvalidDataException("Temporal model configuration does not match the validated graph profile.");
    }
}
