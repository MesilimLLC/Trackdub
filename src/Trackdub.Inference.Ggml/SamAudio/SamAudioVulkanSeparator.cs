using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Ggml.AudioCpp;
using Trackdub.Inference.SamAudio;

namespace Trackdub.Inference.Ggml.SamAudio;

/// <summary>
/// Runs SAM-Audio on audio.cpp's Vulkan backend with the same official mono target/native-residual semantics, prompt and
/// step count as the ONNX lane, but shorter windows: 8 s with 2 s overlap, not the ONNX model card's 30 s/5 s. That
/// adaptation keeps audio.cpp decode memory within consumer-GPU limits and is reported explicitly as non-official
/// windowing. The model is loaded for one job and freed afterwards because it is outside the ONNX session pool.
/// </summary>
internal sealed class SamAudioVulkanSeparator(ISamAudioCppRuntime runtime) : ISamAudioSeparator
{
    /// <summary>The ONNX export has this prompt's embedding baked in.</summary>
    internal const string Prompt = "speech";

    /// <summary>
    /// audio.cpp decodes a window in one piece, which takes about 300 MB per second of audio: the ONNX lane's 30 s windows
    /// ran out of memory on a 12 GB card. 8 s peaks at about 4.8 GB in total, within reach of an 8 GB card, and scored
    /// within 0.4 dB of 20 s windows.
    /// </summary>
    internal const int WindowSamples = 8 * SamAudioConstants.SampleRate;

    internal const int OverlapSamples = 2 * SamAudioConstants.SampleRate;

    public Task<SamAudioSeparation> SeparateAsync(
        SamAudioSeparatorRequest request,
        IProgress<StemSeparationProgress>? progress,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (request.Prompt is not null)
        {
            throw new NotSupportedException("The Vulkan SAM-Audio runtime does not support custom or temporal prompts.");
        }
        return Task.Run(() => SeparateCoreAsync(request, progress, cancellationToken), cancellationToken);
    }

    private async Task<SamAudioSeparation> SeparateCoreAsync(
        SamAudioSeparatorRequest request,
        IProgress<StemSeparationProgress>? progress,
        CancellationToken cancellationToken)
    {
        string modelPath = request.Plan.ModelEntryPath ?? throw new FileNotFoundException("SAM-Audio model file unavailable.");
        float[][] channels = request.Channels;
        if (channels.Length != 1)
        {
            throw new ArgumentException(
                "Official SAM-Audio runs one mono stream; mix input channels before calling the Vulkan separator.",
                nameof(request));
        }

        WindowLayout layout = new(channels[0].Length, WindowSamples, OverlapSamples);
        int[] starts = layout.Starts();
        int total = channels.Length * starts.Length;
        progress?.Report(new StemSeparationProgress(0, total, 0d, 1d));

        using ISamAudioCppSession session = await runtime
            .OpenAsync(modelPath, request.Plan.DeviceIndex, request.Plan.StrictAdmission, cancellationToken)
            .ConfigureAwait(false);
        SamAudioCrossfade[] speech = [.. channels.Select(_ => new SamAudioCrossfade(layout))];
        SamAudioCrossfade[] bed = [.. channels.Select(_ => new SamAudioCrossfade(layout))];
        for (int i = 0; i < total; i++)
        {
            // audio.cpp cannot stop a running window, so cancellation takes effect between windows.
            cancellationToken.ThrowIfCancellationRequested();
            (int channel, int window) = (i / starts.Length, i % starts.Length);
            float[] samples = channels[channel].AsSpan(starts[window], Math.Min(layout.Window, layout.Length - starts[window])).ToArray();
            SamAudioCppStems stems = session.Separate(
                samples, new SamAudioCppSettings(Prompt, SamAudioConstants.Seed + i, SamAudioConstants.OdeSteps));
            speech[channel].Add(Usable(stems.Target, samples.Length), starts[window], window, starts.Length);
            bed[channel].Add(Usable(stems.Residual, samples.Length), starts[window], window, starts.Length);
            progress?.Report(new StemSeparationProgress(i + 1, total, (double)(i + 1) / total, 1d));
        }

        return new SamAudioSeparation(
            [.. speech.Select(static channel => channel.Normalized())],
            [.. bed.Select(static channel => channel.Normalized())],
            starts.Length,
            new Dictionary<string, string>(StringComparer.Ordinal)
            {
                ["selected_provider"] = "vulkan",
                ["bootstrap_detail"] = $"audio.cpp {session.LibraryVersion} on {session.DeviceDescription}.",
                ["device"] = session.DeviceDescription,
                ["window_seconds"] = "8",
                ["window_overlap_seconds"] = "2",
                ["window_semantics"] = "audiocpp-memory-adapted-not-official-model-card",
            });
    }

    /// <summary>
    /// Trims the codec's padding. A driver fault can surface as missing or non-finite samples with a success status, so
    /// that fails the job instead of writing silence or noise as a stem.
    /// </summary>
    internal static float[] Usable(float[] output, int length)
    {
        if (output.Length < length)
        {
            throw new InvalidOperationException($"audio.cpp returned {output.Length} samples for a window of {length}.");
        }

        float[] trimmed = output.AsSpan(0, length).ToArray();
        return trimmed.All(float.IsFinite)
            ? trimmed
            : throw new InvalidOperationException("audio.cpp returned samples that are not finite numbers.");
    }
}
