using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Onnx.AudioCpp;

namespace Trackdub.Inference.Onnx.SamAudio;

/// <summary>
/// Runs SAM-Audio on audio.cpp's Vulkan backend, with the same windows, crossfade, prompt and step count as the ONNX
/// lane. The model downmixes its input, so each channel is separated on its own to keep a stereo bed. The model is
/// loaded for one job and freed afterwards, because it is outside the ONNX session pool and its memory accounting.
/// </summary>
internal sealed class SamAudioVulkanSeparator(ISamAudioCppRuntime runtime) : ISamAudioSeparator
{
    /// <summary>The ONNX export has this prompt's embedding baked in.</summary>
    internal const string Prompt = "speech";

    public Task<SamAudioSeparation> SeparateAsync(
        SamAudioSeparatorRequest request,
        IProgress<StemSeparationProgress>? progress,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(request);
        return Task.Run(() => Separate(request, progress, cancellationToken), cancellationToken);
    }

    private SamAudioSeparation Separate(
        SamAudioSeparatorRequest request,
        IProgress<StemSeparationProgress>? progress,
        CancellationToken cancellationToken)
    {
        string modelPath = request.Plan.ModelEntryPath ?? throw new FileNotFoundException("SAM-Audio model file unavailable.");
        float[][] channels = request.Channels;
        WindowLayout layout = new(channels[0].Length, SamAudioModelConstants.WindowSamples, SamAudioModelConstants.OverlapSamples);
        int[] starts = layout.Starts();
        int total = channels.Length * starts.Length;
        progress?.Report(new StemSeparationProgress(0, total, 0d, 1d));

        using ISamAudioCppSession session = runtime.Open(modelPath);
        SamAudioCrossfade[] speech = [.. channels.Select(_ => new SamAudioCrossfade(layout))];
        SamAudioCrossfade[] bed = [.. channels.Select(_ => new SamAudioCrossfade(layout))];
        for (int i = 0; i < total; i++)
        {
            // audio.cpp cannot stop a running window, so cancellation takes effect between windows.
            cancellationToken.ThrowIfCancellationRequested();
            (int channel, int window) = (i / starts.Length, i % starts.Length);
            float[] samples = channels[channel].AsSpan(starts[window], Math.Min(layout.Window, layout.Length - starts[window])).ToArray();
            SamAudioCppStems stems = session.Separate(
                samples, new SamAudioCppSettings(Prompt, SamAudioSeparationRunner.Seed + i, SamAudioModelConstants.OdeSteps));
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
