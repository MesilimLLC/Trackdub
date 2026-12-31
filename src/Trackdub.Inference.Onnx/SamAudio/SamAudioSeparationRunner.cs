using System.Globalization;
using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.SamAudio;

namespace Trackdub.Inference.Onnx.SamAudio;

/// <summary>
/// Separates the single official mono input stream in overlapping 30 s windows and crossfades the windows back
/// together. Work runs in three passes (encode every window, run the flow on every window, decode every window)
/// so a caller that leases one graph at a time holds a single lease per pass instead of all three at once. Windows
/// are cut from the source on the fly and decoded
/// windows are accumulated straight into the output, so memory stays near the size of the input and output rather than
/// holding every window and piece as well.
/// </summary>
internal static class SamAudioSeparationRunner
{
    internal const string SeedMetadataKey = "sam_audio_seed";
    internal const string ResidualRmsDbfsMetadataKey = "sam_audio_residual_rms_dbfs";

    /// <summary>Base seed so a rerun of the same job gives the same stems.</summary>
    public const int Seed = SamAudioConstants.Seed;

    /// <summary>Second seed used only when the first native residual is anomalously silent.</summary>
    public const int RetrySeed = 2026;

    /// <summary>One initial attempt plus one bounded retry. A persistent collapse is handled by the caller's
    /// single-attempt text-only fallback, not by unbounded rerolling.</summary>
    public const int MaxAttempts = 2;

    public static SamAudioSeparation Run(
        float[][] channels,
        ISamAudioGraphs graphs,
        IProgress<StemSeparationProgress>? progress,
        CancellationToken cancellationToken)
    {
        ValidateInputs(channels, graphs);
        WindowLayout layout = CreateLayout(channels);
        int stepsPerAttempt = StepsPerAttempt(channels, layout);
        SamAudioProgressTracker tracker = new(progress, stepsPerAttempt, MaxAttempts);
        SamAudioSeparation separation = RunAttempts(channels, layout, graphs, tracker, MaxAttempts, cancellationToken);
        tracker.Complete();
        return separation;
    }

    /// <summary>Number of progress steps one separation attempt reports for this mono input.</summary>
    internal static int StepsPerAttempt(float[][] channels)
    {
        ArgumentNullException.ThrowIfNull(channels);
        ValidateChannels(channels);
        WindowLayout layout = CreateLayout(channels);
        return StepsPerAttempt(channels, layout);
    }

    /// <summary>Runs this prompt's bounded attempts while sharing one progress range with any fallback call.</summary>
    internal static SamAudioSeparation RunWithProgress(
        float[][] channels,
        ISamAudioGraphs graphs,
        SamAudioProgressTracker progress,
        int maxAttempts,
        CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(progress);
        ValidateInputs(channels, graphs);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maxAttempts);
        WindowLayout layout = CreateLayout(channels);
        return RunAttempts(channels, layout, graphs, progress, maxAttempts, cancellationToken);
    }

    private static SamAudioSeparation RunAttempts(
        float[][] channels,
        WindowLayout layout,
        ISamAudioGraphs graphs,
        SamAudioProgressTracker progress,
        int maxAttempts,
        CancellationToken cancellationToken)
    {
        for (int attempt = 0; attempt < maxAttempts; attempt++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            int seed = attempt == 0 ? Seed : RetrySeed;
            // Every attempt owns a fixed slice of the shared progress range, so a retry resumes
            // above the previous attempt's progress instead of restarting at 0%.
            progress.BeginAttempt();
            Passes passes = new(graphs, progress, cancellationToken);
            float[][] features = passes.Encode(channels, layout);
            float[][] latents = passes.Flow(features, layout, new SamAudioRandom(seed));
            SamAudioSeparation separation = passes.Decode(latents, layout, new SamAudioRandom(seed + 1));
            bool collapsed = SamAudioResidualHealth.IsAnomalouslySilent(separation);
            if (!collapsed || attempt == maxAttempts - 1)
            {
                return separation with { Metadata = AttemptMetadata(separation, seed, attempt, collapsed) };
            }
        }

        throw new InvalidOperationException("SAM-Audio separation did not complete an attempt.");
    }

    private static void ValidateInputs(float[][] channels, ISamAudioGraphs graphs)
    {
        ArgumentNullException.ThrowIfNull(channels);
        ArgumentNullException.ThrowIfNull(graphs);
        ValidateChannels(channels);
    }

    private static void ValidateChannels(float[][] channels)
    {
        if (channels.Length != 1)
        {
            throw new ArgumentException(
                "Official SAM-Audio runs one mono stream; mix input channels before calling the runner.",
                nameof(channels));
        }

        int length = channels[0].Length;
        if (length == 0 || channels.Any(channel => channel.Length != length))
        {
            throw new ArgumentException("Channels must be non-empty and equal in length.", nameof(channels));
        }
    }

    private static WindowLayout CreateLayout(float[][] channels) =>
        new(channels[0].Length, SamAudioModelConstants.WindowSamples, SamAudioModelConstants.OverlapSamples);

    private static int StepsPerAttempt(float[][] channels, WindowLayout layout) =>
        channels.Length * layout.Starts().Length * 3;

    private static Dictionary<string, string> AttemptMetadata(
        SamAudioSeparation separation, int seed, int attempt, bool collapsed)
    {
        Dictionary<string, string> metadata = separation.Metadata is null
            ? new(StringComparer.Ordinal)
            : new(separation.Metadata, StringComparer.Ordinal);
        metadata["sam_audio_seed_policy"] = "bounded-residual-retry-v1";
        metadata[SeedMetadataKey] = seed.ToString(CultureInfo.InvariantCulture);
        metadata["sam_audio_seed_attempt"] = attempt.ToString(CultureInfo.InvariantCulture);
        metadata["sam_audio_residual_collapsed"] = collapsed ? "true" : "false";
        metadata[ResidualRmsDbfsMetadataKey] = FormatDb(
            separation.Bed.Length == 1 ? SamAudioResidualHealth.Rms(separation.Bed[0]) : 0d);
        return metadata;
    }

    private static string FormatDb(double rms) =>
        (rms > 0d ? 20d * Math.Log10(rms) : -999d).ToString("F2", CultureInfo.InvariantCulture);

    private sealed class Passes(
        ISamAudioGraphs graphs,
        SamAudioProgressTracker progress,
        CancellationToken cancellationToken)
    {
        /// <summary>Features of every window in window order for the single mono stream.</summary>
        public float[][] Encode(float[][] channels, WindowLayout layout)
        {
            int[] starts = layout.Starts();
            float[][] features = new float[channels.Length * starts.Length][];
            for (int i = 0; i < features.Length; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                features[i] = SamAudioWindowSeparator.Encode(CutWindow(channels, layout, starts, i), graphs, cancellationToken);
                progress.ReportStep();
            }

            return features;
        }

        public float[][] Flow(float[][] features, WindowLayout layout, SamAudioRandom random)
        {
            int[] starts = layout.Starts();
            float[][] latents = new float[features.Length][];
            for (int i = 0; i < features.Length; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int frames = features[i].Length / SamAudioModelConstants.FeatureChannels;
                if (graphs is OrtSamAudioGraphs onnxGraphs)
                {
                    int start = starts[i % starts.Length];
                    onnxGraphs.PrepareWindow(start, frames, Math.Min(layout.Window, layout.Length - start));
                }
                latents[i] = SamAudioWindowSeparator.Flow(
                    features[i], random.Gaussian(frames * SamAudioModelConstants.LatentChannels), graphs, cancellationToken);
                features[i] = [];
                progress.ReportStep();
            }

            return latents;
        }

        public SamAudioSeparation Decode(float[][] latents, WindowLayout layout, SamAudioRandom random)
        {
            int[] starts = layout.Starts();
            int channelCount = latents.Length / starts.Length;
            SamAudioCrossfade[] speech = [.. Enumerable.Range(0, channelCount).Select(_ => new SamAudioCrossfade(layout))];
            SamAudioCrossfade[] bed = [.. Enumerable.Range(0, channelCount).Select(_ => new SamAudioCrossfade(layout))];
            for (int i = 0; i < latents.Length; i++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                (int channel, int window) = (i / starts.Length, i % starts.Length);
                int windowLength = Math.Min(layout.Window, layout.Length - starts[window]);
                (float[] windowSpeech, float[] windowBed) = SamAudioWindowSeparator.Decode(
                    latents[i], new SamAudioDecodeRequest(windowLength, random.WatermarkMessage()), graphs, cancellationToken);
                latents[i] = [];
                speech[channel].Add(windowSpeech, starts[window], window, starts.Length);
                bed[channel].Add(windowBed, starts[window], window, starts.Length);
                progress.ReportStep();
            }

            return new SamAudioSeparation(
                [.. speech.Select(static channel => channel.Normalized())],
                [.. bed.Select(static channel => channel.Normalized())],
                starts.Length);
        }

        private static float[] CutWindow(float[][] channels, WindowLayout layout, int[] starts, int index)
        {
            int channel = index / starts.Length;
            int start = starts[index % starts.Length];
            return channels[channel].AsSpan(start, Math.Min(layout.Window, layout.Length - start)).ToArray();
        }
    }
}
