using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Onnx.SamAudio;
using Trackdub.Inference.SamAudio;

namespace Trackdub.Inference.Onnx.Tests.SamAudio;

public sealed class SamAudioRunnerTests
{
    /// <summary>Stand-in graphs: zero features and velocity, so the decoded latent is exactly the seeded noise.</summary>
    private sealed class FakeGraphs : ISamAudioGraphs
    {
        /// <summary>When set, the decoder returns this many samples regardless of the frame count.</summary>
        public int? DecodedSamples { get; init; }

        /// <summary>When set, the decoded stems follow the latent (target = its first channel per frame, residual = the negation) instead of being constant.</summary>
        public bool VaryingStems { get; init; }

        /// <summary>Residual level by one-based decoder call, so a test can emulate a collapsed first separation attempt.</summary>
        public Func<int, float>? BedLevel { get; init; }

        /// <summary>Called with the graph letter on every call, so a test can cancel at a chosen point of the run.</summary>
        public Action<char>? OnCall { get; init; }

        public int Decodes { get; private set; }

        /// <summary>Which graph each call used, in order: E(ncode), V(elocity), D(ecode).</summary>
        public List<char> Calls { get; } = [];

        public List<CancellationToken> Tokens { get; } = [];

        private void Observe(char graph, CancellationToken cancellationToken)
        {
            Calls.Add(graph);
            Tokens.Add(cancellationToken);
            OnCall?.Invoke(graph);
        }

        public float[]? DecodedLatent { get; private set; }

        public float[]? Message { get; private set; }

        public float[] Encode(float[] paddedWave, CancellationToken cancellationToken)
        {
            Observe('E', cancellationToken);
            Assert.Equal(0, paddedWave.Length % SamAudioModelConstants.HopLength);
            return new float[paddedWave.Length / SamAudioModelConstants.HopLength * SamAudioModelConstants.FeatureChannels];
        }

        public float[] Velocity(float time, float[] noisy, float[] features, CancellationToken cancellationToken)
        {
            Observe('V', cancellationToken);
            Assert.Equal(features.Length / SamAudioModelConstants.FeatureChannels * SamAudioModelConstants.LatentChannels, noisy.Length);
            return new float[noisy.Length];
        }

        public (float[] Target, float[] Residual) Decode(float[] latent, int frames, float[] message, CancellationToken cancellationToken)
        {
            Decodes++;
            Observe('D', cancellationToken);
            DecodedLatent = latent;
            Message = message;
            int samples = DecodedSamples ?? frames * SamAudioModelConstants.HopLength;
            if (VaryingStems)
            {
                float[] target = SamAudioRunnerTests.FrameValues(latent, samples);
                return (target, [.. target.Select(static v => -v)]);
            }

            float bed = BedLevel?.Invoke(Decodes) ?? 0.5f;
            return ([.. Enumerable.Repeat(1f, samples)], [.. Enumerable.Repeat(bed, samples)]);
        }
    }

    [Fact]
    public void Window_separation_decodes_the_seeded_noise_and_crops_to_the_window()
    {
        FakeGraphs graphs = new();
        float[] window = new float[4000];

        SamAudioFlowInputs inputs = new(new SamAudioRandom(5).Gaussian(3 * SamAudioModelConstants.LatentChannels), new SamAudioRandom(6).WatermarkMessage());

        (float[] speech, float[] bed) = SamAudioWindowSeparator.Separate(window, graphs, inputs, CancellationToken.None);

        Assert.Equal(4000, speech.Length);
        Assert.Equal(4000, bed.Length);
        Assert.Equal(inputs.Noise, graphs.DecodedLatent);
        Assert.Equal(inputs.WatermarkMessage, graphs.Message);
    }

    [Fact]
    public void Window_separation_rejects_a_decoder_that_returns_too_few_samples()
    {
        SamAudioFlowInputs inputs = new(new float[3 * SamAudioModelConstants.LatentChannels], new float[32]);

        Assert.Throws<InvalidOperationException>(() => SamAudioWindowSeparator.Separate(
            new float[4000], new FakeGraphs { DecodedSamples = 10 }, inputs, CancellationToken.None));
    }

    [Fact]
    public void Runner_separates_every_window_of_one_mono_stream_and_keeps_gain_through_the_crossfade()
    {
        FakeGraphs graphs = new();
        int length = 65 * SamAudioModelConstants.SampleRate;
        float[][] channels = [new float[length]];
        List<StemSeparationProgress> reports = [];

        SamAudioSeparation result = SamAudioSeparationRunner.Run(channels, graphs, new Progress(reports.Add), CancellationToken.None);

        Assert.Equal(3, result.WindowCount);
        Assert.Equal(3 * 6, graphs.Decodes); // one stream x 3 windows x 6 decode chunks per 30 s window
        Assert.Single(result.Speech);
        Assert.All(result.Speech, speech => Assert.All(speech.Where((_, i) => i % 9973 == 0), v => Assert.Equal(1f, v, 1e-5f)));
        Assert.All(result.Bed, bed => Assert.All(bed.Where((_, i) => i % 9973 == 0), v => Assert.Equal(0.5f, v, 1e-5f)));
        Assert.Equal(11, reports.Count);
        Assert.Equal(18, reports[^1].CompletedChunks);
        Assert.Equal(18, reports[^1].TotalChunks);
        AssertMonotonic(reports);
    }

    /// <summary>First latent channel of the frame each sample belongs to: a signal that differs from sample to sample.</summary>
    private static float[] FrameValues(float[] latent, int samples) =>
        [.. Enumerable.Range(0, samples).Select(i => latent[i / SamAudioModelConstants.HopLength * SamAudioModelConstants.LatentChannels])];

    [Fact]
    public void Runner_joins_overlapping_windows_exactly_like_a_manual_crossfade_of_the_window_stems()
    {
        // With zero velocity each window decodes to a function of its seeded noise, so the expected stems can be rebuilt
        // from the layout and the crossfade alone, overlap regions included.
        int length = 65 * SamAudioModelConstants.SampleRate;
        WindowLayout layout = new(length, SamAudioModelConstants.WindowSamples, SamAudioModelConstants.OverlapSamples);
        SamAudioRandom noise = new(SamAudioSeparationRunner.Seed);
        int windowFrames = layout.Window / SamAudioModelConstants.HopLength;
        List<float[]> speech = [.. layout.Starts().Select(_ => FrameValues(noise.Gaussian(windowFrames * SamAudioModelConstants.LatentChannels), layout.Window))];
        List<float[]> bed = [.. speech.Select(static piece => piece.Select(static v => -v).ToArray())];

        SamAudioSeparation result = SamAudioSeparationRunner.Run([new float[length]], new FakeGraphs { VaryingStems = true }, null, CancellationToken.None);

        // Each window is itself joined from decode chunks, so allow float rounding but nothing like a missing or shifted fade.
        float[] expectedSpeech = SamAudioCrossfade.Join(speech, layout);
        float[] expectedBed = SamAudioCrossfade.Join(bed, layout);
        Assert.Equal([expectedSpeech.Length, expectedBed.Length], [result.Speech.Single().Length, result.Bed.Single().Length]);
        Assert.InRange(expectedSpeech.Zip(result.Speech.Single(), (e, a) => Math.Abs(e - a)).Max(), 0f, 1e-4f);
        Assert.InRange(expectedBed.Zip(result.Bed.Single(), (e, a) => Math.Abs(e - a)).Max(), 0f, 1e-4f);
    }

    [Fact]
    public void Runner_runs_one_graph_at_a_time_across_all_windows()
    {
        // Encode every window, then run the flow on every window, then decode every window: a caller that leases a graph
        // for a whole pass never needs two graphs loaded together.
        FakeGraphs graphs = new();
        int length = 65 * SamAudioModelConstants.SampleRate;

        SamAudioSeparationRunner.Run([new float[length]], graphs, null, CancellationToken.None);

        string order = new([.. graphs.Calls]);
        int firstFlow = order.IndexOf('V');
        int firstDecode = order.IndexOf('D');
        Assert.Equal(3 * 6, order.Count(c => c == 'E')); // 3 windows x 6 encode chunks
        Assert.Equal(3 * 6, order.Count(c => c == 'D')); // 3 windows x 6 decode chunks
        Assert.True(order.LastIndexOf('E') < firstFlow);
        Assert.True(order.LastIndexOf('V') < firstDecode);
    }

    [Fact]
    public void Runner_is_reproducible_for_the_same_input()
    {
        float[][] channels = [new float[SamAudioModelConstants.SampleRate]];
        FakeGraphs first = new();
        FakeGraphs second = new();

        SamAudioSeparationRunner.Run(channels, first, null, CancellationToken.None);
        SamAudioSeparationRunner.Run(channels, second, null, CancellationToken.None);

        Assert.Equal(first.DecodedLatent, second.DecodedLatent);
        Assert.Equal(first.Message, second.Message);
    }

    [Fact]
    public void Runner_retries_an_anomalously_silent_native_residual()
    {
        // A seed can collapse the native residual to the codec noise floor even though the target is healthy.
        // The first 30-second attempt uses six decoder chunks; the retry must not reuse that collapsed bed.
        FakeGraphs graphs = new() { BedLevel = decode => decode <= 6 ? 0f : 0.25f };
        List<StemSeparationProgress> reports = [];

        SamAudioSeparation result = SamAudioSeparationRunner.Run(
            [new float[30 * SamAudioModelConstants.SampleRate]], graphs, new Progress(reports.Add), CancellationToken.None);

        Assert.True(SamAudioResidualHealth.Rms(result.Bed.Single()) > 0.01);
        Assert.Equal(12, graphs.Decodes); // two attempts x six decoder chunks; retry ran to completion
        Assert.All(reports, report => Assert.Equal(6, report.TotalChunks));
        Assert.Equal(6, reports[^1].CompletedChunks);
        AssertMonotonic(reports);
        // The retry continues from the previous attempt's progress instead of restarting at 0%.
        Assert.Contains(reports, report => report.CompletedChunks == 3);
        Assert.DoesNotContain(reports.Skip(1), report => report.CompletedChunks == 0);
        Assert.NotNull(result.Metadata);
        Assert.Equal("2026", result.Metadata[SamAudioSeparationRunner.SeedMetadataKey]);
        Assert.Equal("1", result.Metadata["sam_audio_seed_attempt"]);
        Assert.Equal("false", result.Metadata["sam_audio_residual_collapsed"]);
        Assert.False(string.IsNullOrWhiteSpace(result.Metadata[SamAudioSeparationRunner.ResidualRmsDbfsMetadataKey]));
    }

    [Fact]
    public void Runner_stops_after_the_bounded_retry_when_the_residual_stays_silent()
    {
        FakeGraphs graphs = new() { BedLevel = static _ => 0f };

        SamAudioSeparation result = SamAudioSeparationRunner.Run(
            [new float[30 * SamAudioModelConstants.SampleRate]], graphs, null, CancellationToken.None);

        Assert.Equal(0, SamAudioResidualHealth.Rms(result.Bed.Single()));
        Assert.Equal(12, graphs.Decodes); // two attempts x six decoder chunks, never an unbounded reroll
        Assert.NotNull(result.Metadata);
        Assert.Equal("2026", result.Metadata[SamAudioSeparationRunner.SeedMetadataKey]);
        Assert.Equal("1", result.Metadata["sam_audio_seed_attempt"]);
        Assert.Equal("true", result.Metadata["sam_audio_residual_collapsed"]);
        Assert.Equal("-999.00", result.Metadata[SamAudioSeparationRunner.ResidualRmsDbfsMetadataKey]);
    }

    [Fact]
    public void Runner_does_not_retry_a_healthy_native_residual()
    {
        FakeGraphs graphs = new();

        SamAudioSeparation result = SamAudioSeparationRunner.Run(
            [new float[30 * SamAudioModelConstants.SampleRate]], graphs, null, CancellationToken.None);

        Assert.Equal(6, graphs.Decodes);
        Assert.NotNull(result.Metadata);
        Assert.Equal("1234", result.Metadata[SamAudioSeparationRunner.SeedMetadataKey]);
        Assert.Equal("0", result.Metadata["sam_audio_seed_attempt"]);
        Assert.Equal("false", result.Metadata["sam_audio_residual_collapsed"]);
    }

    [Fact]
    public void Runner_honours_cancellation_between_windows()
    {
        using CancellationTokenSource cts = new();
        cts.Cancel();

        Assert.Throws<OperationCanceledException>(() =>
            SamAudioSeparationRunner.Run([new float[SamAudioModelConstants.SampleRate]], new FakeGraphs(), null, cts.Token));
    }

    [Fact]
    public void Runner_stops_mid_pass_when_cancelled_and_forwards_the_token_to_every_graph_call()
    {
        FakeGraphs oneWindow = new();
        SamAudioSeparationRunner.Run([new float[SamAudioModelConstants.SampleRate]], oneWindow, null, CancellationToken.None);
        int stepsPerWindow = oneWindow.Calls.Count(c => c == 'V');

        // Cancelling inside a pass ends it at its next check, and no later pass starts.
        foreach ((char stage, char later, int expectedCalls) in new[] { ('E', 'V', 1), ('V', 'D', stepsPerWindow), ('D', '\0', 1) })
        {
            using CancellationTokenSource cts = new();
            FakeGraphs graphs = new() { OnCall = call => { if (call == stage) { cts.Cancel(); } } };

            Assert.Throws<OperationCanceledException>(() =>
                SamAudioSeparationRunner.Run([new float[65 * SamAudioModelConstants.SampleRate]], graphs, null, cts.Token));

            Assert.All(graphs.Tokens, token => Assert.Equal(cts.Token, token));
            Assert.Equal(expectedCalls, graphs.Calls.Count(c => c == stage || c == later));
        }
    }

    [Fact]
    public void Runner_rejects_empty_ragged_or_stereo_input()
    {
        Assert.Throws<ArgumentException>(() => SamAudioSeparationRunner.Run([Array.Empty<float>()], new FakeGraphs(), null, CancellationToken.None));
        Assert.Throws<ArgumentException>(() => SamAudioSeparationRunner.Run([new float[10], new float[11]], new FakeGraphs(), null, CancellationToken.None));
        Assert.Throws<ArgumentException>(() => SamAudioSeparationRunner.Run([new float[10], new float[10]], new FakeGraphs(), null, CancellationToken.None));
    }

    [Fact]
    public void Engine_can_be_built_by_a_container_that_registers_only_the_runtime_planner()
    {
        // A DI container fills a defaulted parameter when it has no registration for it, as the benchmark host does
        // for IRuntimePlanningPreferences; without the default no public constructor is resolvable there.
        System.Reflection.ConstructorInfo constructor = Assert.Single(typeof(SamAudioStemSeparationEngine).GetConstructors());

        Assert.All(constructor.GetParameters().Skip(1), parameter => Assert.True(parameter.HasDefaultValue));
    }

    [Fact]
    public void Downmix_averages_the_channels()
    {
        float[] mono = SamAudioStemOutputs.DownmixToMono([[1f, 0f], [0f, 1f]]);

        Assert.Equal([0.5f, 0.5f], mono);
    }

    internal static void AssertMonotonic(IReadOnlyList<StemSeparationProgress> reports)
    {
        Assert.NotEmpty(reports);
        Assert.All(reports, report => Assert.True(report.TotalChunks > 0));
        int total = reports[0].TotalChunks;
        int previousCompleted = 0;
        double previousPercent = 0d;
        foreach (StemSeparationProgress report in reports)
        {
            Assert.Equal(total, report.TotalChunks);
            Assert.True(report.CompletedChunks >= previousCompleted, "Completed chunks moved backwards.");
            Assert.True(report.PercentComplete >= previousPercent, "Percent complete moved backwards.");
            previousCompleted = report.CompletedChunks;
            previousPercent = report.PercentComplete;
        }
    }

    private sealed class Progress(Action<StemSeparationProgress> report) : IProgress<StemSeparationProgress>
    {
        public void Report(StemSeparationProgress value) => report(value);
    }
}

