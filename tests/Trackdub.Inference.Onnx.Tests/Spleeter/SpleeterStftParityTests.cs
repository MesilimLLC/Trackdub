using Trackdub.Inference.Onnx.Spleeter;

namespace Trackdub.Inference.Onnx.Tests.Spleeter;

/// <summary>
/// STFT parity locks for the sherpa-onnx Spleeter 2stems export path
/// (scripts/spleeter/separate_onnx.py). Absolute contract values are asserted
/// on <see cref="SpleeterModelConstants"/> so a constants regression cannot
/// silently pass by changing both implementation and test oracle together.
/// </summary>
public sealed class SpleeterStftParityTests
{
    // Literals lock the sherpa contract independently of SpleeterModelConstants.
    private const int Nfft = 4096;
    private const int Hop = 1024;
    private const int MaxFreqs = 1024;
    private const int PadTo = 512;
    private const int SampleRate = 44100;

    private static int ExpectedBaseFrames(int sampleCount) =>
        sampleCount >= Nfft ? 1 + ((sampleCount - Nfft) / Hop) : 1;

    private static int ExpectedTargetFrames(int sampleCount) =>
        SpleeterModelConstants.PadTimeFrames(ExpectedBaseFrames(sampleCount));

    private static float[] MakeSine(int sampleCount, double frequencyHz, double amplitude = 0.5)
    {
        var samples = new float[sampleCount];
        for (int i = 0; i < sampleCount; i++)
        {
            samples[i] = (float)(amplitude * Math.Sin(2.0 * Math.PI * frequencyHz * i / SampleRate));
        }

        return samples;
    }

    [Fact]
    public void Constants_match_sherpa_onnx_stft_literals()
    {
        Assert.Equal(Nfft, SpleeterModelConstants.Nfft);
        Assert.Equal(Hop, SpleeterModelConstants.Hop);
        Assert.Equal(MaxFreqs, SpleeterModelConstants.MaxFreqBins);
        Assert.Equal(PadTo, SpleeterModelConstants.TimePad);
        Assert.Equal(SampleRate, SpleeterModelConstants.TargetSampleRate);
        Assert.Equal(PadTo, SpleeterStftProcessor.PadTo);
    }

    [Fact]
    public void PadTimeFrames_matches_sherpa_rule_including_exact_multiples()
    {
        // separate_onnx.py: padding = 512 - (n % 512); always > 0 for n > 0.
        Assert.Equal(2 * PadTo, SpleeterModelConstants.PadTimeFrames(PadTo));
        Assert.Equal(3 * PadTo, SpleeterModelConstants.PadTimeFrames(2 * PadTo));
        Assert.Equal(PadTo, SpleeterModelConstants.PadTimeFrames(1));
        Assert.Equal(2 * PadTo, SpleeterModelConstants.PadTimeFrames(PadTo + 1));
        Assert.Equal(PadTo, SpleeterModelConstants.PadTimeFrames(0));
    }

    [Fact]
    public void Forward_pads_time_frames_to_multiple_of_512()
    {
        var processor = new SpleeterStftProcessor();
        float[] sine = MakeSine(SampleRate * 2, 440);

        (_, _, int targetFrames) = processor.Forward(sine);

        Assert.Equal(ExpectedTargetFrames(sine.Length), targetFrames);
        Assert.Equal(0, targetFrames % PadTo);
        Assert.True(targetFrames > ExpectedBaseFrames(sine.Length));
    }

    [Fact]
    public void Forward_exact_frame_multiple_gets_additional_sherpa_pad_block()
    {
        var processor = new SpleeterStftProcessor();
        int sampleCount = Nfft + ((PadTo - 1) * Hop);
        Assert.Equal(PadTo, ExpectedBaseFrames(sampleCount));

        float[] samples = MakeSine(sampleCount, 440, amplitude: 0.25);
        (_, _, int targetFrames) = processor.Forward(samples);

        Assert.Equal(2 * PadTo, targetFrames);
    }

    [Fact]
    public void Forward_short_input_yields_at_least_one_padded_frame_block()
    {
        var processor = new SpleeterStftProcessor();
        float[] shortInput = MakeSine(Nfft - 1, 440);

        (_, _, int targetFrames) = processor.Forward(shortInput);

        Assert.Equal(1, ExpectedBaseFrames(shortInput.Length));
        Assert.Equal(PadTo, targetFrames);
    }

    [Fact]
    public void Forward_magnitude_and_phase_lengths_are_targetFrames_times_1024()
    {
        var processor = new SpleeterStftProcessor();
        float[] sine = MakeSine(SampleRate * 2, 440);

        (float[] mag, float[] phase, int targetFrames) = processor.Forward(sine);

        Assert.Equal(targetFrames * MaxFreqs, mag.Length);
        Assert.Equal(targetFrames * MaxFreqs, phase.Length);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1024)]
    [InlineData(2048)]
    [InlineData(3072)]
    public void Forward_unit_impulse_mag_at_bin_zero_matches_periodic_hann_tap(int sampleIndex)
    {
        // Locks the production window via STFT output, not a standalone formula.
        // FFT of windowed impulse e[sampleIndex] → X[k] = w[sampleIndex] for all k;
        // kept-bin magnitude at k=0 is |w[sampleIndex]|.
        var processor = new SpleeterStftProcessor();
        var impulse = new float[Nfft];
        impulse[sampleIndex] = 1f;

        (float[] mag, float[] phase, int targetFrames) = processor.Forward(impulse);
        Assert.Equal(SpleeterModelConstants.PadTimeFrames(1), targetFrames);

        double expectedWindow =
            0.5 * (1.0 - Math.Cos(2.0 * Math.PI * sampleIndex / Nfft));
        float actual = mag[0];
        Assert.InRange(actual, (float)expectedWindow - 1e-3f, (float)expectedWindow + 1e-3f);
        Assert.Equal(0f, phase[0], 3);
    }

    [Theory]
    [InlineData(440)]
    [InlineData(1000)]
    public void Forward_sine_peaks_near_expected_frequency_bin(int frequencyHz)
    {
        var processor = new SpleeterStftProcessor();
        float[] sine = MakeSine(SampleRate * 2, frequencyHz, amplitude: 0.5);

        (float[] mag, _, int targetFrames) = processor.Forward(sine);
        int expectedBin = (int)Math.Round((double)frequencyHz * Nfft / SampleRate);
        Assert.InRange(expectedBin, 0, MaxFreqs - 1);

        int frame = Math.Min(4, Math.Max(0, ExpectedBaseFrames(sine.Length) - 2));
        int offset = frame * MaxFreqs;

        int peakBin = 0;
        float peak = mag[offset];
        for (int k = 1; k < MaxFreqs; k++)
        {
            if (mag[offset + k] > peak)
            {
                peak = mag[offset + k];
                peakBin = k;
            }
        }

        Assert.InRange(peakBin, expectedBin - 2, expectedBin + 2);
        Assert.True(peak > 0f);
        Assert.True(targetFrames >= 2);
    }

    [Fact]
    public void Inverse_reconstructs_signal_with_mask_identity_on_kept_bins()
    {
        var processor = new SpleeterStftProcessor();
        float[] sine = MakeSine(SampleRate, 440, amplitude: 0.5);

        (float[] mag, float[] phase, int targetFrames) = processor.Forward(sine);
        float[] reconstructed = processor.Inverse(mag, phase, targetFrames, sine.Length);

        Assert.Equal(sine.Length, reconstructed.Length);

        int start = Hop * 2;
        int end = Math.Min(sine.Length - Hop, ExpectedBaseFrames(sine.Length) * Hop);
        Assert.True(end > start);

        double num = 0, den = 0;
        for (int i = start; i < end; i++)
        {
            num += (double)sine[i] * reconstructed[i];
            den += (double)sine[i] * sine[i];
        }

        Assert.True(den > 0);
        double scale = num / den;
        Assert.InRange(scale, 0.7, 1.3);

        double rmsError = 0;
        for (int i = start; i < end; i++)
        {
            double err = sine[i] - (scale * reconstructed[i]);
            rmsError += err * err;
        }

        rmsError = Math.Sqrt(rmsError / (end - start));
        double rmsSignal = Math.Sqrt(den / (end - start));
        Assert.True(rmsError < (0.25 * rmsSignal) + 1e-4,
            $"RMS error {rmsError} too large vs signal RMS {rmsSignal} (scale={scale}).");
    }

    [Fact]
    public void Forward_out_of_range_samples_are_zero_padded_not_wrapped()
    {
        var processor = new SpleeterStftProcessor();
        var impulse = new float[Nfft];
        impulse[0] = 1f;

        (float[] mag, float[] phase, int targetFrames) = processor.Forward(impulse);

        Assert.Equal(SpleeterModelConstants.PadTimeFrames(1), targetFrames);
        int lateFrame = targetFrames - 1;
        int offset = lateFrame * MaxFreqs;
        float lateEnergy = 0f;
        for (int k = 0; k < MaxFreqs; k++)
        {
            lateEnergy += mag[offset + k];
        }

        Assert.True(lateEnergy < 1e-3f, $"Late-frame energy {lateEnergy} suggests wrap-around instead of zero pad.");
        Assert.True(phase.Length == mag.Length);
    }

    [Fact]
    public void GetTargetFrameCount_matches_legacy_forward_target()
    {
        var processor = new SpleeterStftProcessor();
        foreach (int n in new[] { 1, Nfft, Nfft + Hop, Nfft + (PadTo * Hop), Nfft + (PadTo * Hop) + 1 })
        {
            Assert.Equal(ExpectedTargetFrames(n), processor.GetTargetFrameCount(n));
        }
    }

    [Fact]
    public void BlockPipeline_matches_global_forward_mask_inverse_per_sample()
    {
        // >1 split: baseFrames must exceed PadTo -> n > Nfft + PadTo*Hop (~12s at 44.1kHz).
        const int n = Nfft + (PadTo * Hop) + 777;
        var processor = new SpleeterStftProcessor();
        float[] left = MakeSine(n, 440, 0.4);
        float[] right = MakeSine(n, 660, 0.3);

        int targetFrames = processor.GetTargetFrameCount(n);
        int actualFrames = processor.GetReconstructionFrameCount(n);
        int officialLength = ((actualFrames - 1) * Hop) + Nfft;
        Assert.Equal(ExpectedTargetFrames(n), targetFrames);
        int numSplits = targetFrames / PadTo;
        Assert.True(numSplits > 1);

        // Global reference: full Forward per channel, deterministic mask function of global
        // (channel, frame, bin), soft masks, and independent per-channel Inverse. This is the
        // same channel-preserving reconstruction separate_onnx.py performs before sf.write.
        (float[] leftMag, float[] leftPhase, int leftFrames) = processor.Forward(left);
        (float[] rightMag, float[] rightPhase, int _) = processor.Forward(right);
        Assert.Equal(targetFrames, leftFrames);
        int channelStride = targetFrames * MaxFreqs;

        float MaskVocals(int ch, int f, int k) => 0.2f + (0.6f * (((ch * 7) + (f * 3) + k) % 11) / 11f);
        float MaskAcc(int ch, int f, int k) => 0.1f + (0.8f * (((ch * 13) + (f * 5) + k) % 17) / 17f);

        var vocalsLeftMasked = new float[channelStride];
        var accLeftMasked = new float[channelStride];
        var vocalsRightMasked = new float[channelStride];
        var accRightMasked = new float[channelStride];
        for (int f = 0; f < targetFrames; f++)
        {
            for (int k = 0; k < MaxFreqs; k++)
            {
                int i = (f * MaxFreqs) + k;
                float vL = MaskVocals(0, f, k);
                float aL = MaskAcc(0, f, k);
                float vR = MaskVocals(1, f, k);
                float aR = MaskAcc(1, f, k);
                SpleeterModelConstants.ComputeSoftMasks(vL, aL, out float maskVocalsL, out float maskAccL);
                SpleeterModelConstants.ComputeSoftMasks(vR, aR, out float maskVocalsR, out float maskAccR);
                vocalsLeftMasked[i] = leftMag[i] * maskVocalsL;
                accLeftMasked[i] = leftMag[i] * maskAccL;
                vocalsRightMasked[i] = rightMag[i] * maskVocalsR;
                accRightMasked[i] = rightMag[i] * maskAccR;
            }
        }

        float[] refVocalsL = processor.Inverse(vocalsLeftMasked, leftPhase, actualFrames, officialLength);
        float[] refVocalsR = processor.Inverse(vocalsRightMasked, rightPhase, actualFrames, officialLength);
        float[] refAccL = processor.Inverse(accLeftMasked, leftPhase, actualFrames, officialLength);
        float[] refAccR = processor.Inverse(accRightMasked, rightPhase, actualFrames, officialLength);

        // New block path: one pad-block at a time, block-local mask slices of the same
        // global function, independent stereo overlap-add, then shared normalization.
        var vocalsStereo = new float[2 * n];
        var accStereo = new float[2 * n];
        var windowSum = new float[n];
        for (int split = 0; split < numSplits; split++)
        {
            int startFrame = split * PadTo;
            using SpleeterStftBlock block = processor.ForwardBlock(left, right, startFrame, PadTo);
            Assert.Equal(PadTo, block.FrameCount);
            Assert.Equal(2 * PadTo * MaxFreqs, block.Magnitudes.Length); // bounded, not audio-scaled

            var vocalsMask = new float[2 * PadTo * MaxFreqs];
            var accMask = new float[2 * PadTo * MaxFreqs];
            for (int ch = 0; ch < 2; ch++)
            {
                for (int f = 0; f < PadTo; f++)
                {
                    for (int k = 0; k < MaxFreqs; k++)
                    {
                        int blockIndex = (((ch * PadTo) + f) * MaxFreqs) + k;
                        vocalsMask[blockIndex] = MaskVocals(ch, startFrame + f, k);
                        accMask[blockIndex] = MaskAcc(ch, startFrame + f, k);
                    }
                }
            }

            int validFrames = Math.Clamp(actualFrames - (split * PadTo), 0, PadTo);
            processor.OverlapAddMaskedBlock(
                block, vocalsMask, accMask, vocalsStereo, accStereo, windowSum,
                validFrames, TestContext.Current.CancellationToken);
        }

        SpleeterStftProcessor.NormalizeOverlapAdd(vocalsStereo, accStereo, windowSum);

        float maxDiff = 0f;
        for (int i = 0; i < officialLength; i++)
        {
            maxDiff = Math.Max(maxDiff, Math.Abs(refVocalsL[i] - vocalsStereo[i]));
            maxDiff = Math.Max(maxDiff, Math.Abs(refVocalsR[i] - vocalsStereo[n + i]));
            maxDiff = Math.Max(maxDiff, Math.Abs(refAccL[i] - accStereo[i]));
            maxDiff = Math.Max(maxDiff, Math.Abs(refAccR[i] - accStereo[n + i]));
        }

        Assert.True(maxDiff < 1e-5f, $"block overlap-add drifted {maxDiff} from legacy pipeline");
    }

    [Fact]
    public void ForwardBlock_matches_global_forward_slice()
    {
        const int n = Nfft + (PadTo * Hop) + 500;
        var processor = new SpleeterStftProcessor();
        float[] left = MakeSine(n, 330, 0.35);
        float[] right = MakeSine(n, 550, 0.25);

        (float[] leftMag, float[] leftPhase, int targetFrames) = processor.Forward(left);
        (float[] rightMag, float[] rightPhase, _) = processor.Forward(right);

        int startFrame = PadTo; // second split; exercises non-zero frame origins
        using SpleeterStftBlock block = processor.ForwardBlock(left, right, startFrame, PadTo);
        ReadOnlySpan<float> blockMag = block.Magnitudes.Span;
        ReadOnlySpan<float> blockPhase = block.Phases.Span;

        for (int f = 0; f < PadTo; f++)
        {
            int globalOffset = (startFrame + f) * MaxFreqs;
            int leftOffset = f * MaxFreqs;
            int rightOffset = (PadTo + f) * MaxFreqs;
            for (int k = 0; k < MaxFreqs; k++)
            {
                Assert.Equal(leftMag[globalOffset + k], blockMag[leftOffset + k]);
                Assert.Equal(rightMag[globalOffset + k], blockMag[rightOffset + k]);
                Assert.Equal(leftPhase[globalOffset + k], blockPhase[leftOffset + k]);
                Assert.Equal(rightPhase[globalOffset + k], blockPhase[rightOffset + k]);
            }
        }
    }

    [Fact]
    public void OverlapAddMaskedBlock_validates_lengths()
    {
        var processor = new SpleeterStftProcessor();
        float[] mono = MakeSine(Nfft + Hop, 220, 0.2f);
        using SpleeterStftBlock block = processor.ForwardBlock(mono, mono, 0, PadTo);
        int blockElems = 2 * PadTo * MaxFreqs;
        var mask = new float[blockElems];
        var outBuf = new float[2 * mono.Length];
        var winSum = new float[mono.Length];

        Assert.Throws<ArgumentException>(() =>
            processor.OverlapAddMaskedBlock(
                block, new float[4], mask, outBuf, outBuf, winSum,
                PadTo, TestContext.Current.CancellationToken));
        Assert.Throws<ArgumentException>(() =>
            processor.OverlapAddMaskedBlock(
                block, mask, mask, outBuf, outBuf, new float[4],
                PadTo, TestContext.Current.CancellationToken));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            processor.OverlapAddMaskedBlock(
                block, mask, mask, outBuf, outBuf, winSum,
                PadTo + 1, TestContext.Current.CancellationToken));
        Assert.Throws<ArgumentOutOfRangeException>(() => processor.ForwardBlock(mono, mono, -1, PadTo));
    }

    [Fact]
    public void OverlapAddMaskedBlock_preserves_a_left_only_signal_without_channel_averaging()
    {
        // sherpa-onnx separate_onnx.py reconstructs and writes both channels independently.
        // Averaging them (or applying a 0.5 channel scale) changes the product stem.
        int n = Nfft + Hop;
        var processor = new SpleeterStftProcessor();
        float[] left = MakeSine(n, 440, 0.5);
        float[] right = new float[n];
        using SpleeterStftBlock block = processor.ForwardBlock(left, right, 0, PadTo);
        int blockElems = 2 * PadTo * MaxFreqs;
        var vocalsMask = new float[blockElems];
        var accMask = new float[blockElems];
        for (int i = 0; i < blockElems; i++)
        {
            vocalsMask[i] = 1f;
            accMask[i] = 0f;
        }

        var vocals = new float[2 * n];
        var accompaniment = new float[2 * n];
        var windowSum = new float[n];
        processor.OverlapAddMaskedBlock(
            block, vocalsMask, accMask, vocals, accompaniment, windowSum,
            validFrameCount: 2, TestContext.Current.CancellationToken);
        SpleeterStftProcessor.NormalizeOverlapAdd(vocals, accompaniment, windowSum);

        int start = Hop * 2;
        double signalEnergy = 0;
        double errorEnergy = 0;
        for (int i = start; i < n; i++)
        {
            signalEnergy += (double)left[i] * left[i];
            double error = left[i] - vocals[i];
            errorEnergy += error * error;
            Assert.Equal(0f, vocals[n + i]);
        }

        Assert.True(signalEnergy > 0);
        Assert.True(errorEnergy < 0.01 * signalEnergy,
            $"Left-channel reconstruction error {errorEnergy} was not negligible against signal energy {signalEnergy}.");
    }

    [Fact]
    public void BlockPipeline_excludes_model_padding_frames_from_reconstruction()
    {
        // separate_onnx.py pads only the model input to 512 frames, then trims the masks back to the
        // real STFT frame count before ISTFT. Those padding frames must not alter the stems.
        int n = Nfft + Hop + 500;
        int actualFrames = 1 + ((n - Nfft) / Hop);
        Assert.Equal(2, actualFrames);
        int targetFrames = ExpectedTargetFrames(n);
        Assert.Equal(PadTo, targetFrames);
        var processor = new SpleeterStftProcessor();
        float[] left = MakeSine(n, 440, 0.4);
        float[] right = MakeSine(n, 660, 0.3);
        (float[] leftMag, float[] leftPhase, _) = processor.Forward(left);
        (float[] rightMag, float[] rightPhase, _) = processor.Forward(right);
        int channelStride = targetFrames * MaxFreqs;

        float MaskVocals(int ch, int f, int k) => 0.2f + (0.6f * (((ch * 7) + (f * 3) + k) % 11) / 11f);
        float MaskAcc(int ch, int f, int k) => 0.1f + (0.8f * (((ch * 13) + (f * 5) + k) % 17) / 17f);
        var vocalsLeftMasked = new float[channelStride];
        var accLeftMasked = new float[channelStride];
        var vocalsRightMasked = new float[channelStride];
        var accRightMasked = new float[channelStride];
        for (int f = 0; f < targetFrames; f++)
        {
            for (int k = 0; k < MaxFreqs; k++)
            {
                int i = (f * MaxFreqs) + k;
                SpleeterModelConstants.ComputeSoftMasks(MaskVocals(0, f, k), MaskAcc(0, f, k), out float vl, out float al);
                SpleeterModelConstants.ComputeSoftMasks(MaskVocals(1, f, k), MaskAcc(1, f, k), out float vr, out float ar);
                vocalsLeftMasked[i] = leftMag[i] * vl;
                accLeftMasked[i] = leftMag[i] * al;
                vocalsRightMasked[i] = rightMag[i] * vr;
                accRightMasked[i] = rightMag[i] * ar;
            }
        }

        int officialLength = ((actualFrames - 1) * Hop) + Nfft;
        float[] refVocalsL = processor.Inverse(vocalsLeftMasked, leftPhase, actualFrames, officialLength);
        float[] refVocalsR = processor.Inverse(vocalsRightMasked, rightPhase, actualFrames, officialLength);
        float[] refAccL = processor.Inverse(accLeftMasked, leftPhase, actualFrames, officialLength);
        float[] refAccR = processor.Inverse(accRightMasked, rightPhase, actualFrames, officialLength);

        using SpleeterStftBlock block = processor.ForwardBlock(left, right, 0, PadTo);
        var vocalsMask = new float[2 * PadTo * MaxFreqs];
        var accMask = new float[2 * PadTo * MaxFreqs];
        for (int ch = 0; ch < 2; ch++)
        {
            for (int f = 0; f < PadTo; f++)
            {
                for (int k = 0; k < MaxFreqs; k++)
                {
                    int index = (((ch * PadTo) + f) * MaxFreqs) + k;
                    vocalsMask[index] = MaskVocals(ch, f, k);
                    accMask[index] = MaskAcc(ch, f, k);
                }
            }
        }

        var vocals = new float[2 * n];
        var accompaniment = new float[2 * n];
        var windowSum = new float[n];
        processor.OverlapAddMaskedBlock(block, vocalsMask, accMask, vocals, accompaniment, windowSum,
            actualFrames, TestContext.Current.CancellationToken);
        SpleeterStftProcessor.NormalizeOverlapAdd(vocals, accompaniment, windowSum);

        float maxDiff = 0f;
        for (int i = 0; i < officialLength; i++)
        {
            maxDiff = Math.Max(maxDiff, Math.Abs(refVocalsL[i] - vocals[i]));
            maxDiff = Math.Max(maxDiff, Math.Abs(refVocalsR[i] - vocals[n + i]));
            maxDiff = Math.Max(maxDiff, Math.Abs(refAccL[i] - accompaniment[i]));
            maxDiff = Math.Max(maxDiff, Math.Abs(refAccR[i] - accompaniment[n + i]));
        }

        Assert.True(maxDiff < 1e-5f, $"model padding frames leaked into reconstruction: {maxDiff}");
    }
}
