using System.Buffers.Binary;
using System.Security.Cryptography;
using Trackdub.Contracts.Pipeline;
using Trackdub.Inference.Audio;
using Trackdub.Inference.Onnx.Audio;

namespace Trackdub.Inference.Onnx.OverlapRescue;

internal static class VoxLockEnrollment
{
    private const int MaxWavBytes = 32 * 1024 * 1024;
    private const int FrameSamples = 160;

    public static async Task<(float[]? Samples, string Reason)> ReadAsync(OverlapRescueTarget target,
        CancellationToken cancellationToken)
    {
        if (string.IsNullOrWhiteSpace(target.EnrollmentAudioPath) ||
            target.EnrollmentAudioSha256 is not { Length: 64 } digest)
        {
            return (null, "No pinned independent audio enrollment for this speaker.");
        }

        try
        {
            await using var file = new FileStream(target.EnrollmentAudioPath, FileMode.Open, FileAccess.Read,
                FileShare.Read, bufferSize: 8192, FileOptions.Asynchronous | FileOptions.SequentialScan);
            if (file.Length is < 44 or > MaxWavBytes)
            {
                return (null, "Enrollment WAV exceeds the supported size or is empty.");
            }

            // Hash and parse the same bytes to avoid using a stale or changed enrollment.
            byte[] bytes = new byte[checked((int)file.Length)];
            await file.ReadExactlyAsync(bytes, cancellationToken).ConfigureAwait(false);
            if (file.Length != bytes.Length ||
                !string.Equals(Convert.ToHexString(SHA256.HashData(bytes)), digest, StringComparison.OrdinalIgnoreCase))
            {
                return (null, "Enrollment WAV did not match its pinned hash.");
            }

            using var stream = new MemoryStream(bytes, writable: false);
            WavePcm16Layout layout = await WaveAudioReader.ReadHeaderAsync(stream, cancellationToken).ConfigureAwait(false);
            if (layout.SampleRate is < 8000 or > 192000 || layout.ChannelCount is 0 or > 2)
            {
                return (null, "Enrollment WAV uses an unsupported sample rate or channel count.");
            }

            int frames = checked((int)Math.Min(layout.SampleFrameCount, 30L * layout.SampleRate));
            float[] audio = new float[frames];
            for (int index = 0; index < frames; index++)
            {
                int offset = checked((int)layout.DataStart + (index * layout.BlockAlign));
                int sum = 0;
                for (int channel = 0; channel < layout.ChannelCount; channel++)
                {
                    sum += BinaryPrimitives.ReadInt16LittleEndian(bytes.AsSpan(offset + (channel * 2), 2));
                }

                audio[index] = (float)(sum / (32768d * layout.ChannelCount));
            }

            if (layout.SampleRate != VoxLockOnnxIsolation.SampleRate)
            {
                audio = AudioResampler.Resample(audio, layout.SampleRate, VoxLockOnnxIsolation.SampleRate);
            }

            float[]? selected = Select(audio);
            return selected is not null
                ? (selected, string.Empty)
                : (null, "Enrollment must contain at least three seconds of non-silent target audio.");
        }
        catch (IOException)
        {
            return (null, "Enrollment WAV is missing or inaccessible.");
        }
        catch (UnauthorizedAccessException)
        {
            return (null, "Enrollment WAV is inaccessible.");
        }
        catch (InvalidOperationException)
        {
            return (null, "Enrollment WAV does not contain valid PCM16 audio.");
        }
    }

    internal static float[]? Select(float[] samples)
    {
        int length = VoxLockOnnxIsolation.EnrollmentSamples;
        if (samples.Length < length || samples.Any(static sample => !float.IsFinite(sample)))
        {
            return null;
        }

        int frameCount = samples.Length / FrameSamples;
        int windowFrames = length / FrameSamples;
        double currentEnergy = 0;
        double bestEnergy = -1;
        double[] energies = new double[frameCount];
        for (int frame = 0; frame < frameCount; frame++)
        {
            for (int i = 0; i < FrameSamples; i++)
            {
                float sample = samples[(frame * FrameSamples) + i];
                energies[frame] += sample * (double)sample;
            }
        }

        int best = 0;
        for (int frame = 0; frame < frameCount; frame++)
        {
            currentEnergy += energies[frame];
            if (frame >= windowFrames)
            {
                currentEnergy -= energies[frame - windowFrames];
            }

            if (frame >= windowFrames - 1 && currentEnergy > bestEnergy)
            {
                best = frame - windowFrames + 1;
                bestEnergy = currentEnergy;
            }
        }

        return bestEnergy > 1e-8 * length
            ? samples.AsSpan(best * FrameSamples, length).ToArray()
            : null;
    }
}
