using System.Buffers.Binary;
using System.Text;
using Trackdub.Inference.Ggml.Audio;

namespace Trackdub.Inference.Ggml.Tests.Audio;

public sealed class Pcm16WavFileTests
{
    private static byte[] BuildWav(int sampleRate, params short[][] channels)
    {
        int channelCount = channels.Length;
        int frames = channels[0].Length;
        int dataBytes = frames * channelCount * 2;
        byte[] bytes = new byte[44 + dataBytes];

        Encoding.ASCII.GetBytes("RIFF").CopyTo(bytes, 0);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(4), (uint)(36 + dataBytes));
        Encoding.ASCII.GetBytes("WAVE").CopyTo(bytes, 8);
        Encoding.ASCII.GetBytes("fmt ").CopyTo(bytes, 12);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(16), 16);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(20), 1); // PCM
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(22), (ushort)channelCount);
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(24), sampleRate);
        BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(28), sampleRate * channelCount * 2);
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(32), (ushort)(channelCount * 2));
        BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(34), 16);
        Encoding.ASCII.GetBytes("data").CopyTo(bytes, 36);
        BinaryPrimitives.WriteUInt32LittleEndian(bytes.AsSpan(40), (uint)dataBytes);

        int position = 44;
        for (int frame = 0; frame < frames; frame++)
        {
            for (int channel = 0; channel < channelCount; channel++)
            {
                BinaryPrimitives.WriteInt16LittleEndian(bytes.AsSpan(position), channels[channel][frame]);
                position += 2;
            }
        }

        return bytes;
    }


    private static byte[] BuildRf64Wav(int sampleRate, short[] samples)
    {
        int dataBytes = samples.Length * 2;
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream, Encoding.ASCII, leaveOpen: true);
        writer.Write("RF64"u8.ToArray());
        writer.Write(uint.MaxValue);
        writer.Write("WAVE"u8.ToArray());
        writer.Write("ds64"u8.ToArray());
        writer.Write(28u);
        writer.Write(0UL);
        writer.Write((ulong)dataBytes);
        writer.Write(0UL);
        writer.Write(0u);
        writer.Write("fmt "u8.ToArray());
        writer.Write(16u);
        writer.Write((ushort)1);
        writer.Write((ushort)1);
        writer.Write(sampleRate);
        writer.Write(sampleRate * 2);
        writer.Write((ushort)2);
        writer.Write((ushort)16);
        writer.Write("data"u8.ToArray());
        writer.Write(uint.MaxValue);
        foreach (short sample in samples)
        {
            writer.Write(sample);
        }

        return stream.ToArray();
    }

    private static byte[] BuildExtensibleWav(int sampleRate, short[] samples)
    {
        int dataBytes = samples.Length * 2;
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream, Encoding.ASCII, leaveOpen: true);
        writer.Write("RIFF"u8.ToArray());
        writer.Write((uint)(4 + 8 + 40 + 8 + dataBytes));
        writer.Write("WAVE"u8.ToArray());
        writer.Write("fmt "u8.ToArray());
        writer.Write(40u);
        writer.Write((ushort)0xFFFE);
        writer.Write((ushort)1);
        writer.Write(sampleRate);
        writer.Write(sampleRate * 2);
        writer.Write((ushort)2);
        writer.Write((ushort)16);
        writer.Write((ushort)22);
        writer.Write((ushort)16);
        writer.Write(0u);
        writer.Write(new byte[]
        {
            0x01, 0x00, 0x00, 0x00,
            0x00, 0x00,
            0x10, 0x00,
            0x80, 0x00,
            0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71
        });
        writer.Write("data"u8.ToArray());
        writer.Write((uint)dataBytes);
        foreach (short sample in samples)
        {
            writer.Write(sample);
        }

        return stream.ToArray();
    }

    [Fact]
    public void DecodeMono16_DownmixesChannelsByAveraging()
    {
        short[] left = [.. Enumerable.Repeat((short)1000, 8)];
        short[] right = [.. Enumerable.Repeat((short)3000, 8)];
        byte[] wav = BuildWav(8000, left, right);

        float[] mono = Pcm16WavFile.DecodeMono16(wav.AsSpan(44), 2);

        Assert.Equal(8, mono.Length);
        Assert.Equal(2000f / 32768f, mono[0], 5);
    }

    [Fact]
    public void Resample_DownsamplesAndHoldsConstantSignal()
    {
        float[] source = [.. Enumerable.Repeat(0.25f, 48)];

        float[] output = Pcm16WavFile.Resample(source, 48000, 16000);

        Assert.Equal(16, output.Length);
        Assert.All(output, value => Assert.Equal(0.25f, value, 4));
    }

    [Fact]
    public void Resample_AboveNyquistSine_DoesNotFoldIntoPassband()
    {
        const int sourceRate = 48000;
        var source = new float[sourceRate];
        for (int i = 0; i < source.Length; i++)
        {
            source[i] = (float)(0.9 * Math.Sin(2 * Math.PI * 12000 * i / sourceRate));
        }

        float[] output = Pcm16WavFile.Resample(source, sourceRate, 16000);

        double sum = 0;
        int count = 0;
        for (int i = 100; i < output.Length - 100; i++)
        {
            sum += output[i] * output[i];
            count++;
        }

        double rms = Math.Sqrt(sum / count);
        Assert.True(rms < 0.05, $"Aliased RMS {rms:F4} should be < 0.05");
    }

    [Fact]
    public void DecodeMono16K_Converts48KilohertzMonoTo16K()
    {
        short[] samples = [.. Enumerable.Repeat((short)16384, 48000)];
        byte[] wav = BuildWav(48000, samples);

        float[] mono = Pcm16WavFile.DecodeMono16(wav.AsSpan(44), 1);
        float[] mono16K = Pcm16WavFile.Resample(mono, 48000, 16000);

        Assert.Equal(16000, mono16K.Length);
        Assert.All(mono16K, value => Assert.Equal(0.5f, value, 3));
    }

    [Fact]
    public void ReadRegionMono16K_SeeksToTheRequestedInterval()
    {
        string path = Path.Join(Path.GetTempPath(), $"ggml-wav-{Guid.NewGuid():N}.wav");
        try
        {
            short[] firstSecond = [.. Enumerable.Repeat((short)0, 16000)];
            short[] secondSecond = [.. Enumerable.Repeat((short)16384, 16000)];
            short[] all = [.. firstSecond, .. secondSecond];
            File.WriteAllBytes(path, BuildWav(16000, all));

            float[] silent = Pcm16WavFile.ReadRegionMono16K(path, 0, 1.0);
            float[] loud = Pcm16WavFile.ReadRegionMono16K(path, 1.0, 2.0);

            Assert.Equal(16000, silent.Length);
            Assert.Equal(16000, loud.Length);
            Assert.All(silent, value => Assert.True(MathF.Abs(value) < 0.01f));
            Assert.All(loud, value => Assert.Equal(0.5f, value, 2));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void ReadAllMono16K_ReadsRf64DataLengthFromDs64()
    {
        string path = Path.Join(Path.GetTempPath(), $"ggml-rf64-{Guid.NewGuid():N}.wav");
        try
        {
            File.WriteAllBytes(path, BuildRf64Wav(16000, [.. Enumerable.Repeat((short)16384, 16000)]));

            float[] mono = Pcm16WavFile.ReadAllMono16K(path);

            Assert.Equal(16000, mono.Length);
            Assert.All(mono, value => Assert.Equal(0.5f, value, 3));
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void ReadAllMono16K_ReadsExtensiblePcm()
    {
        string path = Path.Join(Path.GetTempPath(), $"ggml-extensible-{Guid.NewGuid():N}.wav");
        try
        {
            File.WriteAllBytes(path, BuildExtensibleWav(16000, [.. Enumerable.Repeat((short)16384, 16000)]));

            float[] mono = Pcm16WavFile.ReadAllMono16K(path);

            Assert.Equal(16000, mono.Length);
            Assert.All(mono, value => Assert.Equal(0.5f, value, 3));
        }
        finally
        {
            File.Delete(path);
        }
    }
}
