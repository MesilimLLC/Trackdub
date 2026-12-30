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
    public void ResampleLinear_DownsamplesAndHoldsConstantSignal()
    {
        float[] source = [.. Enumerable.Repeat(0.25f, 48)];

        float[] output = Pcm16WavFile.ResampleLinear(source, 48000, 16000);

        Assert.Equal(16, output.Length);
        Assert.All(output, value => Assert.Equal(0.25f, value, 4));
    }

    [Fact]
    public void DecodeMono16K_Converts48KilobyteMonoTo16K()
    {
        short[] samples = [.. Enumerable.Repeat((short)16384, 48000)];
        byte[] wav = BuildWav(48000, samples);

        float[] mono = Pcm16WavFile.DecodeMono16(wav.AsSpan(44), 1);
        float[] mono16K = Pcm16WavFile.ResampleLinear(mono, 48000, 16000);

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
}
