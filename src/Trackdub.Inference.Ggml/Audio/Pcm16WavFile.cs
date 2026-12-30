using System.Buffers.Binary;
using System.Text;

namespace Trackdub.Inference.Ggml.Audio;

/// <summary>
/// Decodes the extraction stage's 16-bit PCM WAV files into the 16 kHz mono float stream
/// whisper.cpp consumes. Region reads seek to the requested interval so a long track is not
/// decoded whole. Only the PCM16 RIFF form the pipeline writes is supported; any other encoding
/// fails with a clear message rather than decoding silence.
/// </summary>
internal static class Pcm16WavFile
{
    public const int TargetSampleRate = 16000;

    public static float[] ReadAllMono16K(string path) => ReadRegionMono16K(path, 0, double.MaxValue);

    public static float[] ReadRegionMono16K(string path, double startSeconds, double endSeconds)
    {
        using FileStream stream = new(
            path,
            FileMode.Open,
            FileAccess.Read,
            FileShare.Read,
            bufferSize: 4096,
            FileOptions.SequentialScan);

        WavHeader header = ReadHeader(stream);

        long totalFrames = header.DataBytes / header.BlockAlign;
        long startFrame = double.IsFinite(startSeconds) && startSeconds > 0
            ? Math.Clamp((long)(startSeconds * header.SampleRate), 0, totalFrames)
            : 0;
        long endFrame = !double.IsFinite(endSeconds) || endSeconds >= double.MaxValue
            ? totalFrames
            : Math.Clamp((long)Math.Ceiling(endSeconds * header.SampleRate), startFrame, totalFrames);

        long frameCount = Math.Max(0, endFrame - startFrame);
        if (frameCount == 0)
        {
            return [];
        }

        stream.Position = header.DataStart + (startFrame * header.BlockAlign);
        int byteCount = checked((int)(frameCount * header.BlockAlign));
        byte[] pcm = new byte[byteCount];
        ReadExact(stream, pcm);

        float[] mono = DecodeMono16(pcm, header.Channels);
        return ResampleLinear(mono, header.SampleRate, TargetSampleRate);
    }

    /// <summary>Downmixes interleaved signed 16-bit PCM frames to mono float in [-1, 1].</summary>
    public static float[] DecodeMono16(ReadOnlySpan<byte> pcm, int channels)
    {
        if (channels <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(channels), "A WAV must have at least one channel.");
        }

        int frameBytes = channels * 2;
        int frames = pcm.Length / frameBytes;
        float[] mono = new float[frames];

        for (int frame = 0; frame < frames; frame++)
        {
            int frameOffset = frame * frameBytes;
            int sum = 0;
            for (int channel = 0; channel < channels; channel++)
            {
                sum += BinaryPrimitives.ReadInt16LittleEndian(pcm.Slice(frameOffset + (channel * 2), 2));
            }

            mono[frame] = (sum / (float)channels) / 32768f;
        }

        return mono;
    }

    /// <summary>Linear-interpolation resample. Returns a new array even when rates match.</summary>
    public static float[] ResampleLinear(ReadOnlySpan<float> source, int sourceRate, int targetRate)
    {
        if (sourceRate <= 0 || targetRate <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(sourceRate), "Sample rates must be positive.");
        }

        if (source.Length == 0)
        {
            return [];
        }

        if (sourceRate == targetRate)
        {
            return source.ToArray();
        }

        int outputCount = Math.Max(1, (int)Math.Round(source.Length * (targetRate / (double)sourceRate)));
        float[] output = new float[outputCount];
        double sourceStep = sourceRate / (double)targetRate;
        int last = source.Length - 1;

        for (int i = 0; i < outputCount; i++)
        {
            double position = i * sourceStep;
            int index = (int)position;
            double fraction = position - index;
            int current = Math.Min(index, last);
            int next = Math.Min(index + 1, last);
            output[i] = source[current] + ((source[next] - source[current]) * (float)fraction);
        }

        return output;
    }

    private static WavHeader ReadHeader(Stream stream)
    {
        byte[] fourCc = new byte[4];
        ReadExact(stream, fourCc);
        if (Encoding.ASCII.GetString(fourCc) != "RIFF")
        {
            throw new InvalidOperationException("Expected a RIFF WAV file.");
        }

        stream.Position += 4; // RIFF chunk size
        ReadExact(stream, fourCc);
        if (Encoding.ASCII.GetString(fourCc) != "WAVE")
        {
            throw new InvalidOperationException("Expected a WAVE WAV file.");
        }

        ushort format = 0;
        ushort channels = 0;
        ushort blockAlign = 0;
        ushort bitsPerSample = 0;
        int sampleRate = 0;
        long dataStart = 0;
        long dataBytes = 0;

        byte[] chunkHeader = new byte[8];
        while (stream.Position + 8 <= stream.Length)
        {
            ReadExact(stream, chunkHeader);
            string chunkId = Encoding.ASCII.GetString(chunkHeader, 0, 4);
            uint chunkSize = BinaryPrimitives.ReadUInt32LittleEndian(chunkHeader.AsSpan(4));
            long chunkDataStart = stream.Position;

            if (chunkId == "fmt ")
            {
                byte[] fmt = new byte[16];
                ReadExact(stream, fmt);
                format = BinaryPrimitives.ReadUInt16LittleEndian(fmt.AsSpan(0));
                channels = BinaryPrimitives.ReadUInt16LittleEndian(fmt.AsSpan(2));
                sampleRate = BinaryPrimitives.ReadInt32LittleEndian(fmt.AsSpan(4));
                blockAlign = BinaryPrimitives.ReadUInt16LittleEndian(fmt.AsSpan(12));
                bitsPerSample = BinaryPrimitives.ReadUInt16LittleEndian(fmt.AsSpan(14));
                stream.Position = chunkDataStart + chunkSize + (chunkSize & 1);
            }
            else if (chunkId == "data")
            {
                dataStart = chunkDataStart;
                dataBytes = chunkSize;
                break;
            }
            else
            {
                stream.Position = chunkDataStart + chunkSize + (chunkSize & 1);
            }
        }

        if (format != 1 || bitsPerSample != 16)
        {
            throw new InvalidOperationException(
                $"Only 16-bit PCM WAV is supported by the GGML transcription path (got format {format}, {bitsPerSample}-bit).");
        }

        if (channels == 0 || sampleRate <= 0 || blockAlign <= 0 || dataStart == 0)
        {
            throw new InvalidOperationException("WAV header is missing a valid fmt or data chunk.");
        }

        return new WavHeader(channels, sampleRate, blockAlign, dataStart, dataBytes);
    }

    private static void ReadExact(Stream stream, byte[] buffer)
    {
        int total = 0;
        while (total < buffer.Length)
        {
            int read = stream.Read(buffer, total, buffer.Length - total);
            if (read == 0)
            {
                throw new InvalidOperationException("Unexpected end of WAV data.");
            }

            total += read;
        }
    }

    private readonly record struct WavHeader(
        int Channels,
        int SampleRate,
        int BlockAlign,
        long DataStart,
        long DataBytes);
}
