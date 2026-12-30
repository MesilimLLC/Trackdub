using System.Buffers.Binary;
using System.Text;
using Trackdub.Inference.Audio;

namespace Trackdub.Inference.Ggml.Audio;

/// <summary>
/// Decodes the extraction stage's 16-bit PCM WAV files into the 16 kHz mono float stream
/// whisper.cpp consumes. Region reads seek to the requested interval so a long track is not
/// decoded whole. Ordinary RIFF and the RF64 form ffmpeg writes past the RIFF size limit are
/// supported; any other encoding fails with a clear message rather than decoding silence.
/// </summary>
internal static class Pcm16WavFile
{
    public const int TargetSampleRate = 16000;

    private const ushort WaveFormatPcm = 1;
    private const ushort WaveFormatExtensible = 0xFFFE;
    private static readonly byte[] PcmSubFormatGuid =
    [
        0x01, 0x00, 0x00, 0x00,
        0x00, 0x00,
        0x10, 0x00,
        0x80, 0x00,
        0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71
    ];

    public static double GetDurationSeconds(string path)
    {
        using FileStream stream = new(
            path,
            FileMode.Open,
            FileAccess.Read,
            FileShare.Read,
            bufferSize: 4096,
            FileOptions.SequentialScan);
        WavHeader header = ReadHeader(stream);
        return (header.DataBytes / header.BlockAlign) / (double)header.SampleRate;
    }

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

        long byteCountLong = checked(frameCount * header.BlockAlign);
        if (byteCountLong > int.MaxValue)
        {
            throw new InvalidOperationException("A single whisper.cpp speech region exceeds the supported buffered WAV read size.");
        }

        stream.Position = header.DataStart + (startFrame * header.BlockAlign);
        byte[] pcm = new byte[(int)byteCountLong];
        ReadExact(stream, pcm);

        float[] mono = DecodeMono16(pcm, header.Channels);
        return Resample(mono, header.SampleRate, TargetSampleRate);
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

    /// <summary>Anti-aliased resample. Returns a new array even when rates match.</summary>
    public static float[] Resample(float[] source, int sourceRate, int targetRate) =>
        AntiAliasResampler.Resample(source, sourceRate, targetRate);

    private static WavHeader ReadHeader(Stream stream)
    {
        byte[] fourCc = new byte[4];
        ReadExact(stream, fourCc);
        string riffMarker = Encoding.ASCII.GetString(fourCc);
        bool isRf64 = riffMarker == "RF64";
        if (!isRf64 && riffMarker != "RIFF")
        {
            throw new InvalidOperationException("Expected a RIFF or RF64 WAV file.");
        }

        stream.Position += 4; // RIFF/RF64 chunk size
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
        bool isExtensiblePcmSubFormat = false;
        ulong? ds64DataLength = null;
        long dataStart = 0;
        long dataBytes = 0;

        byte[] chunkHeader = new byte[8];
        while (stream.Position + 8 <= stream.Length)
        {
            ReadExact(stream, chunkHeader);
            string chunkId = Encoding.ASCII.GetString(chunkHeader, 0, 4);
            uint chunkSize = BinaryPrimitives.ReadUInt32LittleEndian(chunkHeader.AsSpan(4));
            long chunkDataStart = stream.Position;

            if (chunkId == "ds64" && isRf64 && chunkSize >= 16)
            {
                byte[] ds64 = new byte[16];
                ReadExact(stream, ds64);
                ds64DataLength = BinaryPrimitives.ReadUInt64LittleEndian(ds64.AsSpan(8));
            }
            else if (chunkId == "fmt ")
            {
                if (chunkSize < 16)
                {
                    throw new InvalidOperationException($"WAV 'fmt ' chunk is too small ({chunkSize} bytes); minimum required is 16.");
                }

                byte[] fmt = new byte[16];
                ReadExact(stream, fmt);
                format = BinaryPrimitives.ReadUInt16LittleEndian(fmt.AsSpan(0));
                channels = BinaryPrimitives.ReadUInt16LittleEndian(fmt.AsSpan(2));
                sampleRate = BinaryPrimitives.ReadInt32LittleEndian(fmt.AsSpan(4));
                blockAlign = BinaryPrimitives.ReadUInt16LittleEndian(fmt.AsSpan(12));
                bitsPerSample = BinaryPrimitives.ReadUInt16LittleEndian(fmt.AsSpan(14));

                if (format == WaveFormatExtensible && chunkSize >= 40)
                {
                    byte[] extension = new byte[24];
                    ReadExact(stream, extension);
                    ushort extensionSize = BinaryPrimitives.ReadUInt16LittleEndian(extension.AsSpan(0));
                    isExtensiblePcmSubFormat = extensionSize >= 22 &&
                        extension.AsSpan(8, 16).SequenceEqual(PcmSubFormatGuid);
                }
            }
            else if (chunkId == "data")
            {
                dataStart = chunkDataStart;
                dataBytes = ResolveDataChunkLength(chunkSize, isRf64, ds64DataLength);
                break;
            }

            stream.Position = chunkDataStart + chunkSize + (chunkSize & 1);
        }

        bool isPcm = format == WaveFormatPcm || (format == WaveFormatExtensible && isExtensiblePcmSubFormat);
        if (!isPcm || bitsPerSample != 16)
        {
            throw new InvalidOperationException(
                $"Only 16-bit PCM WAV is supported by the GGML transcription path (got format {format}, {bitsPerSample}-bit).");
        }

        if (channels == 0 || sampleRate <= 0 || blockAlign != channels * sizeof(short) || dataStart == 0 || dataBytes == 0)
        {
            throw new InvalidOperationException("WAV header is missing a valid fmt or data chunk.");
        }

        return new WavHeader(channels, sampleRate, blockAlign, dataStart, dataBytes);
    }

    private static long ResolveDataChunkLength(uint chunkSize, bool isRf64, ulong? ds64DataLength)
    {
        if (chunkSize != uint.MaxValue)
        {
            return chunkSize;
        }

        if (!isRf64)
        {
            throw new InvalidOperationException(
                "WAV data chunk size is the unpatched 0xFFFFFFFF placeholder, so the audio length is unknown. " +
                "The file was likely written past the 4 GiB RIFF limit without RF64 or its header was never finalized.");
        }

        if (ds64DataLength is not ulong length || length > long.MaxValue)
        {
            throw new InvalidOperationException("RF64 WAV data chunk defers its size to a ds64 chunk, but no valid ds64 chunk precedes it.");
        }

        return (long)length;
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
