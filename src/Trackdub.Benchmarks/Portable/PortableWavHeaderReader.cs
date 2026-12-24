using System.Buffers.Binary;

namespace Trackdub.Benchmarks.Portable;

internal sealed record WavFixtureMetadata(
    int SampleRateHz,
    int Channels,
    int BitsPerSample,
    long DataLengthBytes,
    double DurationSeconds);

/// <summary>
/// Reads RIFF/WAVE header metadata directly so the portable CPU ASR runner has zero
/// FFmpeg dependency when given PCM WAV fixtures.
/// </summary>
internal static class PortableWavHeaderReader
{
    public static bool TryRead(string path, out WavFixtureMetadata? metadata)
    {
        metadata = null;
        if (!File.Exists(path))
        {
            return false;
        }

        try
        {
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
            if (stream.Length < 12)
            {
                return false;
            }

            Span<byte> header = stackalloc byte[12];
            if (stream.Read(header) != 12)
            {
                return false;
            }

            bool isRiff = header[0] == 'R' && header[1] == 'I' && header[2] == 'F' && header[3] == 'F';
            bool isRf64 = header[0] == 'R' && header[1] == 'F' && header[2] == '6' && header[3] == '4';
            bool isWave = header[8] == 'W' && header[9] == 'A' && header[10] == 'V' && header[11] == 'E';
            if ((!isRiff && !isRf64) || !isWave)
            {
                return false;
            }

            int channels = 0;
            int sampleRate = 0;
            int blockAlign = 0;
            int bitsPerSample = 0;
            long dataLength = -1;
            long? ds64DataLength = null;

            Span<byte> chunkHeader = stackalloc byte[8];
            Span<byte> ds64 = stackalloc byte[16];
            Span<byte> fmt = stackalloc byte[16];
            while (stream.Position + 8 <= stream.Length)
            {
                if (stream.Read(chunkHeader) != 8)
                {
                    break;
                }

                uint chunkSize = BinaryPrimitives.ReadUInt32LittleEndian(chunkHeader[4..8]);
                long nextChunkPos = stream.Position + chunkSize + (chunkSize & 1);

                if (chunkHeader[0] == 'd' && chunkHeader[1] == 's' && chunkHeader[2] == '6' && chunkHeader[3] == '4' &&
                    chunkSize >= 16)
                {
                    if (stream.Read(ds64) == 16)
                    {
                        ds64DataLength = (long)BinaryPrimitives.ReadUInt64LittleEndian(ds64[8..16]);
                    }
                }
                else if (chunkHeader[0] == 'f' && chunkHeader[1] == 'm' && chunkHeader[2] == 't' && chunkHeader[3] == ' ' &&
                         chunkSize >= 16)
                {
                    if (stream.Read(fmt) != 16)
                    {
                        return false;
                    }

                    channels = BinaryPrimitives.ReadUInt16LittleEndian(fmt[2..4]);
                    sampleRate = (int)BinaryPrimitives.ReadUInt32LittleEndian(fmt[4..8]);
                    blockAlign = BinaryPrimitives.ReadUInt16LittleEndian(fmt[12..14]);
                    bitsPerSample = BinaryPrimitives.ReadUInt16LittleEndian(fmt[14..16]);
                }
                else if (chunkHeader[0] == 'd' && chunkHeader[1] == 'a' && chunkHeader[2] == 't' && chunkHeader[3] == 'a')
                {
                    dataLength = isRf64 && ds64DataLength.HasValue ? ds64DataLength.Value : chunkSize;
                    break;
                }

                if (nextChunkPos < stream.Position || nextChunkPos > stream.Length)
                {
                    break;
                }

                stream.Position = nextChunkPos;
            }

            if (sampleRate <= 0 || channels <= 0 || blockAlign <= 0 || dataLength < 0)
            {
                return false;
            }

            double durationSeconds = dataLength / (double)(sampleRate * blockAlign);
            metadata = new WavFixtureMetadata(sampleRate, channels, bitsPerSample, dataLength, durationSeconds);
            return true;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or OverflowException)
        {
            return false;
        }
    }
}
