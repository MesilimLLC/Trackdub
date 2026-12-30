using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using Trackdub.Contracts.Pipeline;

namespace Trackdub.Application.Transcripts;

internal static class StemSeparationResumeIdentity
{
    internal const string Key = "separation-conditioning";

    internal static string? Capture(StemSeparationPrompt? prompt, CancellationToken cancellationToken = default)
    {
        if (prompt is null)
        {
            return null;
        }

        using var hash = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        hash.AppendData([prompt.Text is null ? (byte)0 : (byte)1, prompt.Video is null ? (byte)0 : (byte)1]);
        if (prompt.Text is { } text)
        {
            hash.AppendData(SHA256.HashData(Encoding.UTF8.GetBytes(text)));
        }

        if (prompt.Video is { } video)
        {
            Span<byte> timestamp = stackalloc byte[sizeof(double)];
            foreach (StemSeparationVideoFrame frame in video.Frames)
            {
                cancellationToken.ThrowIfCancellationRequested();
                try
                {
                    using FileStream pixels = File.OpenRead(frame.PixelsPath);
                    BinaryPrimitives.WriteDoubleLittleEndian(timestamp, frame.TimestampSeconds);
                    hash.AppendData(timestamp);
                    hash.AppendData(SHA256.HashData(pixels));
                }
                catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentException or NotSupportedException)
                {
                    // Keep the separation request intact so the stage can report invalid inputs.
                    // An unverifiable prompt can never resume.
                    return string.Empty;
                }
            }
        }

        if (prompt.Temporal is { } temporal)
        {
            if (temporal.Spans is null)
            {
                // A prompt without spans cannot describe a temporal conditioning identity.
                return string.Empty;
            }

            hash.AppendData([0x54]); // Separate temporal conditioning from old unanchored identities.
            hash.AppendData(SHA256.HashData(Encoding.UTF8.GetBytes(temporal.SourceAudioSha256)));
            Span<byte> number = stackalloc byte[sizeof(long)];
            BinaryPrimitives.WriteInt64LittleEndian(number, temporal.SampleCount48Khz);
            hash.AppendData(number);
            hash.AppendData(temporal.VisualMapRevisionId?.ToByteArray() ?? new byte[16]);
            foreach (var span in temporal.Spans.OrderBy(s => s.StartSample48Khz))
            {
                cancellationToken.ThrowIfCancellationRequested();
                BinaryPrimitives.WriteInt64LittleEndian(number, span.StartSample48Khz);
                hash.AppendData(number);
                BinaryPrimitives.WriteInt64LittleEndian(number, span.EndSample48Khz);
                hash.AppendData(number);
                hash.AppendData([(byte)span.Kind]);
            }
        }

        return Convert.ToHexString(hash.GetHashAndReset());
    }
}
