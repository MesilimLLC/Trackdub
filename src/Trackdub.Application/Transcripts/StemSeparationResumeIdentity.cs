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

        return Convert.ToHexString(hash.GetHashAndReset());
    }
}
