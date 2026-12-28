using System.Security.Cryptography;
using System.Text.Json;

namespace Trackdub.Inference.OpenVino;

internal sealed record OpenVinoPinnedFile(string Path, long Bytes, string Sha256);

internal sealed record OpenVinoWhisperModel(
    string ModelId, string Revision, string UpstreamLicense, OpenVinoPinnedFile[] VerifiedFiles)
{
    internal static OpenVinoWhisperModel Pinned { get; } = Load();

    private static OpenVinoWhisperModel Load()
    {
        using Stream pin = typeof(OpenVinoWhisperModel).Assembly
            .GetManifestResourceStream("Trackdub.Inference.OpenVino.whisper-base-int8.json")
            ?? throw new InvalidOperationException("The embedded native OpenVINO Whisper artifact manifest is missing.");
        return JsonSerializer.Deserialize<OpenVinoWhisperModel>(pin, new JsonSerializerOptions(JsonSerializerDefaults.Web))
            ?? throw new InvalidOperationException("The embedded native OpenVINO Whisper artifact manifest is empty.");
    }

    internal async Task VerifyAsync(string directory, CancellationToken cancellationToken, string? snapshotDirectory = null)
    {
        // GenAI may discover optional config or alternate IR files by name. Admit only the pinned set.
        if (!Directory.Exists(directory))
        {
            throw new DirectoryNotFoundException("The pinned native OpenVINO model directory is missing.");
        }

        if ((File.GetAttributes(directory) & FileAttributes.ReparsePoint) != 0 ||
            Directory.EnumerateFileSystemEntries(directory)
                .Except(VerifiedFiles.Select(file => Path.Join(directory, file.Path)), StringComparer.Ordinal).Any())
        {
            throw new InvalidDataException("The native OpenVINO model directory contains unpinned entries.");
        }

        if (snapshotDirectory is not null)
        {
            Directory.CreateDirectory(snapshotDirectory);
        }

        foreach (OpenVinoPinnedFile file in VerifiedFiles)
        {
            cancellationToken.ThrowIfCancellationRequested();
            string path = Path.Join(directory, file.Path);
            if (!File.Exists(path))
            {
                throw new FileNotFoundException($"Pinned artifact '{file.Path}' is missing.");
            }

            if ((File.GetAttributes(path) & FileAttributes.ReparsePoint) != 0)
            {
                throw new InvalidDataException($"Pinned artifact '{file.Path}' is a link.");
            }

            await using FileStream stream = File.OpenRead(path);
            if (stream.Length != file.Bytes)
            {
                throw new InvalidDataException($"Pinned artifact '{file.Path}' failed integrity verification.");
            }

            if (snapshotDirectory is null)
            {
                await VerifyDigestAsync(stream, file, cancellationToken).ConfigureAwait(false);
            }
            else
            {
                await using var snapshot = new FileStream(
                    Path.Join(snapshotDirectory, file.Path), FileMode.CreateNew, FileAccess.ReadWrite, FileShare.None, 81920, useAsync: true);
                await stream.CopyToAsync(snapshot, cancellationToken).ConfigureAwait(false);
                snapshot.Position = 0;
                await VerifyDigestAsync(snapshot, file, cancellationToken).ConfigureAwait(false);
            }
        }
    }

    private static async Task VerifyDigestAsync(Stream stream, OpenVinoPinnedFile file, CancellationToken cancellationToken)
    {
        if (!Convert.ToHexString(await SHA256.HashDataAsync(stream, cancellationToken).ConfigureAwait(false))
            .Equals(file.Sha256, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidDataException($"Pinned artifact '{file.Path}' failed integrity verification.");
        }
    }
}
