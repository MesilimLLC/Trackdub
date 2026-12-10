using System.Diagnostics;
using System.Globalization;
using System.Security.Cryptography;
using System.Text;

namespace Trackdub.Inference.Onnx.Qwen3Tts.Models;

/// <summary>
/// On-disk cache of the Qwen3-TTS 1.7B projected codec tables (talker table plus the 15
/// code-predictor tables, each multiplied by the CP projection), so a job loads them instead of
/// recomputing them.
/// </summary>
/// <remarks>
/// <para>
/// One <c>.npy</c> file holds every table, one after another: talker rows first, then code-predictor
/// groups 0–14. It lives under the engine-cache root, not in the hash-verified model folder.
/// </para>
/// <para>
/// The file name is a hash of the embeddings folder path and the name, size and modification time of
/// every input file, so a re-downloaded or edited model gets a new file. Content is not hashed:
/// that would mean reading the 280 MB of inputs this cache exists to avoid.
/// </para>
/// </remarks>
internal static class ProjectedCodecTableCache
{
    internal const string DirectoryName = "qwen3-tts-projected";

    // Bump when the file layout or the projection math changes, so old files are ignored.
    private const int FormatVersion = 1;

    /// <summary>The cache folder under the engine-cache root, or <see langword="null"/> when there is no root.</summary>
    public static string? DefaultDirectory() =>
        EngineCacheProbe.ResolveCacheDirectory() is { } root ? Path.Join(root, DirectoryName) : null;

    /// <summary>The cache file path for these inputs.</summary>
    public static string CacheFilePath(string cacheDirectory, string embeddingsDirectory, IEnumerable<string> inputFiles)
    {
        var key = new StringBuilder();
        key.Append(CultureInfo.InvariantCulture, $"v{FormatVersion}|{Path.GetFullPath(embeddingsDirectory)}");
        foreach (string file in inputFiles)
        {
            var info = new FileInfo(file);
            key.Append(CultureInfo.InvariantCulture, $"|{info.Name}:{info.Length}:{info.LastWriteTimeUtc.Ticks}");
        }

        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(key.ToString()));
        return Path.Join(cacheDirectory, $"projected-codec-{Convert.ToHexStringLower(hash, 0, 16)}.npy");
    }

    /// <summary>
    /// Opens each section of the cache file as its own matrix. Returns <see langword="null"/> when the
    /// file is missing or its shape does not match the expected sections.
    /// </summary>
    public static NpyMatrix[]? TryOpen(string path, IReadOnlyList<int> sectionRows, int columns)
    {
        if (!File.Exists(path))
            return null;

        try
        {
            using (NpyMatrix whole = NpyMatrix.OpenFile(path))
            {
                if (whole.Columns != columns || whole.Rows != sectionRows.Sum())
                {
                    Trace.TraceWarning(
                        $"Ignoring projected codec cache {path}: shape ({whole.Rows}, {whole.Columns}) does not match the model.");
                    return null;
                }
            }

            var sections = new NpyMatrix[sectionRows.Count];
            int firstRow = 0;
            try
            {
                for (int i = 0; i < sections.Length; i++)
                {
                    sections[i] = NpyMatrix.OpenFile(path, firstRow, sectionRows[i]);
                    firstRow += sectionRows[i];
                }
            }
            catch
            {
                foreach (NpyMatrix? section in sections)
                    section?.Dispose();
                throw;
            }

            return sections;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidDataException or NotSupportedException)
        {
            Trace.TraceWarning($"Ignoring unreadable projected codec cache {path}: {ex.Message}");
            return null;
        }
    }

    /// <summary>
    /// Writes the sections to <paramref name="path"/> through a temporary file and a rename, so a
    /// reader never sees a partial file. Returns <see langword="false"/> when the write fails; the
    /// caller keeps its in-memory tables.
    /// </summary>
    public static bool TryWrite(string path, IReadOnlyList<float[,]> sections)
    {
        int columns = sections[0].GetLength(1);
        if (sections.Any(section => section.GetLength(1) != columns))
            throw new ArgumentException("Every section must have the same number of columns.", nameof(sections));

        string tempPath = $"{path}.{Environment.ProcessId}.{Guid.NewGuid():N}.tmp";
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(path)!);
            using (var stream = new FileStream(tempPath, FileMode.CreateNew, FileAccess.Write, FileShare.None, bufferSize: 1 << 20))
            {
                NpyWriter.WriteFloat2DHeader(stream, sections.Sum(section => section.GetLength(0)), columns);
                foreach (float[,] section in sections)
                    NpyWriter.WriteFloat2DData(stream, section);
                stream.Flush(flushToDisk: true);
            }

            File.Move(tempPath, path, overwrite: true);
            return true;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            Trace.TraceWarning($"Could not write projected codec cache {path}: {ex.Message}");
            TryDelete(tempPath);
            return false;
        }
    }

    private static void TryDelete(string path)
    {
        try
        {
            File.Delete(path);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            Trace.TraceWarning($"Could not delete temporary file {path}: {ex.Message}");
        }
    }
}
