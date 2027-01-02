namespace Trackdub.Inference.Apple;

/// <summary>
/// Finds FluidAudio Kokoro voice packs written by <c>trackdub-apple-worker</c>.
/// The worker stores them under the user cache at <c>Trackdub/models/fluid-audio-kokoro</c>,
/// nested as <c>**/voices/&lt;voiceId&gt;.bin</c>.
/// </summary>
public static class FluidAudioKokoroVoiceLocator
{
    public const string CacheDirectoryName = "fluid-audio-kokoro";

    public static IReadOnlyList<string> DiscoverVoiceIds(string? modelsDirectory = null)
    {
        var voiceIds = new SortedSet<string>(StringComparer.Ordinal);
        foreach (string root in EnumerateCandidateRoots(modelsDirectory))
        {
            CollectVoiceIds(root, voiceIds);
        }

        return [.. voiceIds];
    }

    internal static IEnumerable<string> EnumerateCandidateRoots(string? modelsDirectory)
    {
        if (!string.IsNullOrWhiteSpace(modelsDirectory))
        {
            yield return Path.GetFullPath(modelsDirectory);
            yield break;
        }

        string? cacheRoot = Environment.GetEnvironmentVariable("TRACKDUB_CACHE_ROOT");
        if (!string.IsNullOrWhiteSpace(cacheRoot))
        {
            yield return Path.Join(cacheRoot, "models", CacheDirectoryName);
        }

        if (OperatingSystem.IsMacOS())
        {
            string userProfile = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            if (!string.IsNullOrWhiteSpace(userProfile))
            {
                yield return Path.Join(userProfile, "Library", "Caches", "Trackdub", "models", CacheDirectoryName);
            }
        }

        string localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        if (!string.IsNullOrWhiteSpace(localAppData))
        {
            yield return Path.Join(localAppData, "Trackdub", "models", CacheDirectoryName);
        }
    }

    private static void CollectVoiceIds(string root, SortedSet<string> voiceIds)
    {
        if (!Directory.Exists(root))
        {
            return;
        }

        // EnumerateFiles is lazy: construction does not walk the tree, so traversal
        // failures surface only while the results are materialized.
        List<string> files;
        try
        {
            files = [.. Directory.EnumerateFiles(root, "*.bin", SearchOption.AllDirectories)];
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            return;
        }

        foreach (string file in files)
        {
            string? parent = Path.GetFileName(Path.GetDirectoryName(file));
            if (!string.Equals(parent, "voices", StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }

            string voiceId = Path.GetFileNameWithoutExtension(file);
            if (IsKokoroVoiceId(voiceId))
            {
                voiceIds.Add(voiceId);
            }
        }
    }

    internal static bool IsKokoroVoiceId(string voiceId)
    {
        if (string.IsNullOrWhiteSpace(voiceId) || voiceId.Length < 2)
        {
            return false;
        }

        if (voiceId[1] is not ('f' or 'm'))
        {
            return false;
        }

        if (voiceId.Length == 2)
        {
            return true;
        }

        return voiceId.Length >= 3 && voiceId[2] == '_';
    }
}
