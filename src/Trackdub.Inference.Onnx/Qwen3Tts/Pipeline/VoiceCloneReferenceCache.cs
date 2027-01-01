namespace Trackdub.Inference.Onnx.Qwen3Tts.Pipeline;

/// <summary>
/// Bounded per-pipeline cache of extracted voice-cloning reference features
/// (<c>speaker_embedding</c> and optional ICL <c>ref_audio_codes</c>), keyed by
/// normalized file path, byte length, and UTC last-write timestamp so edits to
/// a reference clip automatically invalidate its cached entry.
/// </summary>
internal sealed class VoiceCloneReferenceCache(int maxEntries = VoiceCloneReferenceCache.DefaultMaxEntries)
{
    public const int DefaultMaxEntries = 16;

    internal readonly record struct ReferenceCacheKey(string FullPath, long Length, long LastWriteTimeUtcTicks);

    internal sealed record CachedReferenceFeatures(float[] SpeakerEmbedding, long[,,]? RefAudioCodes);

    private readonly int maxEntries = maxEntries > 0
        ? maxEntries
        : throw new ArgumentOutOfRangeException(nameof(maxEntries), "Cache capacity must be positive.");
    private readonly Lock sync = new();
    private readonly Dictionary<ReferenceCacheKey, LinkedListNode<(ReferenceCacheKey Key, CachedReferenceFeatures Value)>> entries = [];
    private readonly LinkedList<(ReferenceCacheKey Key, CachedReferenceFeatures Value)> lru = [];

    public int Count
    {
        get
        {
            lock (sync)
            {
                return entries.Count;
            }
        }
    }

    public CachedReferenceFeatures GetOrAdd(
        string referenceAudioPath,
        bool includeAudioCodes,
        Func<string, float[]> extractEmbedding,
        Func<string, long[,,]> extractAudioCodes)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(referenceAudioPath);
        ArgumentNullException.ThrowIfNull(extractEmbedding);
        ArgumentNullException.ThrowIfNull(extractAudioCodes);

        ReferenceCacheKey key = BuildKey(referenceAudioPath);
        CachedReferenceFeatures? existing = TryGet(key);

        if (existing is not null && (!includeAudioCodes || existing.RefAudioCodes is not null))
        {
            return existing;
        }

        // Run ONNX inference outside the lock.
        float[] embedding = existing?.SpeakerEmbedding ?? extractEmbedding(key.FullPath);
        long[,,]? audioCodes = existing?.RefAudioCodes ?? (includeAudioCodes ? extractAudioCodes(key.FullPath) : null);
        var updated = new CachedReferenceFeatures(embedding, audioCodes);

        Set(key, updated);
        return updated;
    }

    public void Clear()
    {
        lock (sync)
        {
            entries.Clear();
            lru.Clear();
        }
    }

    private static ReferenceCacheKey BuildKey(string referenceAudioPath)
    {
        string fullPath = Path.GetFullPath(referenceAudioPath);
        var info = new FileInfo(fullPath);
        if (!info.Exists)
        {
            throw new FileNotFoundException("Reference audio file not found.", fullPath);
        }

        return new ReferenceCacheKey(fullPath, info.Length, info.LastWriteTimeUtc.Ticks);
    }

    private CachedReferenceFeatures? TryGet(ReferenceCacheKey key)
    {
        lock (sync)
        {
            if (!entries.TryGetValue(key, out LinkedListNode<(ReferenceCacheKey Key, CachedReferenceFeatures Value)>? node))
            {
                return null;
            }

            lru.Remove(node);
            lru.AddFirst(node);
            return node.Value.Value;
        }
    }

    private void Set(ReferenceCacheKey key, CachedReferenceFeatures value)
    {
        lock (sync)
        {
            if (entries.TryGetValue(key, out LinkedListNode<(ReferenceCacheKey Key, CachedReferenceFeatures Value)>? existingNode))
            {
                // Keep previously extracted ICL codes if a concurrent caller only asked for embedding.
                CachedReferenceFeatures merged = value.RefAudioCodes is null && existingNode.Value.Value.RefAudioCodes is not null
                    ? existingNode.Value.Value
                    : value;
                existingNode.Value = (key, merged);
                lru.Remove(existingNode);
                lru.AddFirst(existingNode);
                return;
            }

            var node = new LinkedListNode<(ReferenceCacheKey Key, CachedReferenceFeatures Value)>((key, value));
            entries[key] = node;
            lru.AddFirst(node);

            while (entries.Count > maxEntries && lru.Last is { } oldest)
            {
                lru.RemoveLast();
                entries.Remove(oldest.Value.Key);
            }
        }
    }
}
