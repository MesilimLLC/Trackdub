namespace Trackdub.Inference.Runtime.Planning;

/// <summary>
/// Neutral OS-level snapshot of macOS unified memory (or Intel Mac Metal working set).
/// </summary>
public readonly record struct MacUnifiedMemorySnapshot(
    long TotalPhysicalMemoryMb,
    long AvailableMemoryMb,
    long RecommendedWorkingSetMb,
    bool IsUnifiedMemory);

/// <summary>
/// Neutral seam for querying macOS physical/unified memory without coupling to any inference backend.
/// </summary>
public interface IMacUnifiedMemoryProbe
{
    MacUnifiedMemorySnapshot? Query();
}
