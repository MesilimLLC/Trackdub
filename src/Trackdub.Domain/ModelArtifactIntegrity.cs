namespace Trackdub.Domain;

public static class ModelArtifactIntegrity
{
    public static string? DescribeFailure(LocalModelCacheRecord record, IReadOnlyList<string> requiredFiles)
    {
        if (record.IntegrityFailed)
        {
            return $"Cached model '{record.ModelId}' is marked as integrity-failed. Re-download the model.";
        }

        string? failedArtifact = requiredFiles.Select(NormalizePath)
            .FirstOrDefault(path => record.FailedOptionalArtifactPaths?.Contains(path, StringComparer.OrdinalIgnoreCase) == true);
        return failedArtifact is null ? null
            : $"Cached model '{record.ModelId}' file '{failedArtifact}' failed integrity verification. Re-download the affected variant.";
    }

    public static string NormalizePath(string path) => path.Replace('\\', '/').Trim('/');
}
