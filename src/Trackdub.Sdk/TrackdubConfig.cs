using System.Text.Json;

using Trackdub.Contracts;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Sdk;

public sealed record TrackdubConfigPathSnapshot(
    string UserDataRoot,
    string UserCacheRoot,
    string? SharedAssetRoot,
    bool IsPortable,
    string ModelCacheDirectory,
    string ModelCacheIndexPath,
    string LogFilePath,
    string SettingsPath,
    string LayoutPath,
    string ToolCacheDirectory,
    string FfmpegToolCacheDirectory,
    string EngineCacheDirectory,
    string ComponentCacheDirectory,
    string? BundledManifestPath,
    string? BundledManifestLoadError);

public sealed record TrackdubConfigShowSnapshot(
    TrackdubConfigPathSnapshot Paths,
    bool SettingsFileExists,
    string? SettingsReadError,
    IReadOnlyList<RecentProjectEntry> RecentProjects,
    string? DefaultSourceLanguage,
    string? DefaultTargetLanguage,
    string ModelTierPreference);

public static class TrackdubConfig
{
    private static readonly JsonSerializerOptions SettingsJsonOptions = new()
    {
        PropertyNameCaseInsensitive = true,
    };

    public static TrackdubConfigPathSnapshot CapturePaths(TrackdubSessionFactory factory)
    {
        ArgumentNullException.ThrowIfNull(factory);

        IAppStoragePaths storagePaths = factory.GetRequiredService<IAppStoragePaths>();
        string? manifestPath = null;
        string? manifestError = null;

        if (BundledModelManifestRegistry.TryLoadDefault(out BundledModelManifestRegistry? registry, out string? error)
            && registry is not null)
        {
            manifestPath = registry.ManifestPath;
        }
        else
        {
            manifestError = error;
        }

        return new TrackdubConfigPathSnapshot(
            storagePaths.UserDataRoot,
            storagePaths.UserCacheRoot,
            storagePaths.SharedAssetRoot,
            storagePaths.IsPortable,
            storagePaths.ModelCacheDirectory,
            storagePaths.ModelCacheIndexPath,
            storagePaths.LogFilePath,
            storagePaths.SettingsPath,
            storagePaths.LayoutPath,
            storagePaths.ToolCacheDirectory,
            storagePaths.FfmpegToolCacheDirectory,
            storagePaths.EngineCacheDirectory,
            storagePaths.ComponentCacheDirectory,
            manifestPath,
            manifestError);
    }

    public static async Task<TrackdubConfigShowSnapshot> CaptureShowAsync(
        TrackdubSessionFactory factory,
        CancellationToken cancellationToken)
    {
        TrackdubConfigPathSnapshot paths = CapturePaths(factory);
        PersistedSettingsSnapshot persisted = await TryReadPersistedSettingsAsync(
            paths.SettingsPath,
            cancellationToken).ConfigureAwait(false);

        return new TrackdubConfigShowSnapshot(
            paths,
            persisted.SettingsFileExists,
            persisted.SettingsReadError,
            persisted.RecentProjects,
            persisted.DefaultSourceLanguage,
            persisted.DefaultTargetLanguage,
            persisted.ModelTierPreference);
    }

    private static async Task<PersistedSettingsSnapshot> TryReadPersistedSettingsAsync(
        string settingsPath,
        CancellationToken cancellationToken)
    {
        if (!File.Exists(settingsPath))
        {
            return new PersistedSettingsSnapshot(
                SettingsFileExists: false,
                SettingsReadError: null,
                RecentProjects: [],
                DefaultSourceLanguage: null,
                DefaultTargetLanguage: null,
                ModelTierPreference: StudioSettings.Default.ModelTierPreference);
        }

        try
        {
            // Read only the summary fields this snapshot reports. Deserializing the full
            // StudioSettings record here fails on real settings files: the persisted
            // enum overrides are key strings ("genai", "max-performance", ...) that only
            // JsonStudioSettingsService's tolerant converters understand.
            await using FileStream stream = File.OpenRead(settingsPath);
            using JsonDocument document = await JsonDocument
                .ParseAsync(stream, cancellationToken: cancellationToken)
                .ConfigureAwait(false);
            JsonElement root = document.RootElement;
            if (root.ValueKind is JsonValueKind.Null or JsonValueKind.Undefined)
            {
                return DefaultSnapshot(settingsFileExists: true);
            }

            if (root.ValueKind != JsonValueKind.Object)
            {
                throw new JsonException("Studio settings root must be a JSON object.");
            }

            IReadOnlyList<RecentProjectEntry> recentProjects = ReadRecentProjects(root);

            return new PersistedSettingsSnapshot(
                SettingsFileExists: true,
                SettingsReadError: null,
                RecentProjects: recentProjects,
                DefaultSourceLanguage: ReadOptionalString(root, "defaultSourceLanguage"),
                DefaultTargetLanguage: ReadOptionalString(root, "defaultTargetLanguage"),
                ModelTierPreference: ReadOptionalString(root, "modelTierPreference")
                    ?? StudioSettings.Default.ModelTierPreference);
        }
        catch (Exception ex) when (ex is JsonException or IOException or UnauthorizedAccessException)
        {
            return new PersistedSettingsSnapshot(
                SettingsFileExists: true,
                SettingsReadError: ex.Message,
                RecentProjects: [],
                DefaultSourceLanguage: null,
                DefaultTargetLanguage: null,
                ModelTierPreference: StudioSettings.Default.ModelTierPreference);
        }
    }

    private static PersistedSettingsSnapshot DefaultSnapshot(bool settingsFileExists) => new(
        SettingsFileExists: settingsFileExists,
        SettingsReadError: null,
        RecentProjects: [],
        DefaultSourceLanguage: null,
        DefaultTargetLanguage: null,
        ModelTierPreference: StudioSettings.Default.ModelTierPreference);

    private static IReadOnlyList<RecentProjectEntry> ReadRecentProjects(JsonElement root)
    {
        if (!TryGetProperty(root, "recentProjects", out JsonElement value)
            || value.ValueKind is JsonValueKind.Null or JsonValueKind.Undefined)
        {
            return [];
        }

        if (value.ValueKind != JsonValueKind.Array)
        {
            throw new JsonException("Studio settings 'recentProjects' must be an array.");
        }

        var projects = new List<RecentProjectEntry>();
        foreach (JsonElement entry in value.EnumerateArray())
        {
            RecentProjectEntry? recent = entry.Deserialize<RecentProjectEntry>(SettingsJsonOptions);
            if (recent is not null
                && recent.ProjectPath is not null
                && Directory.Exists(recent.ProjectPath))
            {
                projects.Add(recent);
            }
        }

        return projects;
    }

    private static string? ReadOptionalString(JsonElement root, string propertyName)
    {
        if (!TryGetProperty(root, propertyName, out JsonElement value)
            || value.ValueKind is JsonValueKind.Null or JsonValueKind.Undefined)
        {
            return null;
        }

        return value.ValueKind == JsonValueKind.String
            ? value.GetString()
            : throw new JsonException($"Studio settings '{propertyName}' must be a string.");
    }

    private static bool TryGetProperty(JsonElement obj, string name, out JsonElement value)
    {
        // JsonStudioSettingsService deserializes settings case-sensitively. Prefer exact-case
        // matches, with the last duplicate winning like JsonSerializer, and use a case-insensitive
        // match only when no exact-case property exists.
        bool foundExact = false;
        bool foundIgnoreCase = false;
        value = default;
        foreach (JsonProperty property in obj.EnumerateObject())
        {
            if (string.Equals(property.Name, name, StringComparison.Ordinal))
            {
                value = property.Value;
                foundExact = true;
            }
            else if (!foundExact
                && string.Equals(property.Name, name, StringComparison.OrdinalIgnoreCase))
            {
                value = property.Value;
                foundIgnoreCase = true;
            }
        }

        return foundExact || foundIgnoreCase;
    }

    private sealed record PersistedSettingsSnapshot(
        bool SettingsFileExists,
        string? SettingsReadError,
        IReadOnlyList<RecentProjectEntry> RecentProjects,
        string? DefaultSourceLanguage,
        string? DefaultTargetLanguage,
        string ModelTierPreference);
}
