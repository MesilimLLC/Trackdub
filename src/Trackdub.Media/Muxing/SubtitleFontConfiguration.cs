using System.Security;

namespace Trackdub.Media.Muxing;

/// <summary>Registers bundled subtitle fallback fonts for one Linux FFmpeg process.</summary>
internal sealed class SubtitleFontConfiguration : IDisposable
{
    private readonly string configPath;

    private SubtitleFontConfiguration(string configPath) => this.configPath = configPath;

    public IReadOnlyDictionary<string, string> EnvironmentVariables =>
        new Dictionary<string, string> { ["FONTCONFIG_FILE"] = configPath };

    public static SubtitleFontConfiguration? Create(string? subtitlePath)
    {
        if (!OperatingSystem.IsLinux() || string.IsNullOrWhiteSpace(subtitlePath))
        {
            return null;
        }

        string fontDirectory = Path.Join(AppContext.BaseDirectory, "Assets", "SubtitleFonts");
        if (!Directory.Exists(fontDirectory))
        {
            return null;
        }

        string systemConfiguration = Environment.GetEnvironmentVariable("FONTCONFIG_FILE") is { Length: > 0 } configured
            ? configured
            : "/etc/fonts/fonts.conf";
        string path = Path.Join(Path.GetTempPath(), $"trackdub-fontconfig-{Guid.NewGuid():N}.conf");
        string xml = $"<?xml version=\"1.0\"?><!DOCTYPE fontconfig SYSTEM \"fonts.dtd\"><fontconfig>" +
            $"<include ignore_missing=\"yes\">{SecurityElement.Escape(systemConfiguration)}</include>" +
            $"<dir>{SecurityElement.Escape(fontDirectory)}</dir></fontconfig>";
        File.WriteAllText(path, xml);
        return new SubtitleFontConfiguration(path);
    }

    public static void AddWarnings(string? subtitlePath, string standardError, ICollection<string> warnings)
    {
        if (!string.IsNullOrWhiteSpace(subtitlePath) &&
            (standardError.Contains("failed to find any fallback with glyph", StringComparison.OrdinalIgnoreCase) ||
             standardError.Contains("Failed to load fontconfig fonts", StringComparison.OrdinalIgnoreCase)))
        {
            warnings.Add("Some subtitle characters could not be rendered because suitable fonts were unavailable.");
        }
    }

    public void Dispose() => File.Delete(configPath);
}
