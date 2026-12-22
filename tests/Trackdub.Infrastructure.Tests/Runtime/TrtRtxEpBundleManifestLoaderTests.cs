using System.Text;
using System.Text.Json;
using Trackdub.Infrastructure.Runtime.TrtRtxEp;

namespace Trackdub.Infrastructure.Tests.Runtime;

public sealed class TrtRtxEpBundleManifestLoaderTests
{
    [Fact]
    public void Load_repo_manifest_has_required_schema_and_rid_entries()
    {
        string manifestPath = ResolveRepoManifestPath();
        Assert.True(File.Exists(manifestPath), $"Expected manifest at {manifestPath}");

        TrtRtxEpBundleManifest manifest = TrtRtxEpBundleManifestLoader.Load(manifestPath);

        Assert.Equal(1, manifest.SchemaVersion);
        Assert.False(string.IsNullOrWhiteSpace(manifest.Version));
        Assert.False(string.IsNullOrWhiteSpace(manifest.CudaVariant));
        Assert.False(string.IsNullOrWhiteSpace(manifest.LicenseUrl));
        // The matrix covers every combination NVIDIA publishes: cu12/cu13 on x64, cu13-only on arm64.
        string[] expectedKeys =
        [
            "win-x64-cu13", "win-x64-cu12", "win-arm64-cu13",
            "linux-x64-cu13", "linux-x64-cu12", "linux-arm64-cu13",
        ];
        foreach (string key in expectedKeys)
        {
            Assert.True(manifest.Packages.ContainsKey(key), $"Missing package entry '{key}'.");
        }

        foreach (string rid in expectedKeys)
        {
            TrtRtxEpBundlePackage package = manifest.Packages[rid];
            Assert.False(string.IsNullOrWhiteSpace(package.ArchiveUrl));
            Assert.False(string.IsNullOrWhiteSpace(package.ArchiveKind));
            Assert.False(string.IsNullOrWhiteSpace(package.Sha256));
            Assert.True(package.SizeBytes > 0);
            Assert.StartsWith("https://", package.ArchiveUrl, StringComparison.OrdinalIgnoreCase);
        }
    }

    [Fact]
    public void Windows_required_files_match_the_pinned_runtime_version()
    {
        Assert.SkipUnless(OperatingSystem.IsWindows(), "The versioned DLL names are Windows-only.");

        using JsonDocument manifest = JsonDocument.Parse(File.ReadAllText(ResolveRepoManifestPath()));
        Version runtime = Version.Parse(manifest.RootElement.GetProperty("trtRtxRuntimeVersion").GetString()!);
        string suffix = $"_{runtime.Major}_{runtime.Minor}.dll";

        Assert.Contains($"tensorrt_rtx{suffix}", TrtRtxEpRequiredFiles.RequiredFileNames);
        Assert.Contains($"tensorrt_onnxparser_rtx{suffix}", TrtRtxEpRequiredFiles.RequiredFileNames);
    }

    [Fact]
    public void Load_missing_file_throws_file_not_found()
    {
        string missingPath = Path.Join(Path.GetTempPath(), $"missing-trt-rtx-manifest-{Guid.NewGuid():N}.json");
        Assert.Throws<FileNotFoundException>(() => TrtRtxEpBundleManifestLoader.Load(missingPath));
    }

    [Fact]
    public void Load_invalid_schema_throws()
    {
        string tempPath = Path.Join(Path.GetTempPath(), $"trt-rtx-manifest-{Guid.NewGuid():N}.json");
        try
        {
            File.WriteAllText(
                tempPath,
                """
                {
                  "schemaVersion": 99,
                  "version": "0.0.0",
                  "cudaVariant": "cu12",
                  "licenseUrl": "https://example.com",
                  "packages": {
                    "win-x64": {
                      "archiveUrl": "https://example.com/a.zip",
                      "archiveKind": "zip",
                      "sha256": "abc",
                      "sizeBytes": 1
                    }
                  }
                }
                """);

            InvalidOperationException ex = Assert.Throws<InvalidOperationException>(() => TrtRtxEpBundleManifestLoader.Load(tempPath));
            Assert.Contains("schemaVersion", ex.Message, StringComparison.OrdinalIgnoreCase);
        }
        finally
        {
            if (File.Exists(tempPath))
            {
                File.Delete(tempPath);
            }
        }
    }

    // Same tolerance as the AFX loader: the read is stream-based, so a manifest re-saved with a UTF-8
    // byte order mark and CRLF endings loads like the repository copy.
    [Fact]
    public void Load_reads_a_manifest_re_saved_with_a_utf8_bom_and_windows_newlines()
    {
        string tempPath = Path.Join(Path.GetTempPath(), $"trt-rtx-manifest-bom-{Guid.NewGuid():N}.json");
        try
        {
            File.WriteAllBytes(tempPath, WithBomAndWindowsNewlines(File.ReadAllText(ResolveRepoManifestPath())));

            TrtRtxEpBundleManifest manifest = TrtRtxEpBundleManifestLoader.Load(tempPath);

            Assert.Equal(1, manifest.SchemaVersion);
            Assert.True(manifest.Packages.ContainsKey("win-x64-cu13"));
            Assert.True(manifest.Packages.ContainsKey("linux-x64-cu13"));
        }
        finally
        {
            if (File.Exists(tempPath))
            {
                File.Delete(tempPath);
            }
        }
    }

    private static byte[] WithBomAndWindowsNewlines(string json) =>
    [
        0xEF,
        0xBB,
        0xBF,
        .. Encoding.UTF8.GetBytes(json
            .Replace("\r\n", "\n", StringComparison.Ordinal)
            .Replace("\n", "\r\n", StringComparison.Ordinal)),
    ];

    private static string ResolveRepoManifestPath()
    {
        string? dir = AppContext.BaseDirectory;
        for (int i = 0; i < 8 && dir is not null; i++)
        {
            string candidate = Path.Join(dir, "runtime", "trt-rtx-ep.manifest.json");
            if (File.Exists(candidate))
            {
                return candidate;
            }

            dir = Directory.GetParent(dir)?.FullName;
        }

        throw new InvalidOperationException("Could not locate runtime/trt-rtx-ep.manifest.json from test output directory.");
    }
}
