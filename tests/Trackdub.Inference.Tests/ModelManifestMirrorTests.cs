using System.Text.Json;
using Trackdub.Inference.Runtime.ModelManifest;

namespace Trackdub.Inference.Tests;

public sealed class ModelManifestMirrorTests
{
    private const string ValidSha = "a4a068cd6cf1ea8355b84327595838ca748ec29a25bc91fc82e6c299ccdc5808";

    [Fact]
    public void LoadCatalog_ValidDownloadMirrors_ParsesMirrorsAndFileMirrors()
    {
        string json = $$"""
            {
              "models": [
                {
                  "model_id": "onnx-community/silero-vad",
                  "task": "vad",
                  "engine_family": "silero-vad",
                  "license": "MIT",
                  "commercial_allowed": true,
                  "redistribution_allowed": true,
                  "requires_attribution": false,
                  "requires_user_consent": false,
                  "voice_cloning": false,
                  "commercial_use_verified": true,
                  "source_url": "https://huggingface.co/onnx-community/silero-vad",
                  "revision": "e71cae966052b992a7eca6b17738916ce0eca4ec",
                  "sha256": "{{ValidSha}}",
                  "root_path": "../../../../models/silero-vad",
                  "benchmark_entry": "onnx/model.onnx",
                  "download_mirrors": [
                    {
                      "provider": "r2",
                      "base_url": "https://models.trackdub.com/blobs/sha256",
                      "layout": "content-addressed-sha256",
                      "priority": 10,
                      "enabled": true
                    }
                  ],
                  "download_file_mirrors": {
                    "onnx/model.onnx": [
                      "https://models.trackdub.com/blobs/sha256/a4/{{ValidSha}}"
                    ]
                  }
                }
              ]
            }
            """;

        using JsonDocument doc = JsonDocument.Parse(json);
        ModelManifestCatalog catalog = ModelManifestLoader.LoadCatalog(doc.RootElement, "test-manifest.json");
        ModelManifest model = Assert.Single(catalog.Models);

        ModelDownloadMirror mirror = Assert.Single(model.DownloadMirrors);
        Assert.Equal("r2", mirror.Provider);
        Assert.Equal("https://models.trackdub.com/blobs/sha256", mirror.BaseUrl);
        Assert.Equal("content-addressed-sha256", mirror.Layout);
        Assert.Equal(10, mirror.Priority);
        Assert.True(mirror.Enabled);

        Assert.True(model.DownloadFileMirrors.TryGetValue("onnx/model.onnx", out IReadOnlyList<string>? urls));
        Assert.Equal([$"https://models.trackdub.com/blobs/sha256/a4/{ValidSha}"], urls);
    }

    [Theory]
    [InlineData("https://pub-abc123.r2.dev/blobs/sha256")]
    [InlineData("https://pub-abc123.r2.dev./blobs/sha256")]
    [InlineData("http://models.trackdub.com/blobs/sha256")]
    [InlineData("https://models.trackdub.com/models/latest")]
    [InlineData("https://models.trackdub.com/models/latest.txt")]
    [InlineData("https://huggingface.co/org/repo/resolve/main/model.onnx")]
    public void LoadCatalog_UnsafeMirrorUrl_ThrowsValidationException(string badUrl)
    {
        string json = $$"""
            {
              "models": [
                {
                  "model_id": "onnx-community/silero-vad",
                  "task": "vad",
                  "engine_family": "silero-vad",
                  "license": "MIT",
                  "commercial_allowed": true,
                  "redistribution_allowed": true,
                  "requires_attribution": false,
                  "requires_user_consent": false,
                  "voice_cloning": false,
                  "commercial_use_verified": true,
                  "sha256": "{{ValidSha}}",
                  "root_path": "../../../../models/silero-vad",
                  "benchmark_entry": "onnx/model.onnx",
                  "download_mirrors": [
                    {
                      "provider": "r2",
                      "base_url": "{{badUrl}}",
                      "layout": "content-addressed-sha256"
                    }
                  ]
                }
              ]
            }
            """;

        using JsonDocument doc = JsonDocument.Parse(json);
        Assert.Throws<ModelManifestValidationException>(() =>
            ModelManifestLoader.LoadCatalog(doc.RootElement, "test-manifest.json"));
    }

    [Fact]
    public void LoadCatalog_NonRedistributableModelWithMirrors_ThrowsValidationException()
    {
        string json = $$"""
            {
              "models": [
                {
                  "model_id": "org/restricted",
                  "task": "vad",
                  "engine_family": "demo",
                  "license": "custom",
                  "commercial_allowed": true,
                  "redistribution_allowed": false,
                  "requires_attribution": false,
                  "requires_user_consent": false,
                  "voice_cloning": false,
                  "commercial_use_verified": true,
                  "sha256": "{{ValidSha}}",
                  "root_path": "../../../../models/restricted",
                  "benchmark_entry": "model.onnx",
                  "download_mirrors": [
                    {
                      "provider": "r2",
                      "base_url": "https://models.trackdub.com/blobs/sha256",
                      "layout": "content-addressed-sha256"
                    }
                  ]
                }
              ]
            }
            """;

        using JsonDocument doc = JsonDocument.Parse(json);
        Assert.Throws<ModelManifestValidationException>(() =>
            ModelManifestLoader.LoadCatalog(doc.RootElement, "test-manifest.json"));
    }
}
