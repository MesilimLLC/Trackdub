using Trackdub.Infrastructure.Licensing;

namespace Trackdub.Infrastructure.Tests;

public sealed class ModelDownloadAuthIsolationTests
{
    [Fact]
    public void Create_DoesNotSetGlobalAuthorizationHeader()
    {
        string? previous = Environment.GetEnvironmentVariable("HF_TOKEN");
        try
        {
            Environment.SetEnvironmentVariable("HF_TOKEN", "hf_test_secret_token");
            using HttpClient client = ModelDownloadHttpClientFactory.Create();
            Assert.Null(client.DefaultRequestHeaders.Authorization);
        }
        finally
        {
            Environment.SetEnvironmentVariable("HF_TOKEN", previous);
        }
    }

    [Theory]
    [InlineData("https://huggingface.co/org/repo/resolve/rev/model.onnx", true)]
    [InlineData("https://cdn-lfs.huggingface.co/file", true)]
    [InlineData("https://hf.co/org/repo/file", true)]
    [InlineData("http://huggingface.co/org/repo/file", false)]
    [InlineData("https://models.trackdub.com/blobs/sha256/aa/aaaa", false)]
    [InlineData("https://evil-huggingface.co/file", false)]
    [InlineData("https://storage.googleapis.com/bucket/file", false)]
    public void ApplyAuthentication_OnlyAttachesTokenToHuggingFaceHttpsHosts(string url, bool expectAuth)
    {
        string? previous = Environment.GetEnvironmentVariable("HF_TOKEN");
        try
        {
            Environment.SetEnvironmentVariable("HF_TOKEN", "hf_test_secret_token");
            using var request = new HttpRequestMessage(HttpMethod.Get, url);
            ModelDownloadHttpClientFactory.ApplyAuthentication(request);

            if (expectAuth)
            {
                Assert.NotNull(request.Headers.Authorization);
                Assert.Equal("Bearer", request.Headers.Authorization!.Scheme);
                Assert.Equal("hf_test_secret_token", request.Headers.Authorization.Parameter);
            }
            else
            {
                Assert.Null(request.Headers.Authorization);
            }
        }
        finally
        {
            Environment.SetEnvironmentVariable("HF_TOKEN", previous);
        }
    }
}
