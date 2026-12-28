using Trackdub.Contracts;
using Trackdub.Infrastructure.Components;

namespace Trackdub.Infrastructure.Tests.Components;

public sealed class PublicUrlComponentPackageAuthorizerTests
{
    private static CancellationToken Ct => TestContext.Current.CancellationToken;

    [Fact]
    public async Task SinglePart_UsesTheCatalogUrl_AndNeverExpires()
    {
        ComponentPackageAuthorization authorization = await new PublicUrlComponentPackageAuthorizer().AuthorizeAsync(
            new ComponentPackageAuthorizationRequest("c", "p", "1.0", 1, Renewal: false, "https://cdn.test/p.zip"), Ct);

        ComponentPackagePartLocation only = Assert.Single(authorization.Parts);
        Assert.Equal(1, only.Index);
        Assert.Equal("https://cdn.test/p.zip", only.Url.AbsoluteUri);
        Assert.Null(authorization.ExpiresAt);
    }

    [Fact]
    public async Task MultiPart_AppendsPartSuffixesToThePath()
    {
        ComponentPackageAuthorization authorization = await new PublicUrlComponentPackageAuthorizer().AuthorizeAsync(
            new ComponentPackageAuthorizationRequest("c", "p", "1.0", 3, Renewal: true, "https://cdn.test/dir/p.tar.gz?v=2"), Ct);

        Assert.Equal([1, 2, 3], authorization.Parts.Select(part => part.Index));
        Assert.Equal(
            [
                "https://cdn.test/dir/p.tar.gz.part001?v=2",
                "https://cdn.test/dir/p.tar.gz.part002?v=2",
                "https://cdn.test/dir/p.tar.gz.part003?v=2",
            ],
            authorization.Parts.Select(part => part.Url.AbsoluteUri));
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("not a url")]
    public async Task MissingUrl_IsRefusedWithAStableCode(string? url)
    {
        ComponentPackageAuthorizationException ex = await Assert.ThrowsAsync<ComponentPackageAuthorizationException>(
            () => new PublicUrlComponentPackageAuthorizer().AuthorizeAsync(
                new ComponentPackageAuthorizationRequest("c", "p", "1.0", 1, Renewal: false, url), Ct));

        Assert.Equal(PublicUrlComponentPackageAuthorizer.MissingUrlCode, ex.Code);
        Assert.False(ex.Retryable);
    }
}
