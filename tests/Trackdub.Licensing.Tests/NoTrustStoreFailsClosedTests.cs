using Microsoft.Extensions.Logging.Abstractions;
using Xunit;

namespace Trackdub.Licensing.Tests;

// The public core ships no trusted key. Without a trust store, no token can verify
// and every token resolves to Free, including dev_unlimited tokens.
public sealed class NoTrustStoreFailsClosedTests
{
    private const string NotConfiguredReason = "License verification is not configured in this build";

    [Fact]
    public void Validator_without_trust_anchor_rejects_any_signature()
    {
        var validator = new LicenseTokenValidator();

        Assert.False(validator.HasTrustAnchor);
        Assert.False(validator.VerifySignature(null, [1, 2, 3], [4, 5, 6]));
    }

    [Fact]
    public async Task Service_without_trust_store_resolves_pro_token_to_free()
    {
        var tempBase = Directory.CreateTempSubdirectory().FullName;
        try
        {
            var token = TestTokenBuilder.BuildSignedToken(
                sub: "user-1",
                tier: "pro",
                machines: ["sha256:current"],
                iat: 1_700_000_000,
                exp: 2_000_000_000,
                signingKey: TestTokenBuilder.DefaultKey);

            var store = new LicenseFileStore(tempBase);
            store.WriteToken(token);

            var service = new LicenseService(
                store,
                new LicenseTokenParser(),
                new LicenseTokenValidator(),
                new StaticFingerprintProvider("sha256:current"),
                NullLogger<LicenseService>.Instance);

            var result = await service.InitializeAsync();

            Assert.Equal(LicenseTier.Free, result.Tier);
            Assert.Equal(NotConfiguredReason, result.DegradationReason);
            Assert.Equal(LicenseTier.Free, service.CurrentTier);
        }
        finally
        {
            Directory.Delete(tempBase, true);
        }
    }

    [Fact]
    public async Task Service_without_trust_store_rejects_dev_unlimited_token()
    {
        var tempBase = Directory.CreateTempSubdirectory().FullName;
        try
        {
            var token = TestTokenBuilder.BuildSignedToken(
                sub: "dev-1",
                tier: "pro",
                machines: ["sha256:current"],
                iat: 1_700_000_000,
                exp: null,
                devUnlimited: true,
                signingKey: TestTokenBuilder.DefaultKey);

            var store = new LicenseFileStore(tempBase);
            store.WriteToken(token);

            var service = new LicenseService(
                store,
                new LicenseTokenParser(),
                new LicenseTokenValidator(),
                new StaticFingerprintProvider("sha256:current"),
                NullLogger<LicenseService>.Instance);

            var result = await service.InitializeAsync();

            Assert.Equal(LicenseTier.Free, result.Tier);
            Assert.False(result.UnlimitedActivations);
            Assert.Equal(NotConfiguredReason, result.DegradationReason);
        }
        finally
        {
            Directory.Delete(tempBase, true);
        }
    }

    private sealed class StaticFingerprintProvider(string fingerprint) : IHardwareFingerprintProvider
    {
        public string GetFingerprint() => fingerprint;
    }
}
