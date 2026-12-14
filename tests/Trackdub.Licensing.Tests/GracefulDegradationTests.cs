using Xunit;
using FsCheck;
using FsCheck.Fluent;
using Microsoft.Extensions.Logging.Abstractions;

namespace Trackdub.Licensing.Tests;

// Feature: licensing-and-tier-gates, Property 10: Graceful degradation — never throws
// **Validates: Requirements 6.1, 6.2, 6.3, 6.4, 1.4**
public sealed class GracefulDegradationTests : IDisposable
{
    private readonly string _tempDir;

    public GracefulDegradationTests()
    {
        _tempDir = Path.Join(Path.GetTempPath(), $"trackdub-degradation-{Guid.NewGuid()}");
        Directory.CreateDirectory(_tempDir);
    }

    [Fact]
    public void InitializeAsync_never_throws_for_arbitrary_token_content() => PropertyTestRunner.Run(100, InitializeAsync_never_throws_for_arbitrary_token_content_Property());

    private Property InitializeAsync_never_throws_for_arbitrary_token_content_Property() =>
        Prop.ForAll(ArbMap.Default.ArbFor<string>(), tokenContent =>
            DegradesToFree(InitializeTier(tokenContent, StaticFingerprint()), "arbitrary token content"));

    [Fact]
    public void InitializeAsync_never_throws_when_fingerprint_provider_throws() => PropertyTestRunner.Run(100, InitializeAsync_never_throws_when_fingerprint_provider_throws_Property());

    private Property InitializeAsync_never_throws_when_fingerprint_provider_throws_Property()
    {
        var tokenGen = from sub in ArbMap.Default.ArbFor<NonEmptyString>().Generator.Select(s => s.Get)
                       from tier in Gen.Elements("free", "pro")
                       from machines in Gen.Elements("sha256:aabb", "sha256:ccdd").ListOf()
                           .Select(ms => (IReadOnlyList<string>)ms.Distinct().ToList())
                       from iat in Gen.Choose(1_700_000_000, 1_900_000_000).Select(i => (long)i)
                       from exp in Gen.Frequency(
                           (2, Gen.Choose(2_000_000_000, 2_100_000_000).Select(i => (long?)i)),
                           (1, Gen.Constant((long?)null)))
                       select TestTokenBuilder.BuildSignedToken(sub, tier, machines, iat, exp);

        return Prop.ForAll(tokenGen.ToArbitrary(), token =>
            DegradesToFree(InitializeTier(
                token,
                new ThrowingFingerprintProvider(),
                TestTokenBuilder.CreateDefaultValidator()),
                "a token when the fingerprint provider throws"));
    }

    [Fact]
    public void InitializeAsync_never_throws_for_invalid_jwt_structures() => PropertyTestRunner.Run(100, InitializeAsync_never_throws_for_invalid_jwt_structures_Property());

    private Property InitializeAsync_never_throws_for_invalid_jwt_structures_Property()
    {
        // Generate strings with wrong dot counts: no dots, one dot, two dots (but garbage), four dots
        var invalidStructureGen = Gen.OneOf(
            // No dots at all
            ArbMap.Default.ArbFor<NonEmptyString>().Generator.Select(s => s.Get.Replace(".", "")),
            // One dot
            ArbMap.Default.ArbFor<NonEmptyString>().Generator.Two()
                .Select(t => $"{t.Item1.Get.Replace(".", "")}.{t.Item2.Get.Replace(".", "")}"),
            // Four dots
            ArbMap.Default.ArbFor<NonEmptyString>().Generator.ArrayOf(5)
                .Select(parts => string.Join(".", parts.Select(p => p.Get.Replace(".", "")))));

        return Prop.ForAll(invalidStructureGen.ToArbitrary(), invalidToken =>
            DegradesToFree(InitializeTier(invalidToken, StaticFingerprint()), "an invalid JWT structure"));
    }

    [Fact]
    public void InitializeAsync_never_throws_for_random_byte_content() => PropertyTestRunner.Run(100, InitializeAsync_never_throws_for_random_byte_content_Property());

    private Property InitializeAsync_never_throws_for_random_byte_content_Property() =>
        Prop.ForAll(ArbMap.Default.ArbFor<byte>().Generator.ArrayOf().ToArbitrary(), randomBytes =>
        {
            // Write raw bytes as a string — simulates corrupted file content
            string? content = randomBytes.Length > 0 ? Convert.ToBase64String(randomBytes) : null;
            return DegradesToFree(InitializeTier(content, StaticFingerprint()), "random bytes");
        });

    [Fact]
    public void InitializeAsync_never_throws_for_valid_base64_but_invalid_json() => PropertyTestRunner.Run(100, InitializeAsync_never_throws_for_valid_base64_but_invalid_json_Property());

    private Property InitializeAsync_never_throws_for_valid_base64_but_invalid_json_Property()
    {
        // Three base64url-encoded segments that decode but aren't valid JSON or claims
        var garbageBase64Gen = ArbMap.Default.ArbFor<NonEmptyString>().Generator.ArrayOf(3)
            .Select(parts =>
            {
                var encoded = parts.Select(p => Base64UrlEncode(System.Text.Encoding.UTF8.GetBytes(p.Get)));
                return string.Join(".", encoded);
            });

        return Prop.ForAll(garbageBase64Gen.ToArbitrary(), token =>
            DegradesToFree(InitializeTier(token, StaticFingerprint()), "valid base64 but invalid JSON"));
    }

    public void Dispose()
    {
        if (Directory.Exists(_tempDir))
            Directory.Delete(_tempDir, true);
    }

    /// <summary>
    /// Stores the token (or removes the stored token when null), runs a fresh
    /// <see cref="LicenseService"/> initialization, and returns the resolved tier.
    /// </summary>
    private LicenseTier? InitializeTier(
        string? token,
        IHardwareFingerprintProvider fingerprint,
        LicenseTokenValidator? validator = null)
    {
        var store = new LicenseFileStore(_tempDir);

        if (token is not null)
        {
            store.WriteToken(token);
        }
        else
        {
            store.DeleteToken();
        }

        using var activeValidator = validator ?? new LicenseTokenValidator();
        var service = new LicenseService(
            store,
            new LicenseTokenParser(),
            activeValidator,
            fingerprint,
            NullLogger<LicenseService>.Instance);

        return service.InitializeAsync().GetAwaiter().GetResult()?.Tier;
    }

    private static Property DegradesToFree(LicenseTier? tier, string scenario) =>
        (tier == LicenseTier.Free).Label($"Expected Free tier for {scenario}, got: {tier}");

    private static StaticFingerprintProvider StaticFingerprint() => new("sha256:test");

    private static string Base64UrlEncode(byte[] data) =>
        Convert.ToBase64String(data).TrimEnd('=').Replace('+', '-').Replace('/', '_');

    private sealed class ThrowingFingerprintProvider : IHardwareFingerprintProvider
    {
        public string GetFingerprint() =>
            throw new InvalidOperationException("Simulated fingerprint failure");
    }

    private sealed class StaticFingerprintProvider(string fingerprint) : IHardwareFingerprintProvider
    {
        public string GetFingerprint() => fingerprint;
    }
}
