using System.Security.Cryptography;

namespace Trackdub.Licensing;

/// <summary>
/// Verifies ES256 (ECDSA P-256 + SHA-256) signatures on license tokens
/// using a key resolved from an <see cref="ILicenseSignatureTrustStore"/>. The public core ships
/// no trusted key. Never throws — returns false on any error.
/// </summary>
internal sealed class LicenseTokenValidator : IDisposable
{
    private readonly ECDsa? _ecdsa;
    private readonly ILicenseSignatureTrustStore? _trustStore;

    /// <summary>
    /// Creates a validator with no trust anchor. Every signature is rejected.
    /// The public core ships no trusted key. Products supply an
    /// <see cref="ILicenseSignatureTrustStore"/>.
    /// </summary>
    public LicenseTokenValidator()
    {
    }

    /// <summary>
    /// Creates a validator with a custom public key PEM for testing.
    /// </summary>
    internal LicenseTokenValidator(string publicKeyPem)
    {
        var ecdsa = ECDsa.Create();
        try
        {
            ecdsa.ImportFromPem(publicKeyPem);
            _ecdsa = ecdsa;
        }
        catch
        {
            ecdsa.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Creates a validator that resolves the trusted key per-token via
    /// <paramref name="trustStore"/>.
    /// </summary>
    internal LicenseTokenValidator(ILicenseSignatureTrustStore trustStore)
    {
        _trustStore = trustStore;
    }

    /// <summary>
    /// Gets a value indicating whether this validator has any key that can verify a signature.
    /// </summary>
    internal bool HasTrustAnchor => _trustStore is not null || _ecdsa is not null;

    public void Dispose() => _ecdsa?.Dispose();

    /// <summary>
    /// Verifies the ES256 signature over the signing input bytes.
    /// Returns true if the signature is valid, false otherwise.
    /// Never throws.
    /// </summary>
    /// <param name="keyId">
    /// The unverified key id from the token's claims. Ignored when this validator
    /// was constructed without a trust store; the single configured key is used in that case,
    /// and every signature is rejected when no key was configured.
    /// </param>
    /// <param name="iss">
    /// The issuer claim from the token. Checked against the trust store when present.
    /// </param>
    /// <param name="aud">
    /// The audience claim from the token. Checked against the trust store when present.
    /// </param>
    public bool VerifySignature(string? keyId, byte[] signingInput, byte[] signature, string? iss = null, string? aud = null)
    {
        if (_trustStore is not null)
        {
            var publicKeyPem = _trustStore.ResolvePublicKeyPem(keyId);
            if (publicKeyPem is null)
            {
                return false;
            }

            if (!_trustStore.ValidateTokenIssuerAndAudience(keyId, iss, aud))
            {
                return false;
            }

            try
            {
                using var ecdsa = ECDsa.Create();
                ecdsa.ImportFromPem(publicKeyPem);
                return ecdsa.VerifyData(signingInput, signature, HashAlgorithmName.SHA256);
            }
            catch
            {
                return false;
            }
        }

        if (_ecdsa is null)
        {
            return false;
        }

        try
        {
            return _ecdsa.VerifyData(signingInput, signature, HashAlgorithmName.SHA256);
        }
        catch
        {
            return false;
        }
    }
}
