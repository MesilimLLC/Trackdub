using System.Security.Cryptography;
using System.Text;
using Trackdub.Contracts;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Composition.Hardware;

/// <summary>
/// Hashes platform hardware identities with a per-installation secret. Only the HMAC result
/// leaves this class; raw PCI locations, adapter LUIDs, and registry identifiers are transient.
/// </summary>
internal sealed class InstallationHardwareBindingIdentityProvider : IHardwareBindingIdentityProvider
{
    private const string SecretFileName = "hardware-binding.key";
    private const int SecretLength = 32;

    private readonly string secretPath;
    private readonly Lazy<byte[]?> secret;

    public InstallationHardwareBindingIdentityProvider(IAppStoragePaths storagePaths)
    {
        ArgumentNullException.ThrowIfNull(storagePaths);
        secretPath = Path.Join(storagePaths.UserDataRoot, SecretFileName);
        secret = new Lazy<byte[]?>(LoadOrCreateSecret, LazyThreadSafetyMode.ExecutionAndPublication);
    }

    public string? CreateBindingKey(string platformIdentity)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(platformIdentity);
        byte[]? key = secret.Value;
        if (key is null)
        {
            return null;
        }

        byte[] digest = HMACSHA256.HashData(key, Encoding.UTF8.GetBytes(platformIdentity));
        return $"hmac-sha256-v1:{Convert.ToHexStringLower(digest)}";
    }

    private byte[]? LoadOrCreateSecret()
    {
        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(secretPath)!);
            if (File.Exists(secretPath))
            {
                return ReadSecret();
            }

            byte[] created = RandomNumberGenerator.GetBytes(SecretLength);
            var options = new FileStreamOptions
            {
                Mode = FileMode.CreateNew,
                Access = FileAccess.Write,
                Share = FileShare.None,
            };
            if (!OperatingSystem.IsWindows())
            {
                options.UnixCreateMode = UnixFileMode.UserRead | UnixFileMode.UserWrite;
            }

            // Published by rename, so an interrupted write never leaves a partial secret behind.
            string temporaryPath = $"{secretPath}.{Guid.NewGuid():N}.tmp";
            try
            {
                using (var stream = new FileStream(temporaryPath, options))
                {
                    stream.Write(created);
                    stream.Flush(flushToDisk: true);
                }

                File.Move(temporaryPath, secretPath, overwrite: false);
                return created;
            }
            catch (IOException) when (File.Exists(secretPath))
            {
                return ReadSecret();
            }
            finally
            {
                File.Delete(temporaryPath);
            }
        }
        catch
        {
            // Identity is an optimization and must never prevent CPU-only startup. Without a
            // trustworthy installation secret, callers receive no stable key and invalidate
            // device-specific history for this process.
            return null;
        }
    }

    private byte[]? ReadSecret()
    {
        byte[] existing = File.ReadAllBytes(secretPath);
        if (existing.Length != SecretLength)
        {
            return null;
        }

        if (!OperatingSystem.IsWindows())
        {
            File.SetUnixFileMode(secretPath, UnixFileMode.UserRead | UnixFileMode.UserWrite);
        }

        return existing;
    }
}
