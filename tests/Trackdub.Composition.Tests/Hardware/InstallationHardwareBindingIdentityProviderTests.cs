using Trackdub.Composition.Hardware;
using Trackdub.Contracts;

namespace Trackdub.Composition.Tests.Hardware;

public sealed class InstallationHardwareBindingIdentityProviderTests
{
    [Fact]
    public void CreateBindingKey_UsesPersistentInstallationHmacWithoutExposingHardwareIdentity()
    {
        string tempRoot = Path.Join(Path.GetTempPath(), $"trackdub-hardware-binding-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempRoot);
        try
        {
            var paths = new TestAppStoragePaths(Path.Join(tempRoot, "user-data"));
            const string rawIdentity = "linux:pci:0000:01:00.0:vendor:10DE:device:2684";
            var firstInstallProvider = new InstallationHardwareBindingIdentityProvider(paths);
            string? key = firstInstallProvider.CreateBindingKey(rawIdentity);

            Assert.NotNull(key);
            Assert.StartsWith("hmac-sha256-v1:", key, StringComparison.Ordinal);
            Assert.DoesNotContain("0000:01:00.0", key, StringComparison.Ordinal);
            Assert.Equal(32, new FileInfo(Path.Join(paths.UserDataRoot, "hardware-binding.key")).Length);

            Assert.Equal("hardware-binding.key", Path.GetFileName(Assert.Single(Directory.GetFiles(paths.UserDataRoot))));

            var reopenedProvider = new InstallationHardwareBindingIdentityProvider(paths);
            Assert.Equal(key, reopenedProvider.CreateBindingKey(rawIdentity));
            Assert.NotEqual(key, reopenedProvider.CreateBindingKey("linux:pci:0000:02:00.0:vendor:10DE:device:2684"));
        }
        finally
        {
            if (Directory.Exists(tempRoot))
            {
                Directory.Delete(tempRoot, recursive: true);
            }
        }
    }

    private sealed class TestAppStoragePaths(string userDataRoot) : IAppStoragePaths
    {
        public string RootDirectory => userDataRoot;
        public string UserDataRoot => userDataRoot;
        public string UserCacheRoot => Path.Join(userDataRoot, "cache");
        public string? SharedAssetRoot => null;
        public bool IsPortable => false;
        public string ModelCacheDirectory => Path.Join(UserCacheRoot, "models");
        public string ModelCacheIndexPath => Path.Join(ModelCacheDirectory, "index.json");
        public string LogFilePath => Path.Join(userDataRoot, "trackdub.log");
        public string SettingsPath => Path.Join(userDataRoot, "settings.json");
        public string LayoutPath => Path.Join(userDataRoot, "layout.json");
        public string ToolCacheDirectory => Path.Join(UserCacheRoot, "tools");
        public string FfmpegToolCacheDirectory => Path.Join(ToolCacheDirectory, "ffmpeg");
        public string EngineCacheDirectory => Path.Join(UserCacheRoot, "engines");
        public string ComponentCacheDirectory => Path.Join(UserCacheRoot, "components");
    }
}
