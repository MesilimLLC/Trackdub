using FsCheck;

namespace Trackdub.Licensing.Tests;

internal static class PropertyTestRunner
{
    public static void Run(int maxTest, Property property)
    {
        var defaults = Config.QuickThrowOnFailure;
        var config = new Config(
            maxTest,
            defaults.MaxFail,
            defaults.Replay,
            defaults.Name,
            defaults.StartSize,
            defaults.EndSize,
            defaults.QuietOnSuccess,
            defaults.Every,
            defaults.EveryShrink,
            defaults.Arbitrary,
            defaults.Runner);
        Check.One(config, property);
    }
}
