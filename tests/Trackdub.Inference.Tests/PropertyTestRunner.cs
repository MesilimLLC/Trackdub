using FsCheck;

namespace Trackdub.Inference.Tests;

internal static class PropertyTestRunner
{
    public static void Run(int maxTest, Property property)
    {
        var config = Config.QuickThrowOnFailure.WithMaxTest(maxTest);
        Check.One(config, property);
    }
}
