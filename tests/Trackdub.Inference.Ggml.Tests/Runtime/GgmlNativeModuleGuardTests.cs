using Trackdub.Inference.Ggml.Runtime;

namespace Trackdub.Inference.Ggml.Tests.Runtime;

public sealed class GgmlNativeModuleGuardTests
{
    private static readonly string WhisperFolder = Path.Join(Path.GetTempPath(), "ggml-guard-whisper");
    private static readonly string AudioFolder = Path.Join(Path.GetTempPath(), "ggml-guard-audio");

    [Fact]
    public void FindConflictingModule_ReportsAGgmlCopyLoadedFromAnotherFolder()
    {
        string expected = Path.Join(WhisperFolder, "ggml.dll");
        string loaded = Path.Join(AudioFolder, "ggml.dll");

        string? conflict = GgmlNativeModuleGuard.FindConflictingModule("whisper.dll", [expected], [loaded]);

        Assert.NotNull(conflict);
        Assert.Contains("whisper.dll", conflict, StringComparison.Ordinal);
        Assert.Contains("ggml.dll", conflict, StringComparison.Ordinal);
        Assert.Contains(loaded, conflict, StringComparison.Ordinal);
    }

    [Fact]
    public void FindConflictingModule_MatchesFileNamesWithoutRegardToCase()
    {
        string expected = Path.Join(WhisperFolder, "ggml-base.dll");

        Assert.NotNull(GgmlNativeModuleGuard.FindConflictingModule(
            "whisper.dll",
            [expected],
            [Path.Join(AudioFolder, "GGML-BASE.DLL")]));
    }

    [Fact]
    public void FindConflictingModule_AllowsTheSameCopyFromTheSameFolder()
    {
        string expected = Path.Join(WhisperFolder, "ggml.dll");

        Assert.Null(GgmlNativeModuleGuard.FindConflictingModule(
            "whisper.dll",
            [expected],
            [expected]));
    }

    [Fact]
    public void FindConflictingModule_IgnoresUnrelatedModules()
    {
        string expected = Path.Join(WhisperFolder, "ggml.dll");

        Assert.Null(GgmlNativeModuleGuard.FindConflictingModule(
            "whisper.dll",
            [expected],
            [Path.Join(AudioFolder, "audiocpp.dll"), Path.Join(AudioFolder, "kernel32.dll")]));
    }
}
