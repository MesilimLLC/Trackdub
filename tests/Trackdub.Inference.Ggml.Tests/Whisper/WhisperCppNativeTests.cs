using System.Runtime.InteropServices;
using Trackdub.Inference.Ggml.Whisper;

namespace Trackdub.Inference.Ggml.Tests.Whisper;

public sealed class WhisperCppNativeTests
{
    [Theory]
    [InlineData("1.9.6", true)]
    [InlineData("1.9.6-dev", false)]
    [InlineData("1.9.5", false)]
    [InlineData("1.10.0", false)]
    [InlineData(null, false)]
    public void IsSupportedVersion_AcceptsOnlyThePinnedUpstreamLayout(string? version, bool expected) =>
        Assert.Equal(expected, WhisperCppNative.IsSupportedVersion(version));

    [Fact]
    public void ParameterStructs_MatchThePinnedX64WhisperCppLayout()
    {
        if (nint.Size != 8)
        {
            return;
        }

        Assert.Equal(48, Marshal.SizeOf<WhisperCppNative.WhisperContextParams>());
        Assert.Equal(0, Marshal.OffsetOf<WhisperCppNative.WhisperContextParams>(nameof(WhisperCppNative.WhisperContextParams.UseGpu)).ToInt32());
        Assert.Equal(4, Marshal.OffsetOf<WhisperCppNative.WhisperContextParams>(nameof(WhisperCppNative.WhisperContextParams.GpuDevice)).ToInt32());
        Assert.Equal(40, Marshal.OffsetOf<WhisperCppNative.WhisperContextParams>(nameof(WhisperCppNative.WhisperContextParams.DtwMemSize)).ToInt32());
        Assert.Equal(304, Marshal.SizeOf<WhisperCppNative.WhisperFullParams>());
        Assert.Equal(20, Marshal.OffsetOf<WhisperCppNative.WhisperFullParams>(nameof(WhisperCppNative.WhisperFullParams.Translate)).ToInt32());
        Assert.Equal(104, Marshal.OffsetOf<WhisperCppNative.WhisperFullParams>(nameof(WhisperCppNative.WhisperFullParams.Language)).ToInt32());
        Assert.Equal(208, Marshal.OffsetOf<WhisperCppNative.WhisperFullParams>(nameof(WhisperCppNative.WhisperFullParams.AbortCallback)).ToInt32());
        Assert.Equal(280, Marshal.OffsetOf<WhisperCppNative.WhisperFullParams>(nameof(WhisperCppNative.WhisperFullParams.VadParams)).ToInt32());
    }


    [Theory]
    [InlineData(null, null)]
    [InlineData("", null)]
    [InlineData("auto", null)]
    [InlineData("AUTO", null)]
    [InlineData("en", "en")]
    [InlineData(" ES ", "es")]
    [InlineData("en-US", "en")]
    [InlineData("pt_BR", "pt")]
    [InlineData("portuguese", "portuguese")]
    [InlineData("haitian creole", "haitian creole")]
    [InlineData("english1", null)]
    [InlineData("e", null)]
    [InlineData("auto-detect", null)]
    public void AutoLanguageDetection_RequiresClearingTheNativeEnglishDefault(string? input, string? expected) =>
        Assert.Equal(expected, WhisperCppNativeSession.NormalizeTranscriptionLanguage(input));

    [Theory]
    [InlineData(null, null)]
    [InlineData("", null)]
    [InlineData(" AUTO ", null)]
    [InlineData("en", "en")]
    [InlineData("en-US", "en")]
    [InlineData("pt_BR", "pt")]
    [InlineData("english", "english")]
    [InlineData("portuguese", "portuguese")]
    [InlineData("haitian creole", "haitian creole")]
    public void RequireTranscriptionLanguage_NormalizesAndValidatesSupportedInput(string? input, string? expected)
    {
        int lookups = 0;

        string? actual = WhisperCppNativeSession.RequireTranscriptionLanguage(input, language =>
        {
            lookups++;
            return language is "en" or "pt" or "english" or "portuguese" or "haitian creole" ? 0 : -1;
        });

        Assert.Equal(expected, actual);
        Assert.Equal(expected is null ? 0 : 1, lookups);
    }

    [Theory]
    [InlineData("english1")]
    [InlineData("e")]
    [InlineData("auto-detect")]
    public void RequireTranscriptionLanguage_RejectsMalformedInputBeforeNativeLookup(string input)
    {
        bool lookupCalled = false;

        Assert.Throws<ArgumentException>(() => WhisperCppNativeSession.RequireTranscriptionLanguage(input, _ =>
        {
            lookupCalled = true;
            return 0;
        }));

        Assert.False(lookupCalled);
    }

    [Fact]
    public void RequireTranscriptionLanguage_RejectsACodeMissingFromTheNativeLanguageCatalog()
    {
        string? lookedUp = null;

        ArgumentException error = Assert.Throws<ArgumentException>(() =>
            WhisperCppNativeSession.RequireTranscriptionLanguage("zz", language =>
            {
                lookedUp = language;
                return -1;
            }));

        Assert.Equal("zz", lookedUp);
        Assert.Contains("not supported", error.Message, StringComparison.OrdinalIgnoreCase);
    }

    [Theory]
    [InlineData("Vulkan0", 0, true)]
    [InlineData("vulkan1", 1, true)]
    [InlineData("Vulkan1", 0, false)]
    [InlineData("CUDA0", 0, false)]
    [InlineData("ROCm0", 0, false)]
    [InlineData("Metal", 0, false)]
    [InlineData(null, 0, false)]
    public void VulkanBackendEvidence_AcceptsOnlyTheSelectedVulkanDevice(string? backendName, int expectedDeviceIndex, bool expected) =>
        Assert.Equal(expected, WhisperCppNativeSession.IsVulkanBackendName(backendName, expectedDeviceIndex));

    [Fact]
    public void GpuBackendLogParser_ReadsTheUpstreamInitializationMarker()
    {
        string? backend = WhisperCppNativeSession.ReadGpuBackendName([
            "whisper_backend_init_gpu: using Vulkan0 backend",
        ]);

        Assert.Equal("Vulkan0", backend);
    }

    [Fact]
    public void GpuBackendLogParser_DetectsInitializationFailureAfterTheUpstreamSelectionMarker()
    {
        string[] log =
        [
            "whisper_backend_init_gpu: using Vulkan0 backend",
            "whisper_backend_init_gpu: failed to initialize Vulkan0 backend",
        ];

        Assert.Equal("Vulkan0", WhisperCppNativeSession.ReadGpuBackendName(log));
        Assert.True(WhisperCppNativeSession.HasGpuBackendInitializationFailure(log));
    }

    [Fact]
    public void CompanionDependencyResolver_OrdersGgmlLibrariesBeforeWhisperAndPrefersLinuxSonames()
    {
        string root = Path.Join(Path.GetTempPath(), $"whispercpp-deps-{Guid.NewGuid():N}");
        try
        {
            Directory.CreateDirectory(root);
            string[] stems = ["ggml-base", "ggml-cpu", "ggml-vulkan", "ggml"];
            foreach (string stem in stems)
            {
                if (OperatingSystem.IsWindows())
                {
                    File.WriteAllBytes(Path.Join(root, stem + ".dll"), []);
                }
                else
                {
                    File.WriteAllBytes(Path.Join(root, $"lib{stem}.so.1"), []);
                    File.WriteAllBytes(Path.Join(root, $"lib{stem}.so"), []);
                }
            }

            string whisper = Path.Join(root, WhisperCppLibraryLocator.LibraryFileName);
            string[] paths = WhisperCppNative.ResolveCompanionDependencyPaths(whisper).ToArray();

            string[] expected = OperatingSystem.IsWindows()
                ? stems.Select(stem => Path.Join(root, stem + ".dll")).ToArray()
                : stems.Select(stem => Path.Join(root, $"lib{stem}.so.1")).ToArray();
            Assert.Equal(expected, paths);
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Locator_FindsLibraryBelowTheConfiguredRoot()
    {
        string root = Path.Join(Path.GetTempPath(), $"whispercpp-locator-{Guid.NewGuid():N}");
        try
        {
            string nested = Path.Join(root, "bin");
            Directory.CreateDirectory(nested);
            string library = Path.Join(nested, WhisperCppLibraryLocator.LibraryFileName);
            File.WriteAllBytes(library, []);

            WhisperCppLibraryLocator locator = new(root, null);

            Assert.Equal(library, locator.Find());
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Locator_PrefersTheConfiguredRootOverANestedCopy()
    {
        string root = Path.Join(Path.GetTempPath(), $"whispercpp-locator-{Guid.NewGuid():N}");
        try
        {
            string nested = Path.Join(root, "bin");
            Directory.CreateDirectory(nested);
            string direct = Path.Join(root, WhisperCppLibraryLocator.LibraryFileName);
            File.WriteAllBytes(direct, []);
            File.WriteAllBytes(Path.Join(nested, WhisperCppLibraryLocator.LibraryFileName), []);

            WhisperCppLibraryLocator locator = new(root, null);

            Assert.Equal(direct, locator.Find());
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Locator_LinuxAcceptsTheVersionedWhisperSonameWhenTheLinkerSymlinkIsAbsent()
    {
        if (OperatingSystem.IsWindows())
        {
            return;
        }

        string root = Path.Join(Path.GetTempPath(), $"whispercpp-locator-{Guid.NewGuid():N}");
        try
        {
            Directory.CreateDirectory(root);
            string library = Path.Join(root, "libwhisper.so.1");
            File.WriteAllBytes(library, []);

            WhisperCppLibraryLocator locator = new(root, null);

            Assert.Equal(library, locator.Find());
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Locator_OverrideDirectoryWinsOverManagedDirectory()
    {
        string managed = Path.Join(Path.GetTempPath(), $"whispercpp-managed-{Guid.NewGuid():N}");
        string overrideDirectory = Path.Join(Path.GetTempPath(), $"whispercpp-override-{Guid.NewGuid():N}");
        try
        {
            Directory.CreateDirectory(managed);
            Directory.CreateDirectory(overrideDirectory);
            string library = Path.Join(overrideDirectory, WhisperCppLibraryLocator.LibraryFileName);
            File.WriteAllBytes(Path.Join(managed, WhisperCppLibraryLocator.LibraryFileName), []);
            File.WriteAllBytes(library, []);

            WhisperCppLibraryLocator locator = new(managed, overrideDirectory);

            Assert.Equal(library, locator.Find());
        }
        finally
        {
            Directory.Delete(managed, recursive: true);
            Directory.Delete(overrideDirectory, recursive: true);
        }
    }
}
