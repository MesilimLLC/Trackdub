using System.Buffers.Binary;
using System.Text;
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
    public void ImportedCompanionDependencyResolver_AStaticallyLinkedRuntimeHasNoGgmlDependencies()
    {
        string root = Path.Join(Path.GetTempPath(), $"ggml-guard-static-{Guid.NewGuid():N}");
        try
        {
            Directory.CreateDirectory(root);
            string library = Path.Join(root, "audiocpp.dll");
            File.WriteAllBytes(library, CreatePeImage("kernel32.dll", "vulkan-1.dll"));

            string[] dependencies = GgmlNativeModuleGuard.ResolveImportedWindowsCompanionDependencyPaths(library);

            Assert.Empty(dependencies);
            Assert.Null(GgmlNativeModuleGuard.FindConflictingModule(
                "audiocpp.dll",
                dependencies,
                [Path.Join(WhisperFolder, "ggml.dll")]));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void ImportedCompanionDependencyResolver_ReturnsImportedGgmlDependenciesEvenWhenCompanionsAreMissing()
    {
        string root = Path.Join(Path.GetTempPath(), $"ggml-guard-dynamic-{Guid.NewGuid():N}");
        try
        {
            Directory.CreateDirectory(root);
            string library = Path.Join(root, "whisper.dll");
            string vulkan = Path.Join(root, "ggml-vulkan.dll");
            string ggml = Path.Join(root, "ggml.dll");
            File.WriteAllBytes(library, CreatePeImage("ggml.dll", "ggml-vulkan.dll", "vulkan-1.dll"));

            string[] dependencies = GgmlNativeModuleGuard.ResolveImportedWindowsCompanionDependencyPaths(library);

            Assert.Equal([vulkan, ggml], dependencies);
            Assert.NotNull(GgmlNativeModuleGuard.FindConflictingModule(
                "whisper.dll",
                dependencies,
                [Path.Join(AudioFolder, "ggml.dll")]));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void ImportedCompanionDependencyResolver_FailsClosedWhenImportsCannotBeInspected()
    {
        string root = Path.Join(Path.GetTempPath(), $"ggml-guard-invalid-{Guid.NewGuid():N}");
        try
        {
            Directory.CreateDirectory(root);
            string library = Path.Join(root, "audiocpp.dll");
            File.WriteAllBytes(library, [1, 2, 3]);

            Assert.Equal(
                [
                    Path.Join(root, "ggml-base.dll"),
                    Path.Join(root, "ggml-cpu.dll"),
                    Path.Join(root, "ggml-vulkan.dll"),
                    Path.Join(root, "ggml.dll")
                ],
                GgmlNativeModuleGuard.ResolveImportedWindowsCompanionDependencyPaths(library));
        }
        finally
        {
            Directory.Delete(root, recursive: true);
        }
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

    private static byte[] CreatePeImage(params string[] importedModuleNames)
    {
        const int peOffset = 0x80;
        const int coffOffset = peOffset + 4;
        const int optionalHeaderSize = 0xf0;
        const int optionalOffset = coffOffset + 20;
        const int sectionTableOffset = optionalOffset + optionalHeaderSize;
        const int sectionRawOffset = 0x200;
        const int sectionRva = 0x1000;
        const int sectionRawSize = 0x400;
        byte[] image = new byte[sectionRawOffset + sectionRawSize];

        image[0] = (byte)'M';
        image[1] = (byte)'Z';
        WriteUInt32(image, 0x3c, peOffset);
        image[peOffset] = (byte)'P';
        image[peOffset + 1] = (byte)'E';
        WriteUInt16(image, coffOffset, 0x8664);
        WriteUInt16(image, coffOffset + 2, 1);
        WriteUInt16(image, coffOffset + 16, optionalHeaderSize);
        WriteUInt16(image, optionalOffset, 0x20b);
        WriteUInt32(image, optionalOffset + 32, 0x1000);
        WriteUInt32(image, optionalOffset + 36, 0x200);
        WriteUInt32(image, optionalOffset + 56, 0x2000);
        WriteUInt32(image, optionalOffset + 60, 0x200);
        WriteUInt32(image, optionalOffset + 108, 16);

        byte[] sectionName = Encoding.ASCII.GetBytes(".rdata");
        Array.Copy(sectionName, 0, image, sectionTableOffset, sectionName.Length);
        WriteUInt32(image, sectionTableOffset + 8, sectionRawSize);
        WriteUInt32(image, sectionTableOffset + 12, sectionRva);
        WriteUInt32(image, sectionTableOffset + 16, sectionRawSize);
        WriteUInt32(image, sectionTableOffset + 20, sectionRawOffset);

        if (importedModuleNames.Length == 0)
        {
            return image;
        }

        int descriptorBytes = 20 * (importedModuleNames.Length + 1);
        WriteUInt32(image, optionalOffset + 120, sectionRva);
        WriteUInt32(image, optionalOffset + 124, (uint)descriptorBytes);
        int stringCursorRva = sectionRva + descriptorBytes;

        for (int index = 0; index < importedModuleNames.Length; index++)
        {
            int descriptorOffset = sectionRawOffset + (index * 20);
            uint thunkRva = (uint)(sectionRva + 0x300 + (index * 8));
            WriteUInt32(image, descriptorOffset, thunkRva);
            WriteUInt32(image, descriptorOffset + 12, (uint)stringCursorRva);
            WriteUInt32(image, descriptorOffset + 16, thunkRva);

            byte[] nameBytes = Encoding.ASCII.GetBytes(importedModuleNames[index]);
            int nameOffset = sectionRawOffset + (stringCursorRva - sectionRva);
            if (nameOffset + nameBytes.Length >= image.Length)
            {
                throw new InvalidOperationException("The synthetic PE section is too small for the import names.");
            }

            Array.Copy(nameBytes, 0, image, nameOffset, nameBytes.Length);
            stringCursorRva += nameBytes.Length + 1;
        }

        return image;
    }

    private static void WriteUInt16(byte[] buffer, int offset, ushort value) =>
        BinaryPrimitives.WriteUInt16LittleEndian(buffer.AsSpan(offset), value);

    private static void WriteUInt32(byte[] buffer, int offset, uint value) =>
        BinaryPrimitives.WriteUInt32LittleEndian(buffer.AsSpan(offset), value);
}
