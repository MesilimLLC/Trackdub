using System.Buffers.Binary;
using System.Reflection.PortableExecutable;
using System.Runtime.InteropServices;
using System.Text;
using Trackdub.Infrastructure.ModelOptimization;

namespace Trackdub.Infrastructure.Tests;

public sealed class ConsumerImageArchitectureTests : IDisposable
{
    private readonly DirectoryInfo _root = Directory.CreateTempSubdirectory("trackdub-consumer-image-");

    [Theory]
    [InlineData(Machine.Amd64)]
    [InlineData(Machine.Arm64)]
    [InlineData(Machine.I386)]
    public void TrtRtxRuntimeIdentifier_follows_the_consumer_pe_machine(Machine machine)
    {
        Assert.SkipUnless(OperatingSystem.IsWindows(), "PE consumer images select a Windows RID.");
        // No TensorRT RTX bundle is published for x86, so an I386 consumer gets no RID at all.
        string? expected = machine switch
        {
            Machine.Amd64 => "win-x64",
            Machine.Arm64 => "win-arm64",
            _ => null
        };

        Assert.Equal(expected, OliveRecipePreparation.TrtRtxRuntimeIdentifier(WritePeImage(machine)));
    }

    [Fact]
    public void TrtRtxRuntimeIdentifier_falls_back_to_the_host_for_an_unreadable_consumer()
    {
        FileInfo consumer = WriteBytes("plain text"u8.ToArray());

        Assert.Equal(OliveRecipePreparation.TrtRtxRuntimeIdentifier(), OliveRecipePreparation.TrtRtxRuntimeIdentifier(consumer));
    }

    [Theory]
    [InlineData(Architecture.X64)]
    [InlineData(Architecture.Arm64)]
    public void Read_follows_a_shebang_to_the_elf_interpreter(Architecture expected)
    {
        FileInfo interpreter = WriteElfImage(expected);
        FileInfo script = WriteBytes(Encoding.UTF8.GetBytes($"#!{interpreter.FullName}\nimport olive\n"));

        Assert.Equal(expected, ConsumerImageArchitecture.Read(interpreter));
        Assert.Equal(expected, ConsumerImageArchitecture.Read(script));
    }

    [Fact]
    public void FindTrtRtxProviderLibrary_selects_the_bundle_for_the_consumer_executable_architecture()
    {
        Assert.SkipUnless(OperatingSystem.IsWindows(), "PE consumer images select a Windows RID.");
        const string fileName = "onnxruntime_providers_nv_tensorrt_rtx.dll";
        string userDataRoot = Path.Join(_root.FullName, "user-data");
        string x64 = Path.Join(userDataRoot, "Providers", "trt-rtx", "0.5.0", "cu13", "win-x64", fileName);
        string arm64 = Path.Join(userDataRoot, "Providers", "trt-rtx", "0.5.0", "cu13", "win-arm64", fileName);
        foreach (string library in new[] { x64, arm64 })
        {
            Directory.CreateDirectory(Path.GetDirectoryName(library)!);
            File.WriteAllBytes(library, []);
        }

        Assert.Equal(x64, OliveRecipePreparation.FindTrtRtxProviderLibrary(userDataRoot, _ => null, WritePeImage(Machine.Amd64)));
        Assert.Equal(arm64, OliveRecipePreparation.FindTrtRtxProviderLibrary(userDataRoot, _ => null, WritePeImage(Machine.Arm64)));
    }

    public void Dispose() => _root.Delete(recursive: true);

    private FileInfo WriteBytes(byte[] content)
    {
        FileInfo file = new(Path.Join(_root.FullName, Guid.NewGuid().ToString("N")));
        File.WriteAllBytes(file.FullName, content);
        return file;
    }

    private FileInfo WritePeImage(Machine machine)
    {
        // DOS header pointing at a PE signature and a COFF header with no optional header.
        byte[] image = new byte[0x80];
        image[0] = (byte)'M';
        image[1] = (byte)'Z';
        BinaryPrimitives.WriteInt32LittleEndian(image.AsSpan(0x3C), 0x40);
        "PE\0\0"u8.CopyTo(image.AsSpan(0x40));
        BinaryPrimitives.WriteUInt16LittleEndian(image.AsSpan(0x44), (ushort)machine);
        BinaryPrimitives.WriteUInt16LittleEndian(image.AsSpan(0x56), 0x0002);
        return WriteBytes(image);
    }

    private FileInfo WriteElfImage(Architecture architecture)
    {
        byte[] image = new byte[64];
        image[0] = 0x7F;
        "ELF"u8.CopyTo(image.AsSpan(1));
        image[4] = 2;
        image[5] = 1;
        // e_machine: EM_X86_64 = 62, EM_AARCH64 = 183.
        BinaryPrimitives.WriteUInt16LittleEndian(image.AsSpan(18), architecture == Architecture.Arm64 ? (ushort)183 : (ushort)62);
        return WriteBytes(image);
    }
}
