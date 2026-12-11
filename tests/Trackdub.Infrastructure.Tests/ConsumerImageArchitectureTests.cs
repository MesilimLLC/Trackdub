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
        AssertSingleShebangWord(interpreter);
        FileInfo script = WriteBytes(Encoding.UTF8.GetBytes($"#!{interpreter.FullName}\nimport olive\n"));

        Assert.Equal(expected, ConsumerImageArchitecture.Read(interpreter));
        Assert.Equal(expected, ConsumerImageArchitecture.Read(script));
    }

    [Fact]
    public void Read_splits_the_shebang_on_tabs()
    {
        FileInfo interpreter = WriteElfImage(Architecture.Arm64);
        AssertSingleShebangWord(interpreter);
        FileInfo script = WriteBytes(Encoding.UTF8.GetBytes($"#!{interpreter.FullName}\t-E\n"));

        Assert.Equal(Architecture.Arm64, ConsumerImageArchitecture.Read(script));
    }

    [Fact]
    public void Read_resolves_an_env_launcher_through_the_search_path()
    {
        DirectoryInfo bin = _root.CreateSubdirectory("venv-bin");
        InstallProgram(bin, Architecture.X64);
        FileInfo script = WriteBytes("#!/usr/bin/env python3\nimport olive\n"u8.ToArray());

        Assert.Equal(Architecture.X64, ConsumerImageArchitecture.Read(script, bin.FullName));
        Assert.Null(ConsumerImageArchitecture.Read(script, Path.Join(_root.FullName, "empty")));
    }

    [Theory]
    [InlineData("-u PYTHONHOME")]
    [InlineData("--unset PYTHONHOME --chdir /opt")]
    public void Read_skips_env_option_operands(string options)
    {
        DirectoryInfo bin = _root.CreateSubdirectory("venv-opts");
        InstallProgram(bin, Architecture.X64);
        FileInfo script = WriteBytes(Encoding.UTF8.GetBytes($"#!/usr/bin/env -S {options} python3\n"));

        Assert.Equal(Architecture.X64, ConsumerImageArchitecture.Read(script, bin.FullName));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Read_prefers_the_explicit_env_search_path(bool assignment)
    {
        DirectoryInfo bin = _root.CreateSubdirectory("explicit-bin");
        DirectoryInfo fallback = _root.CreateSubdirectory("fallback-bin");
        InstallProgram(bin, Architecture.Arm64);
        InstallProgram(fallback, Architecture.X64);
        AssertSingleShebangWord(bin);
        string option = assignment ? "PATH=" : "-P ";
        FileInfo script = WriteBytes(Encoding.UTF8.GetBytes($"#!/usr/bin/env -S {option}{bin.FullName} python3\n"));

        Assert.Equal(Architecture.Arm64, ConsumerImageArchitecture.Read(script, fallback.FullName));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Read_skips_the_env_argv0_operand(bool longOption)
    {
        string option = longOption ? "--argv0" : "-a";
        DirectoryInfo bin = _root.CreateSubdirectory("argv0-bin");
        InstallProgram(bin, Architecture.Arm64);
        FileInfo script = WriteBytes(Encoding.UTF8.GetBytes($"#!/usr/bin/env -S {option} custom-argv0 python3\n"));

        Assert.Equal(Architecture.Arm64, ConsumerImageArchitecture.Read(script, bin.FullName));
    }

    [Fact]
    public void Read_runs_a_path_qualified_env_program_directly()
    {
        Assert.SkipUnless(OperatingSystem.IsLinux(), "A rooted '/...' program path is fully qualified only on Unix.");
        FileInfo interpreter = WriteElfImage(Architecture.Arm64);
        AssertSingleShebangWord(interpreter);
        FileInfo script = WriteBytes(Encoding.UTF8.GetBytes($"#!/usr/bin/env {interpreter.FullName}\n"));

        Assert.Equal(Architecture.Arm64, ConsumerImageArchitecture.Read(script, Path.Join(_root.FullName, "empty")));
    }

    [Fact]
    public void FindTrtRtxProviderLibrary_selects_the_linux_bundle_for_an_x64_child()
    {
        Assert.SkipUnless(OperatingSystem.IsLinux(), "ELF consumer images select a Linux RID.");
        const string fileName = "libonnxruntime_providers_nv_tensorrt_rtx.so";
        string userDataRoot = Path.Join(_root.FullName, "linux-data");
        string x64 = WriteBundle(userDataRoot, "linux-x64", fileName);
        WriteBundle(userDataRoot, "linux-arm64", fileName);
        FileInfo interpreter = WriteElfImage(Architecture.X64);
        AssertSingleShebangWord(interpreter);
        FileInfo olive = WriteBytes(Encoding.UTF8.GetBytes($"#!{interpreter.FullName}\nimport olive\n"));

        Assert.Equal("linux-x64", OliveRecipePreparation.TrtRtxRuntimeIdentifier(olive));
        Assert.Equal(x64, OliveRecipePreparation.FindTrtRtxProviderLibrary(userDataRoot, _ => null, olive));
    }

    [Fact]
    public void Read_follows_a_pip_shell_wrapper_to_its_quoted_interpreter()
    {
        DirectoryInfo spaced = _root.CreateSubdirectory("venv with space");
        string interpreter = Path.Join(spaced.FullName, "python3");
        File.Copy(WriteElfImage(Architecture.X64).FullName, interpreter);
        string wrapper = $"#!/bin/sh\n'''exec' \"{interpreter}\" \"$0\" \"$@\"\n' '''\nimport olive\n";

        Assert.Equal(Architecture.X64, ConsumerImageArchitecture.Read(WriteBytes(Encoding.UTF8.GetBytes(wrapper))));
    }

    [Fact]
    public void Read_skips_a_non_executable_search_path_entry()
    {
        Assert.SkipWhen(OperatingSystem.IsWindows(), "Windows has no execute bit to skip on.");
        DirectoryInfo first = _root.CreateSubdirectory("not-executable");
        DirectoryInfo second = _root.CreateSubdirectory("executable");
        InstallProgram(first, Architecture.Arm64, executable: false);
        InstallProgram(second, Architecture.X64);
        FileInfo script = WriteBytes("#!/usr/bin/env python3\n"u8.ToArray());

        Assert.Equal(Architecture.X64, ConsumerImageArchitecture.Read(script, $"{first.FullName}{Path.PathSeparator}{second.FullName}"));
    }

    [Fact]
    public void FindTrtRtxProviderLibrary_selects_the_bundle_for_the_consumer_executable_architecture()
    {
        Assert.SkipUnless(OperatingSystem.IsWindows(), "PE consumer images select a Windows RID.");
        const string fileName = "onnxruntime_providers_nv_tensorrt_rtx.dll";
        string userDataRoot = Path.Join(_root.FullName, "user-data");
        string x64 = WriteBundle(userDataRoot, "win-x64", fileName);
        string arm64 = WriteBundle(userDataRoot, "win-arm64", fileName);

        Assert.Equal(x64, OliveRecipePreparation.FindTrtRtxProviderLibrary(userDataRoot, _ => null, WritePeImage(Machine.Amd64)));
        Assert.Equal(arm64, OliveRecipePreparation.FindTrtRtxProviderLibrary(userDataRoot, _ => null, WritePeImage(Machine.Arm64)));
    }

    private static void AssertSingleShebangWord(FileSystemInfo entry) =>
        Assert.SkipUnless(!entry.FullName.Any(char.IsWhiteSpace), "This unquoted shebang fixture needs a whitespace-free temp path.");

    public void Dispose() => _root.Delete(recursive: true);

    private void InstallProgram(DirectoryInfo directory, Architecture architecture, bool executable = true)
    {
        string program = Path.Join(directory.FullName, "python3");
        File.Copy(WriteElfImage(architecture).FullName, program);
        if (executable && !OperatingSystem.IsWindows())
        {
            File.SetUnixFileMode(program, File.GetUnixFileMode(program) | UnixFileMode.UserExecute);
        }
    }

    private static string WriteBundle(string userDataRoot, string runtimeIdentifier, string fileName)
    {
        string library = Path.Join(userDataRoot, "Providers", "trt-rtx", "0.5.0", "cu13", runtimeIdentifier, fileName);
        Directory.CreateDirectory(Path.GetDirectoryName(library)!);
        File.WriteAllBytes(library, []);
        return library;
    }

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
