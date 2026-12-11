using System.Buffers.Binary;
using System.Reflection.PortableExecutable;
using System.Runtime.InteropServices;
using System.Runtime.Versioning;
using System.Text.RegularExpressions;

namespace Trackdub.Infrastructure.ModelOptimization;

/// <summary>
/// Reads the CPU architecture a consumer executable runs as: a PE or ELF image, or the interpreter
/// named by a script's <c>#!</c> line (a Linux <c>olive</c> entry point is a Python script).
/// </summary>
internal static class ConsumerImageArchitecture
{
    private const int HeadLength = 64;

    private static readonly Dictionary<Machine, Architecture> PeArchitectures = new()
    {
        [Machine.Amd64] = Architecture.X64,
        [Machine.Arm64] = Architecture.Arm64,
        [Machine.I386] = Architecture.X86,
        [Machine.Arm] = Architecture.Arm,
        [Machine.ArmThumb2] = Architecture.Arm,
    };

    // ELF e_machine values: EM_386, EM_ARM, EM_X86_64, EM_AARCH64.
    private static readonly Dictionary<ushort, Architecture> ElfArchitectures = new()
    {
        [3] = Architecture.X86,
        [40] = Architecture.Arm,
        [62] = Architecture.X64,
        [183] = Architecture.Arm64,
    };

    public static Architecture? Read(FileInfo? executable) =>
        Read(executable, Environment.GetEnvironmentVariable("PATH"));

    /// <summary>Reads like <see cref="Read(FileInfo?)"/>, resolving <c>#!/usr/bin/env</c> through <paramref name="searchPath"/>.</summary>
    internal static Architecture? Read(FileInfo? executable, string? searchPath) =>
        Read(executable, followShebang: true, ParseSearchPath(searchPath ?? ""));

    private static DirectoryInfo[] ParseSearchPath(string searchPath) =>
        searchPath.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries)
            .Select(directory => new DirectoryInfo(directory))
            .ToArray();

    private static Architecture? Read(FileInfo? executable, bool followShebang, IReadOnlyList<DirectoryInfo> searchPath)
    {
        if (executable is not { Exists: true })
        {
            return null;
        }

        try
        {
            byte[] head = ReadHead(executable);
            return head switch
            {
                [(byte)'M', (byte)'Z', ..] => Lookup(PeArchitectures, ReadPeMachine(executable, head)),
                [0x7F, (byte)'E', (byte)'L', (byte)'F', ..] => Lookup(ElfArchitectures, ReadElfMachine(head)),
                [(byte)'#', (byte)'!', ..] when followShebang => Read(ReadShebangInterpreter(executable, searchPath), followShebang: false, searchPath),
                _ => null
            };
        }
        catch (Exception ex) when (ex is BadImageFormatException or IOException or UnauthorizedAccessException)
        {
            return null;
        }
    }

    private static Architecture? Lookup<TKey>(Dictionary<TKey, Architecture> table, TKey? key)
        where TKey : struct =>
        key is TKey value && table.TryGetValue(value, out Architecture architecture) ? architecture : null;

    private static byte[] ReadHead(FileInfo executable)
    {
        using FileStream stream = executable.OpenRead();
        byte[] buffer = new byte[HeadLength];
        int read = stream.ReadAtLeast(buffer, HeadLength, throwOnEndOfStream: false);
        return buffer[..read];
    }

    private static Machine? ReadPeMachine(FileInfo executable, byte[] head)
    {
        // Only the COFF Machine field is needed: e_lfanew -> "PE\0\0" -> Machine. Full header
        // validation would reject a launcher image the loader still runs.
        int peOffset = head.Length == HeadLength ? BinaryPrimitives.ReadInt32LittleEndian(head.AsSpan(0x3C, 4)) : -1;
        using FileStream stream = executable.OpenRead();
        if (peOffset < 0 || peOffset + 6 > stream.Length)
        {
            return null;
        }

        byte[] signature = new byte[6];
        stream.Position = peOffset;
        stream.ReadExactly(signature);
        return signature.AsSpan(0, 4).SequenceEqual("PE\0\0"u8)
            ? (Machine)BinaryPrimitives.ReadUInt16LittleEndian(signature.AsSpan(4, 2))
            : null;
    }

    private static ushort? ReadElfMachine(byte[] head)
    {
        // e_ident[EI_DATA] selects the byte order of e_machine at offset 18.
        if (head.Length < 20)
        {
            return null;
        }

        ReadOnlySpan<byte> field = head.AsSpan(18, 2);
        return head[5] == 2 ? BinaryPrimitives.ReadUInt16BigEndian(field) : BinaryPrimitives.ReadUInt16LittleEndian(field);
    }

    private static FileInfo? ReadShebangInterpreter(FileInfo script, IReadOnlyList<DirectoryInfo> searchPath)
    {
        using StreamReader reader = script.OpenText();
        // Linux separates the interpreter from its argument with any blank, including a tab.
        string[] words = (reader.ReadLine()?[2..] ?? "").Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        string? interpreter = words.FirstOrDefault();

        // "#!/usr/bin/env [-S] python3" runs the first python3 on PATH, which need not be
        // host-native (an x64 venv on ARM64), so resolve it the same way.
        if (interpreter is not null && Path.GetFileName(interpreter) == "env")
        {
            return ResolveEnvLauncher(words.Skip(1), searchPath);
        }

        // pip/distlib writes a "#!/bin/sh" wrapper when the interpreter path contains a space;
        // the real interpreter is the quoted path on its exec line, not the shell.
        if (interpreter is not null && Path.GetFileName(interpreter) == "sh")
        {
            return ReadShellWrapperInterpreter(reader);
        }

        return interpreter is not null && Path.IsPathFullyQualified(interpreter) ? new FileInfo(interpreter) : null;
    }

    // distlib's wrapper exec line: '''exec' "/path with space/bin/python3" "$0" "$@"
    private static readonly Regex ShellWrapperExec = new(
        @"^'''exec' ""(?<interpreter>[^""]+)"" ""\$0"" ""\$@""\s*$",
        RegexOptions.CultureInvariant);

    private static FileInfo? ReadShellWrapperInterpreter(StreamReader reader)
    {
        Match match = ShellWrapperExec.Match(reader.ReadLine() ?? "");
        string interpreter = match.Groups["interpreter"].Value;
        return match.Success && Path.IsPathFullyQualified(interpreter) ? new FileInfo(interpreter) : null;
    }

    // GNU env supports long operands; BSD env also supports -P to override the search path.
    private static readonly HashSet<string> EnvOptionsWithOperand = new(StringComparer.Ordinal)
    {
        "-u", "--unset", "-C", "--chdir", "-P", "-a", "--argv0",
    };

    private static FileInfo? ResolveEnvLauncher(IEnumerable<string> arguments, IReadOnlyList<DirectoryInfo> searchPath)
    {
        var paths = new EnvSearchPaths(searchPath);
        using IEnumerator<string> words = arguments.GetEnumerator();
        while (words.MoveNext())
        {
            string word = words.Current;
            if (IsEnvProgramWord(word)) return ResolveEnvProgram(word, paths.Effective);
            if (EnvOptionsWithOperand.Contains(word) && !words.MoveNext()) return null;
            paths = paths.Apply(word, words.Current);
        }

        return null;
    }

    private readonly record struct EnvSearchPaths(IReadOnlyList<DirectoryInfo> Assigned, IReadOnlyList<DirectoryInfo>? Explicit = null)
    {
        public IReadOnlyList<DirectoryInfo> Effective => Explicit ?? Assigned;

        public EnvSearchPaths Apply(string option, string operand) => option switch
        {
            "-P" => this with { Explicit = ParseSearchPath(operand) },
            _ when option.StartsWith("PATH=", StringComparison.Ordinal) => this with { Assigned = ParseSearchPath(option[5..]) },
            _ => this,
        };
    }

    // Options start with '-' and environment assignments contain '='; the first other word is the program.
    private static readonly Predicate<string> IsEnvProgramWord = word => !word.StartsWith('-') && !word.Contains('=');

    // env runs a program that contains a slash as given and searches PATH only for a bare name;
    // a relative path depends on the launcher's working directory, so it stays unresolved.
    private static FileInfo? ResolveEnvProgram(string? program, IReadOnlyList<DirectoryInfo> searchPath) =>
        program is null || !program.Contains('/') ? FindOnSearchPath(program, searchPath)
        : Path.IsPathFullyQualified(program) ? new FileInfo(program)
        : null;

    private static FileInfo? FindOnSearchPath(string? program, IReadOnlyList<DirectoryInfo> searchPath) =>
        string.IsNullOrEmpty(program)
            ? null
            : searchPath
                .Select(directory => new FileInfo(Path.Join(directory.FullName, program)))
                .FirstOrDefault(IsRunnable);

    // env skips a PATH entry it cannot execute, so a readable but non-executable file on Unix
    // must not decide the architecture; Windows has no execute bit.
    private static bool IsRunnable(FileInfo candidate) =>
        candidate.Exists && (OperatingSystem.IsWindows() || HasExecuteBit(candidate));

    [UnsupportedOSPlatform("windows")]
    private static bool HasExecuteBit(FileInfo candidate) =>
        (candidate.UnixFileMode & (UnixFileMode.UserExecute | UnixFileMode.GroupExecute | UnixFileMode.OtherExecute)) != 0;
}
