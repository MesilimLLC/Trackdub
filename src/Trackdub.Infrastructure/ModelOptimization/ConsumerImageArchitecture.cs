using System.Buffers.Binary;
using System.Reflection.PortableExecutable;
using System.Runtime.InteropServices;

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
        Read(executable, followShebang: true, Environment.GetEnvironmentVariable("PATH"));

    /// <summary>Reads like <see cref="Read(FileInfo?)"/>, resolving <c>#!/usr/bin/env</c> through <paramref name="searchPath"/>.</summary>
    internal static Architecture? Read(FileInfo? executable, string? searchPath) =>
        Read(executable, followShebang: true, searchPath);

    private static Architecture? Read(FileInfo? executable, bool followShebang, string? searchPath)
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

    private static FileInfo? ReadShebangInterpreter(FileInfo script, string? searchPath)
    {
        using StreamReader reader = script.OpenText();
        // Linux separates the interpreter from its argument with any blank, including a tab.
        string[] words = (reader.ReadLine()?[2..] ?? "").Split((char[]?)null, StringSplitOptions.RemoveEmptyEntries);
        string? interpreter = words.FirstOrDefault();

        // "#!/usr/bin/env [-S] python3" runs the first python3 on PATH, which need not be
        // host-native (an x64 venv on ARM64), so resolve it the same way.
        if (interpreter is not null && Path.GetFileName(interpreter) == "env")
        {
            return FindOnSearchPath(words.Skip(1).FirstOrDefault(word => !word.StartsWith('-') && !word.Contains('=')), searchPath);
        }

        return interpreter is not null && Path.IsPathFullyQualified(interpreter) ? new FileInfo(interpreter) : null;
    }

    private static FileInfo? FindOnSearchPath(string? program, string? searchPath) =>
        string.IsNullOrEmpty(program) || string.IsNullOrEmpty(searchPath)
            ? null
            : searchPath.Split(Path.PathSeparator, StringSplitOptions.RemoveEmptyEntries)
                .Select(directory => new FileInfo(Path.Join(directory, program)))
                .FirstOrDefault(candidate => candidate.Exists);
}
