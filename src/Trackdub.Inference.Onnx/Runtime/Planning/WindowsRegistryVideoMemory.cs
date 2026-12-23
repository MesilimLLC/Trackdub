namespace Trackdub.Inference.Onnx.Runtime.Planning;

/// <summary>
/// Reads a display adapter's dedicated memory from its registry values. <c>HardwareInformation.MemorySize</c> is 32-bit
/// and cannot describe 4 GB or more, so <c>HardwareInformation.qwMemorySize</c> is preferred wherever a driver writes it.
/// </summary>
internal static class WindowsRegistryVideoMemory
{
    private const long BytesPerMegabyte = 1024 * 1024;

    /// <summary>Dedicated memory in MB, or null when neither value holds at least 1 MB.</summary>
    public static long? ResolveMegabytes(object? qwMemorySize, object? memorySize) =>
        (ReadPositiveBytes(qwMemorySize) ?? ReadPositiveBytes(memorySize)) / BytesPerMegabyte;

    private static long? ReadPositiveBytes(object? value)
    {
        long bytes = value switch
        {
            long quadWord => quadWord,
            int doubleWord => unchecked((uint)doubleWord),
            byte[] { Length: 8 } binary => BitConverter.ToInt64(binary),
            byte[] { Length: 4 } binary => BitConverter.ToUInt32(binary),
            _ => 0,
        };
        return bytes >= BytesPerMegabyte ? bytes : null;
    }
}
