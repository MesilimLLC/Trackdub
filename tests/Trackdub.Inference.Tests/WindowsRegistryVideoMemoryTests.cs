using Trackdub.Inference.Onnx.Runtime.Planning;

namespace Trackdub.Inference.Tests;

public sealed class WindowsRegistryVideoMemoryTests
{
    private const long Rtx5070Bytes = 12_820_938_752;

    [Fact]
    public void The_64_bit_value_wins_over_the_32_bit_value_an_rtx_5070_reports()
    {
        Assert.Equal(12227, WindowsRegistryVideoMemory.ResolveMegabytes(qwMemorySize: Rtx5070Bytes, memorySize: -1_048_576));
    }

    [Fact]
    public void The_64_bit_value_is_read_from_binary_data_too()
    {
        Assert.Equal(12227, WindowsRegistryVideoMemory.ResolveMegabytes(BitConverter.GetBytes(Rtx5070Bytes), memorySize: null));
    }

    [Fact]
    public void A_lone_32_bit_value_is_unsigned()
    {
        Assert.Equal(4095, WindowsRegistryVideoMemory.ResolveMegabytes(qwMemorySize: null, memorySize: -1_048_576));
        Assert.Equal(4095, WindowsRegistryVideoMemory.ResolveMegabytes(qwMemorySize: null, BitConverter.GetBytes(-1_048_576)));
        Assert.Equal(2048, WindowsRegistryVideoMemory.ResolveMegabytes(qwMemorySize: null, memorySize: int.MinValue));
        Assert.Equal(1024, WindowsRegistryVideoMemory.ResolveMegabytes(qwMemorySize: null, memorySize: 1_073_741_824));
    }

    [Theory]
    [InlineData(0L)]
    [InlineData(-1L)]
    [InlineData(1_048_575L)]
    [InlineData("12 GB")]
    public void An_unusable_64_bit_value_falls_back_to_the_32_bit_value(object qwMemorySize)
    {
        Assert.Equal(1024, WindowsRegistryVideoMemory.ResolveMegabytes(qwMemorySize, memorySize: 1_073_741_824));
    }

    [Fact]
    public void No_usable_value_is_reported_as_unknown_rather_than_zero_or_negative()
    {
        Assert.Null(WindowsRegistryVideoMemory.ResolveMegabytes(qwMemorySize: null, memorySize: null));
        Assert.Null(WindowsRegistryVideoMemory.ResolveMegabytes(qwMemorySize: 0L, memorySize: 0));
        Assert.Null(WindowsRegistryVideoMemory.ResolveMegabytes(qwMemorySize: new byte[3], memorySize: "unknown"));
    }
}
