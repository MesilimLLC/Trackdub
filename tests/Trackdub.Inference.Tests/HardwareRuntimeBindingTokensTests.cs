using System.Text.Json;
using Trackdub.Domain;
using Trackdub.Inference.Runtime.Planning;

namespace Trackdub.Inference.Tests;

public sealed class HardwareRuntimeBindingTokensTests
{
    [Theory]
    [InlineData(0L)]
    [InlineData(305419896L)]
    [InlineData(-1L)]
    public void Dxgi_luid_token_round_trips(long luid)
    {
        string token = HardwareRuntimeBindingTokens.CreateDxgiAdapterLuid(luid);

        Assert.True(HardwareRuntimeBindingTokens.TryGetDxgiAdapterLuid(token, out long decoded));
        Assert.Equal(luid, decoded);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("0x12345678")]
    [InlineData("windows:dxgi-luid:v1:1234")]
    [InlineData("windows:dxgi-luid:v1:ZZZZZZZZZZZZZZZZ")]
    public void Invalid_or_unrecognized_tokens_are_rejected(string? token)
    {
        Assert.False(HardwareRuntimeBindingTokens.TryGetDxgiAdapterLuid(token, out _));
    }

    [Fact]
    public void Runtime_token_is_not_serialized_from_domain_inventory()
    {
        var device = new DeviceEntry(
            DeviceKind.DiscreteGpu,
            0,
            "GPU",
            "Vendor",
            8192,
            0,
            [ExecutionProviderKind.DirectMl],
            RuntimeBindingToken: HardwareRuntimeBindingTokens.CreateDxgiAdapterLuid(0x12345678));

        string json = JsonSerializer.Serialize(device);

        Assert.DoesNotContain("dxgi-luid", json, StringComparison.Ordinal);
        Assert.DoesNotContain("12345678", json, StringComparison.Ordinal);
    }
}
