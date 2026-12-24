using System.Globalization;

namespace Trackdub.Inference.Runtime.Planning;

/// <summary>
/// Encodes and interprets opaque runtime binding tokens carried through portable Domain values.
/// Platform-shaped values remain private to the inference runtime.
/// </summary>
public static class HardwareRuntimeBindingTokens
{
    private const string DxgiLuidPrefix = "windows:dxgi-luid:v1:";

    /// <summary>Creates an opaque token for validating a Windows DXGI adapter selection.</summary>
    public static string CreateDxgiAdapterLuid(long adapterLuid) =>
        DxgiLuidPrefix + unchecked((ulong)adapterLuid).ToString("X16", CultureInfo.InvariantCulture);

    /// <summary>Reads a Windows DXGI LUID token created by <see cref="CreateDxgiAdapterLuid"/>.</summary>
    public static bool TryGetDxgiAdapterLuid(string? token, out long adapterLuid)
    {
        adapterLuid = default;
        if (token is null || !token.StartsWith(DxgiLuidPrefix, StringComparison.Ordinal))
        {
            return false;
        }

        ReadOnlySpan<char> value = token.AsSpan(DxgiLuidPrefix.Length);
        if (value.Length != 16 || !ulong.TryParse(value, NumberStyles.AllowHexSpecifier, CultureInfo.InvariantCulture, out ulong bits))
        {
            return false;
        }

        adapterLuid = unchecked((long)bits);
        return true;
    }
}
