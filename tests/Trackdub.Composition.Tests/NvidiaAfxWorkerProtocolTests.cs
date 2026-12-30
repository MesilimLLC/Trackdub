using Trackdub.Composition.NvidiaAfx;
using Trackdub.Contracts;

namespace Trackdub.Composition.Tests;

public sealed class NvidiaAfxWorkerProtocolTests
{
    [Fact]
    public void FormatResponse_ProducesMarkerFramedJsonLine()
    {
        var response = new NvidiaAfxWorkerResponse(true, OutputSampleRate: 48000, BackendProfile: "studio-voice-hq");

        string framed = NvidiaAfxWorkerProtocol.FormatResponse(response);

        Assert.StartsWith(NvidiaAfxWorkerProtocol.ResponseMarker, framed, StringComparison.Ordinal);
        Assert.EndsWith("\n", framed, StringComparison.Ordinal);
        NvidiaAfxWorkerResponse? parsed = NvidiaAfxWorkerProtocol.TryParseResponse(framed);
        Assert.NotNull(parsed);
        Assert.True(parsed!.Succeeded);
        Assert.Equal(48000, parsed.OutputSampleRate);
        Assert.Equal("studio-voice-hq", parsed.BackendProfile);
    }

    [Theory]
    [InlineData("[afx] loading nvinfer_10.dll\n", "\nCUDA warning [afx] unrelated\n")]
    [InlineData("", "")]
    [InlineData("NVAudioEffects: stdout noise\r\n", "\r\nmore noise\r\n")]
    public void TryParseResponse_IgnoresNativeStdoutNoiseAroundResponse(string prefix, string suffix)
    {
        var response = new NvidiaAfxWorkerResponse(false, FailureReason: "probe failed");

        NvidiaAfxWorkerResponse? parsed = NvidiaAfxWorkerProtocol.TryParseResponse(
            prefix + NvidiaAfxWorkerProtocol.FormatResponse(response) + suffix);

        Assert.NotNull(parsed);
        Assert.False(parsed!.Succeeded);
        Assert.Equal("probe failed", parsed.FailureReason);
    }

    [Theory]
    [InlineData("")]
    [InlineData("{ \"succeeded\": true }")]
    [InlineData("TRACKDUB_AFX_RESPONSE_V1:{not json}\n")]
    public void TryParseResponse_ReturnsNull_WhenMarkerMissingOrPayloadMalformed(string stdout)
    {
        Assert.Null(NvidiaAfxWorkerProtocol.TryParseResponse(stdout));
    }

    [Theory]
    [InlineData(null, 120)]
    [InlineData("invalid", 120)]
    [InlineData("0", 5)]
    [InlineData("1", 5)]
    [InlineData("300", 300)]
    [InlineData("9999", 600)]
    public void ResolveProbeTimeout_ClampsConfiguredSeconds(string? configured, int expectedSeconds)
    {
        string? previous = Environment.GetEnvironmentVariable(NvidiaAfxWorkerClient.TimeoutSecondsEnvironmentVariable);
        try
        {
            Environment.SetEnvironmentVariable(NvidiaAfxWorkerClient.TimeoutSecondsEnvironmentVariable, configured);
            Assert.Equal(TimeSpan.FromSeconds(expectedSeconds), NvidiaAfxWorkerClient.ResolveProbeTimeout());
        }
        finally
        {
            Environment.SetEnvironmentVariable(NvidiaAfxWorkerClient.TimeoutSecondsEnvironmentVariable, previous);
        }
    }
}
