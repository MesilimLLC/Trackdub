#:property PublishAot=false
#:project ../../src/Trackdub.Domain/Trackdub.Domain.csproj

using System.Text.Json;
using Trackdub.Domain.VisualTracking;

// Run on independent acoustic envelopes only. Do not pass the outputs of visual extraction.
if (args.Length != 2)
{
    throw new ArgumentException("Expected measurements JSON and a new results path.");
}

var measurements = JsonSerializer.Deserialize<Measurements[]>(File.ReadAllBytes(args[0]))
    ?? throw new InvalidDataException("Missing measurements.");
var results = measurements.Select(input => new
{
    input.VideoSha256,
    input.Name,
    Matches = input.IsolatedTurn
        ? new[] { SpeechSynchrony.CheckIsolatedTurn(input.Tracks, input.Channels.Single()) }
        : SpeechSynchrony.Associate(input.Tracks, input.Channels)
}).ToArray();
using var stream = new FileStream(args[1], FileMode.CreateNew, FileAccess.Write);
JsonSerializer.Serialize(stream, results, new JsonSerializerOptions { WriteIndented = true });

internal sealed record Measurements(string VideoSha256, string Name, LipActivity[] Tracks, SpeechEnvelope[] Channels,
    bool IsolatedTurn = false);
