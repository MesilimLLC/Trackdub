#:property PublishAot=false

using System.Text.Json;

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

/// <summary>Continuous normalized inner-lip separation on the source's 25 Hz grid.</summary>
internal sealed record LipActivity(string Track, int StartFrame, IReadOnlyList<double> Apertures);

/// <summary>Independent, source-aligned audio energy. Never use the visually extracted target to identify itself.</summary>
internal sealed record SpeechEnvelope(string Channel, IReadOnlyList<double> Rms);

internal sealed record SpeechMatch(string Channel, string? ProposedTrack, double Correlation, int LagFrames,
    string Outcome);

/// <summary>Review-only matching of independent acoustic activity to visible articulation.
/// Channels can be anonymous. Neither a channel nor a match establishes a speaker identity.</summary>
internal static class SpeechSynchrony
{
    // Experimental defaults for short, already synchronized inputs. The score is not a probability.
    private const int MinimumFrames = 50;
    private const int MaxLag = 3;
    private const double AnonymousMinimum = .50;
    private const double IsolatedMinimum = .45;
    private const double MinimumHalf = .15;
    private const double MinimumMotion = .20;
    private const double MinimumMargin = .10;

    public static IReadOnlyList<SpeechMatch> Associate(IReadOnlyList<LipActivity> tracks,
        IReadOnlyList<SpeechEnvelope> channels) => AssociateCore(tracks, channels, AnonymousMinimum);

    /// <summary>For a single independently isolated turn only. Never pass an anonymous separator channel.</summary>
    public static SpeechMatch CheckIsolatedTurn(IReadOnlyList<LipActivity> tracks, SpeechEnvelope turn) =>
        AssociateCore(tracks, [turn], IsolatedMinimum).Single();

    private static IReadOnlyList<SpeechMatch> AssociateCore(IReadOnlyList<LipActivity> tracks,
        IReadOnlyList<SpeechEnvelope> channels, double minimumCorrelation)
    {
        ArgumentNullException.ThrowIfNull(tracks);
        ArgumentNullException.ThrowIfNull(channels);
        if (tracks.Select(t => t.Track).Distinct().Count() != tracks.Count ||
            channels.Select(c => c.Channel).Distinct().Count() != channels.Count ||
            channels.Any(c => string.IsNullOrWhiteSpace(c.Channel) || c.Rms.Count != channels[0].Rms.Count ||
                c.Rms.Any(v => !double.IsFinite(v) || v < 0)) ||
            tracks.Any(t => string.IsNullOrWhiteSpace(t.Track) || t.StartFrame < 0 || t.Apertures.Count > 2500 ||
                t.Apertures.Any(v => !double.IsFinite(v) || v < 0) ||
                (channels.Count > 0 && (long)t.StartFrame + t.Apertures.Count > channels[0].Rms.Count)))
        {
            throw new ArgumentException("Expected unique, aligned, finite audio and visual measurements.");
        }

        var scores = (from channel in channels
                      from track in tracks
                      where track.Apertures.Count >= MinimumFrames
                      select Score(channel, track)).ToArray();
        var result = new List<SpeechMatch>();
        foreach (var channel in channels)
        {
            var ranked = scores.Where(s => s.Channel == channel.Channel).OrderByDescending(s => s.Correlation).ToArray();
            if (ranked.Length == 0)
            {
                result.Add(new(channel.Channel, null, 0, 0, "InsufficientFrames"));
                continue;
            }

            var best = ranked[0];
            bool ambiguous = scores.Any(s => s != best &&
                (s.Channel == best.Channel || s.ProposedTrack == best.ProposedTrack) &&
                s.Correlation > best.Correlation - MinimumMargin);
            if (best.Correlation < minimumCorrelation || ambiguous)
            {
                result.Add(best with
                {
                    ProposedTrack = null,
                    Outcome = best.Correlation < minimumCorrelation ? "WeakSynchrony" : "Ambiguous"
                });
                continue;
            }

            var face = tracks.Single(t => t.Track == best.ProposedTrack);
            result.Add(IsConsistent(face, channel, best.LagFrames) &&
                BeatsMisalignment(face, channel, best.Correlation) ? best :
                best with { ProposedTrack = null, Outcome = "InconsistentMotion" });
        }

        return result;
    }

    // A repeated pattern can align by chance. Challenge the peak with distant circular
    // offsets within this observation only. These samples never contribute positive support.
    private static bool BeatsMisalignment(LipActivity face, SpeechEnvelope channel, double peak)
    {
        int count = face.Apertures.Count;
        for (int offset = count / 4; offset <= 3 * count / 4; offset += Math.Max(1, count / 128))
        {
            if (Correlation(face, channel, offset, MaxLag, count - MaxLag) >= peak - MinimumMargin)
            {
                return false;
            }
        }
        return true;
    }

    // Require the same lag in both halves and agreement of changes over 120 ms.
    // This rejects one-off gestures and coincident slow trends. Never join across a gap.
    private static bool IsConsistent(LipActivity face, SpeechEnvelope channel, int lag)
    {
        int middle = face.Apertures.Count / 2;
        int end = face.Apertures.Count - MaxLag;
        return Correlation(face, channel, lag, MaxLag, middle) >= MinimumHalf &&
            Correlation(face, channel, lag, middle, end) >= MinimumHalf &&
            Correlation(face, channel, lag, MaxLag + 3, end, 3) >= MinimumMotion;
    }

    private static SpeechMatch Score(SpeechEnvelope channel, LipActivity track)
    {
        double best = 0;
        int lag = 0;
        for (int shift = -MaxLag; shift <= MaxLag; shift++)
        {
            double score = Correlation(track, channel, shift, MaxLag, track.Apertures.Count - MaxLag);
            if (score > best)
            {
                best = score;
                lag = shift;
            }
        }

        return new(channel.Channel, track.Track, best, lag, "Proposed");
    }

    private static double Correlation(LipActivity track, SpeechEnvelope channel, int shift,
        int start, int end, int difference = 0)
    {
        double x = 0, y = 0, xx = 0, yy = 0, xy = 0;
        int count = end - start;
        for (int i = start; i < end; i++)
        {
            int j = track.StartFrame + ((i + shift) % track.Apertures.Count);
            double a = track.Apertures[i];
            double b = Math.Sqrt(channel.Rms[j]);
            if (difference != 0)
            {
                a -= track.Apertures[i - difference];
                b -= Math.Sqrt(channel.Rms[j - difference]);
            }
            x += a;
            y += b;
            xx += a * a;
            yy += b * b;
            xy += a * b;
        }

        double vx = xx - (x * x / count);
        double vy = yy - (y * y / count);
        if (vx <= count * .0004 || vy <= 1e-9)
        {
            return 0;
        }

        double correlation = (xy - (x * y / count)) / Math.Sqrt(vx * vy);
        return double.IsFinite(correlation) ? Math.Clamp(correlation, -1, 1) : 0;
    }
}
