namespace Trackdub.Domain.VisualTracking;

/// <summary>Continuous normalized inner-lip separation on the source's 25 Hz grid.</summary>
public sealed record LipActivity(string Track, int StartFrame, IReadOnlyList<double> Apertures);

/// <summary>Independent, source-aligned audio energy. Never use the visually extracted target to identify itself.</summary>
public sealed record SpeechEnvelope(string Channel, IReadOnlyList<double> Rms);

public sealed record SpeechMatch(string Channel, string? ProposedTrack, double Correlation, int LagFrames,
    string Outcome);

/// <summary>Review-only matching of independent acoustic activity to visible articulation.
/// Channels can be anonymous. Neither a channel nor a match establishes a speaker identity.</summary>
public static class SpeechSynchrony
{
    // Experimental defaults for short, already synchronized inputs. The score is not a probability.
    private const int MinimumFrames = 50;
    private const int MaxLag = 3;
    private const double MinimumCorrelation = .35;
    private const double MinimumMargin = .10;

    public static IReadOnlyList<SpeechMatch> Associate(IReadOnlyList<LipActivity> tracks,
        IReadOnlyList<SpeechEnvelope> channels)
    {
        ArgumentNullException.ThrowIfNull(tracks);
        ArgumentNullException.ThrowIfNull(channels);
        if (tracks.Select(t => t.Track).Distinct().Count() != tracks.Count ||
            channels.Select(c => c.Channel).Distinct().Count() != channels.Count ||
            channels.Any(c => string.IsNullOrWhiteSpace(c.Channel) || c.Rms.Count != channels[0].Rms.Count ||
                c.Rms.Any(v => !double.IsFinite(v) || v < 0)) ||
            tracks.Any(t => string.IsNullOrWhiteSpace(t.Track) || t.StartFrame < 0 ||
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
            if (best.Correlation < MinimumCorrelation || ambiguous)
            {
                result.Add(best with
                {
                    ProposedTrack = null,
                    Outcome = best.Correlation < MinimumCorrelation ? "WeakSynchrony" : "Ambiguous"
                });
                continue;
            }

            result.Add(best);
        }

        return result;
    }

    private static SpeechMatch Score(SpeechEnvelope channel, LipActivity track)
    {
        double best = 0;
        int lag = 0;
        for (int shift = -MaxLag; shift <= MaxLag; shift++)
        {
            double x = 0, y = 0, xx = 0, yy = 0, xy = 0;
            int count = track.Apertures.Count - (2 * MaxLag);
            for (int i = MaxLag; i < track.Apertures.Count - MaxLag; i++)
            {
                double a = track.Apertures[i];
                double b = Math.Sqrt(channel.Rms[track.StartFrame + i + shift]);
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
                continue;
            }

            double correlation = (xy - (x * y / count)) / Math.Sqrt(vx * vy);
            if (correlation > best && double.IsFinite(correlation))
            {
                best = Math.Min(1, correlation);
                lag = shift;
            }
        }

        return new(channel.Channel, track.Track, best, lag, "Proposed");
    }
}
