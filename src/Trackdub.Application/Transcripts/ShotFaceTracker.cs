using Trackdub.Contracts;
using Trackdub.Contracts.Pipeline;
using Trackdub.Domain.LipSynthesis;
using Trackdub.Domain.Speakers;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Application.Transcripts;

/// <summary>Produces review proposals for a supplied shot. Ambiguous matches break continuity.
/// No result from this tracker authorizes conditioning or lip synthesis.</summary>
public sealed class ShotFaceTracker(ILipSynthesisFaceTargetDiscovery discovery, IFileFingerprintService fingerprints)
{
    public async Task<VisualMap> AnalyzeAsync(string videoPath, VisualSourceKey source, VisualShot shot,
        IReadOnlyList<SpeakerTurn> turns, CancellationToken token)
    {
        var map = new VisualMap(source, [shot], [], [], []);
        map.Validate();
        var digest = await fingerprints.ComputeAsync(videoPath, token).ConfigureAwait(false);
        if (!string.Equals(source.Sha256, digest.Sha256, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidOperationException("Face tracking requires the original source.");
        }

        var paths = new List<Track>();
        var previous = new List<Track>();
        double Seconds(long pts) => (double)(pts - source.OriginPts) * source.TimeBaseNumerator / source.TimeBaseDenominator;
        long stride = Math.Max(1, (long)Math.Round(source.TimeBaseDenominator / (5d * source.TimeBaseNumerator)));
        for (long pts = shot.Range.Start; pts < shot.Range.End;)
        {
            token.ThrowIfCancellationRequested();
            long end = pts + Math.Min(stride, shot.Range.End - pts);
            var result = await discovery.DiscoverAsync(new(videoPath, TimeSpan.FromSeconds(Seconds(pts)),
                TimeSpan.FromSeconds(Seconds(end)), null), token).ConfigureAwait(false);
            var frame = result.Frame ?? throw new InvalidOperationException(result.SkipReason ?? "Face discovery unavailable.");
            if (frame.Width != source.Width || frame.Height != source.Height)
            {
                throw new InvalidOperationException("Decoded frame geometry changed.");
            }

            var current = new List<Track>();
            var faces = frame.Candidates.Where(f => f.Confidence >= .7).ToArray();
            foreach (var face in faces)
            {
                var box = face.NormalizedRegion;
                var matches = previous.Where(t => Matches(t.Box, box)).ToArray();
                Track track;
                if (matches.Length == 1 && faces.Count(f => Matches(matches[0].Box, f.NormalizedRegion)) == 1)
                {
                    track = matches[0];
                }
                else
                {
                    track = new Track();
                    paths.Add(track);
                }

                track.Add(pts, end, face, frame);
                current.Add(track);
            }

            previous = current;
            pts = end;
        }

        var tracks = paths.Where(t => t.Points.Count >= 3).ToArray();
        map = map with
        {
            Tracks = [.. tracks.Select(t => new VisualTrack(t.Id, shot.Id, "face",
            "face-discovery/iou-v1", [.. t.Points]))]
        };
        foreach (var track in tracks.Where(t => t.MotionCount >= 2))
        {
            var span = new VisualInterval(track.Points[0].Pts, track.End);
            var speakers = turns.Where(t => t.ProjectId == source.ProjectId &&
                t.StartSeconds < Seconds(span.End) && t.EndSeconds > Seconds(span.Start)).ToArray();
            if (speakers.Length != 1 || speakers[0].HasOverlap || speakers[0].StartSeconds > Seconds(span.Start) ||
                speakers[0].EndSeconds < Seconds(span.End) ||
                tracks.Any(t => t != track && t.MotionCount >= 2 && t.Points[0].Pts < span.End && t.End > span.Start))
            {
                continue;
            }

            map = map with
            {
                Bindings = map.Bindings.Add(new(speakers[0].SpeakerId, track.Id, span, BindingStatus.Proposed)),
                Activity = map.Activity.Add(new(speakers[0].SpeakerId, track.Id, span, ActivityStatus.Uncertain))
            };
        }

        map.Validate();
        return map;
    }

    private static bool Matches(FaceRegion a, FaceRegion b)
    {
        double w = Math.Min(a.X + a.Width, b.X + b.Width) - Math.Max(a.X, b.X);
        double h = Math.Min(a.Y + a.Height, b.Y + b.Height) - Math.Max(a.Y, b.Y);
        return w > 0 && h > 0 && w * h >= .5 * ((a.Width * a.Height) + (b.Width * b.Height) - (w * h));
    }

    private sealed class Track
    {
        public Guid Id { get; } = Guid.NewGuid();
        public List<VisualObservation> Points { get; } = [];
        public FaceRegion Box { get; private set; } = new(0, 0, 0, 0);
        public long End { get; private set; }
        public int MotionCount { get; private set; }
        private double? previousContrast;

        public void Add(long pts, long end, LipSynthesisFaceTargetCandidate face, LipSynthesisFaceTargetFrame frame)
        {
            Box = face.NormalizedRegion;
            End = end;
            Points.Add(new(pts, Box.X, Box.Y, Box.Width, Box.Height, face.Confidence));
            double contrast = Mean(.7) - Mean(.4);
            if (previousContrast is double last && Math.Abs(last - contrast) >= 12)
            {
                MotionCount++;
            }

            previousContrast = contrast;
            double Mean(double height)
            {
                double total = 0;
                for (int i = 0; i < 8; i++)
                {
                    int x = Math.Clamp((int)((Box.X + (Box.Width * (.325 + (i * .05)))) * frame.Width), 0, frame.Width - 1);
                    int y = Math.Clamp((int)((Box.Y + (Box.Height * height)) * frame.Height), 0, frame.Height - 1);
                    total += frame.Rgba.Span[checked((((y * frame.Width) + x) * 4) + 1)];
                }

                return total / 8;
            }
        }
    }
}
