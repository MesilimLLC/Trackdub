using System.Collections.Immutable;
using System.Globalization;
using Trackdub.Application.SemanticPrompts;
using Trackdub.Domain.VisualTracking;

namespace Trackdub.Application.Tests;

public sealed class MultiShotTargetValidatorTests
{
    private readonly VisualSourceKey source = new(Guid.NewGuid(), Guid.NewGuid(), new string('a', 64),
        0, 1, 1000, 0, 4000, 640, 480, 0, 1, 1, "test");
    private readonly RegionalSourceAudioFormat audio48 = new(1, 48000, 2, 0, 1, 48000, 192_000);
    private readonly RegionalSourceAudioFormat audio441 = new(1, 44100, 2, 0, 1, 44100, 176_400);
    private readonly long[] timeline = Enumerable.Range(0, 100).Select(i => i * 40L).ToArray();

    [Fact]
    public void ValidatedReadyTargetsPassInBothModes()
    {
        var speaker = Guid.NewGuid();
        var shotA = new VisualShot(Guid.NewGuid(), new(0, 1000));
        var shotB = new VisualShot(Guid.NewGuid(), new(1000, 2000));
        var trackA = Track(shotA.Id, [120, 360]);
        var trackB = Track(shotB.Id, [1120, 1360]);
        var revision = BuildRevision(speaker, [shotA, shotB], [trackA, trackB],
            withInferenceMasks: true, [new(0, 500), new(1000, 1500)]);

        MultiShotValidationTarget[] targets =
        [
            new(shotA.Id, trackA.Id, new(0, 500), 120),
            new(shotB.Id, trackB.Id, new(1000, 1500), 1120),
        ];

        var result = MultiShotTargetValidator.Validate(revision, source, speaker, targets, timeline,
            audio48, RegionalAudioTrimMode.Exact, 20, requirePublishedMasks: true);

        Assert.True(result.IsValid);
        Assert.Equal(2, result.Targets.Length);
        Assert.All(result.Targets, t => Assert.Equal(MultiShotMaskStatus.Ready, t.MaskStatus));
    }

    [Fact]
    public void MissingOrCanonicalMasksReturnNeedsGenerationInPrepModeAndBlockInSeparationMode()
    {
        var speaker = Guid.NewGuid();
        var shot = new VisualShot(Guid.NewGuid(), new(0, 1000));
        var track = Track(shot.Id, [120]);
        var revision = BuildRevision(speaker, [shot], [track], withInferenceMasks: false, [new(0, 500)]);

        MultiShotValidationTarget[] targets = [new(shot.Id, track.Id, new(0, 500), 120)];

        var sep = MultiShotTargetValidator.Validate(revision, source, speaker, targets, timeline,
            audio48, RegionalAudioTrimMode.Exact, 20, requirePublishedMasks: true);
        Assert.False(sep.IsValid);
        Assert.Equal(MultiShotMaskStatus.NeedsGeneration, Assert.Single(sep.Targets).MaskStatus);

        var prep = MultiShotTargetValidator.Validate(revision, source, speaker, targets, timeline,
            audio48, RegionalAudioTrimMode.Exact, 20, requirePublishedMasks: false);
        Assert.True(prep.IsValid);
        Assert.Equal(MultiShotMaskStatus.NeedsGeneration, Assert.Single(prep.Targets).MaskStatus);
        Assert.NotNull(Assert.Single(prep.Targets).InferencePlan);
    }

    [Fact]
    public void RejectsDuplicateShotsWrongShotTrackOverCapTrimAndInferenceGaps()
    {
        var speaker = Guid.NewGuid();
        var shotA = new VisualShot(Guid.NewGuid(), new(0, 1000));
        var shotB = new VisualShot(Guid.NewGuid(), new(1000, 2000));
        var trackA = Track(shotA.Id, [120]);
        var trackB = Track(shotB.Id, [1120]);
        var revision = BuildRevision(speaker, [shotA, shotB], [trackA, trackB], withInferenceMasks: false, []);

        // Duplicate shot ID
        var dup = MultiShotTargetValidator.Validate(revision, source, speaker,
            [new(shotA.Id, trackA.Id, new(0, 250), 120), new(shotA.Id, trackA.Id, new(250, 500), 120)],
            timeline, audio48, RegionalAudioTrimMode.Exact, 20, requirePublishedMasks: false);
        Assert.False(dup.IsValid);

        // Wrong-shot track
        var wrongTrack = MultiShotTargetValidator.Validate(revision, source, speaker,
            [new(shotA.Id, trackB.Id, new(0, 500), 1120)],
            timeline, audio48, RegionalAudioTrimMode.Exact, 20, requirePublishedMasks: false);
        Assert.False(wrongTrack.IsValid);

        // Over-cap inward trim (44.1 kHz needs 7 ms trim on 103, cap is 5 ms)
        var overCap = MultiShotTargetValidator.Validate(revision, source, speaker,
            [new(shotA.Id, trackA.Id, new(103, 500), 120)],
            timeline, audio441, RegionalAudioTrimMode.InwardContained, 5, requirePublishedMasks: false);
        Assert.False(overCap.IsValid);
        Assert.Equal(MultiShotMaskStatus.Blocked, Assert.Single(overCap.Targets).MaskStatus);

        // Missing real source frame in second inference cell [250, 500)
        long[] gappedTimeline = [120];
        var gapped = MultiShotTargetValidator.Validate(revision, source, speaker,
            [new(shotA.Id, trackA.Id, new(0, 500), 120)],
            gappedTimeline, audio48, RegionalAudioTrimMode.Exact, 20, requirePublishedMasks: false);
        Assert.False(gapped.IsValid);
        Assert.Equal(MultiShotMaskStatus.Blocked, Assert.Single(gapped.Targets).MaskStatus);
    }

    [Fact]
    public void OutOfOrderTargetDoesNotMaskSubsequentOverlapAndMissingModelHashNeedsGeneration()
    {
        var speaker = Guid.NewGuid();
        var shotA = new VisualShot(Guid.NewGuid(), new(0, 1000));
        var shotB = new VisualShot(Guid.NewGuid(), new(1000, 2000));
        var shotC = new VisualShot(Guid.NewGuid(), new(2000, 3000));
        var trackA = Track(shotA.Id, [120]);
        var trackB = Track(shotB.Id, [1120]);
        var trackC = Track(shotC.Id, [2120]);
        var revision = BuildRevision(speaker, [shotA, shotB, shotC], [trackA, trackB, trackC],
            withInferenceMasks: false, []);

        // Target 1: [1000, 1500), Target 2: [0, 500) (out-of-order), Target 3: [1200, 1500) (overlaps Target 1).
        var overlap = MultiShotTargetValidator.Validate(revision, source, speaker,
            [new(shotB.Id, trackB.Id, new(1000, 1500), 1120),
             new(shotA.Id, trackA.Id, new(0, 500), 120),
             new(shotC.Id, trackC.Id, new(1200, 1500), 2120)],
            timeline, audio48, RegionalAudioTrimMode.Exact, 20, requirePublishedMasks: false);
        Assert.False(overlap.IsValid);
        Assert.Equal(MultiShotMaskStatus.Blocked, overlap.Targets[1].MaskStatus);
        Assert.Equal(MultiShotMaskStatus.Blocked, overlap.Targets[2].MaskStatus);

        // Mask with missing ModelSha256 must return NeedsGeneration (matching ValidateRegionalMasks).
        var withBadMask = BuildRevision(speaker, [shotA], [trackA], withInferenceMasks: true, [new(0, 500)]);
        var stripped = withBadMask with
        {
            Map = withBadMask.Map with
            {
                ConditioningArtifacts = withBadMask.Map.ConditioningArtifacts
                    .Select(a => a with { ModelSha256 = null })
                    .ToImmutableArray(),
            },
        };
        var res = MultiShotTargetValidator.Validate(stripped, source, speaker,
            [new(shotA.Id, trackA.Id, new(0, 500), 120)],
            timeline, audio48, RegionalAudioTrimMode.Exact, 20, requirePublishedMasks: true);
        Assert.False(res.IsValid);
        Assert.Equal(MultiShotMaskStatus.NeedsGeneration, Assert.Single(res.Targets).MaskStatus);
    }

    private static VisualTrack Track(Guid shotId, long[] obsPts) =>
        new(Guid.NewGuid(), shotId, "face", "provider-v1",
            obsPts.Select(p => new VisualObservation(p, 0.1, 0.1, 0.2, 0.2, 0.9)).ToImmutableArray());

    private VisualMapRevision BuildRevision(Guid speaker, VisualShot[] shots, VisualTrack[] tracks,
        bool withInferenceMasks, VisualInterval[] ranges)
    {
        var bindings = ImmutableArray.CreateBuilder<SpeakerVisualBinding>();
        var activities = ImmutableArray.CreateBuilder<ActiveSpeakerSpan>();
        var artifacts = ImmutableArray.CreateBuilder<VisualConditioningArtifact>();
        var profile = VisualConditioningFrameProfile.ForKind(VisualConditioningKind.SegmentationMasks);

        for (int i = 0; i < shots.Length; i++)
        {
            bindings.Add(new(speaker, tracks[i].Id, shots[i].Range, BindingStatus.Confirmed));
            activities.Add(new(speaker, tracks[i].Id, shots[i].Range, ActivityStatus.Visible));

            if (withInferenceMasks && i < ranges.Length)
            {
                var plan = VisualFrameGridPlan.BuildInference(source, shots[i], ranges[i], 4, 125, timeline);
                foreach (var cell in plan.Cells)
                {
                    string producer = string.Create(CultureInfo.InvariantCulture,
                        $"sam3-v1;source-pts-sha256={plan.OriginalPtsSha256};frame-pts={cell.SourcePts!.Value};inference-timestamp={cell.TimestampSeconds!.Value:R}");
                    artifacts.Add(new(VisualConditioningKind.SegmentationMasks, tracks[i].Id, null,
                        cell.TargetRange, new string('d', 64), profile.Bytes, producer, profile.Recipe, new string('e', 64)));
                }
            }
        }

        var map = new VisualMap(source, [.. shots], [.. tracks], bindings.ToImmutable(),
            activities.ToImmutable())
        {
            ConditioningArtifacts = artifacts.ToImmutable(),
        };
        return new(Guid.NewGuid(), null, DateTimeOffset.UtcNow, map);
    }
}
