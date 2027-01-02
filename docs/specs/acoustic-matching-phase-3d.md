# Phase 3D — Speaker distance and acoustic perspective

**Proposed, opt-in, off by default.**
[Phase 3C](../plans/acoustic-matching-plan.md) retains environment editing.
Lab measurement may precede 3A. The sole early rendering path is Manual
attenuation with reviewed import, shared mapping, a qualified direct-only
table, safety gates and room processing off. All other rendering requires
qualified 3A. Recorded perspective also requires 3B. No driver ships without
its evidence producer and held-out qualification. A room send always requires
a qualified 3A room. Legacy convolution is incompatible.

## 1. What the user sees and hears

Show three independent results at the playhead. Display a range in metres
only for calibrated geometry. Show the evidence source and reason for any
unknown result. Allow the editor to preview the base mix and the simulation
at matched monitoring level.

| Result | Meaning | Example |
| --- | --- | --- |
| Camera | Face landmark depth along the optical axis, or straight-line range when a calibrated ray is available | Twice the anchor depth |
| Microphone | Mouth to the active microphone capsule, with microphone ID | 0.16–0.20 m |
| Audible perspective | Intended apparent distance in the dub | Near, neutral, far, or unchanged |

A presenter walking away with a lapel mic can show increasing camera depth
and constant microphone range. Preserve that close sound in source matching.
An editor can choose camera perspective for a dramatic effect. A zoom alone
must never move the voice. A cut to a close-up must never imply a mic change.

## 2. Evidence and calibration

For visual drivers use the [pan resolver](../plans/face-tracked-pan-plan.md) once in shared
preparation. Read original normalized `VisualObservation` boxes by source PTS
only for a reviewed, current, uniquely associated visible speaker. Use the
original query window before reflow. Never use box size to choose a speaker.
Exclude overlap from automatic visual estimation in v1. Extrapolated pan,
center fallback and `MeanFaceAreaFraction` summaries supply no motion samples.

A reviewed visual calibration binds source hash, visual revision, shot, track,
speaker, half-open PTS interval, detector and decode recipe, image geometry,
projection model, pose validity and uncertainties. Record fixed framing
attestation or a synchronized focal length and crop transform per sample.
Validate orientation, pixel aspect and stabilization in the same coordinate
system as the boxes. Unknown framing, clipped or occluded faces, unsupported
pose, unreliable boxes or missing transforms break the run. Require reviewed
validity intervals where the detector lacks these signals. Split at edits,
camera switches, track breaks and calibration changes. Never bridge a gap.

### 2.1 Producers and immutable evidence

Application exposes reviewed CLI and SDK import, list, select and rollback
operations following [environment import](acoustic-matching-phase-2b1.md).
An editor exports a template against the current project, fills the source
intervals and evidence, reviews the resolved speaker and channel timeline,
then submits the complete manifest with expected selected revision (nullable).
The same path produces fixed-framing attestations, lens and crop tracks,
measured anchors, mic measurements, capsule transforms, routing, validity
masks, manual presets, curves and bypass overrides. Manual input needs
speaker and source timing only. It requires no visual or geometric evidence.

Each immutable project manifest binds schema, project, media and source hash,
source timebase, parent revision, author, review provenance and distinct
decision ID per row. Rows carry speaker, half-open source PTS, kind, payload
hash and applicable shot, track, visual revision, environment, mic and channel
IDs. Use SI units, camera axes right/down/forward and timestamped rigid
transforms into that frame. Include uncertainty bounds and clock mapping.
Store payloads by SHA-256 of canonical bytes. Revision ID is SHA-256 of
the V2-encoded manifest in listed order with rows sorted by decision ID.
Validate references, hashes, positive scales, finite ordered bounds, rigid
poses, time coverage, routing uniqueness and strictly increasing keyframes.
Require manual endpoints at both interval limits (end is a limiting value).
Reject overlapping overrides for the same speaker. Different speakers may
overlap and retain distinct decision IDs. Reject the complete import on error.

Stage immutable blobs, then atomically compare and swap the selected pointer
against the expected revision. On conflict retain the current selection and
require rebase and review. Rollback uses the same check to select a retained,
revalidated revision. Under the shared generation lock invalidate preparation
and resume together via ResumeAssessment.InvalidateAfterStateChange on
selection, rollback, publication or upstream dependency change. Revalidate
on restart. Never silently rebind stale evidence.

A versioned upstream landmark provider or reviewed import publishes
LandmarkTrackV1. Its key hashes the following header in order using V2 rules.
Include project, media, source hash, visual revision and track digest, shot,
track, speaker, decode and geometry digest, source timebase (seconds per PTS
tick), producer ID and version, model version and digest, settings digest,
landmark schema and uncertainty policy digest. Bind each sample to an original
observation PTS (Int64, unique and increasing). Store validity and occlusion,
yaw/pitch/roll in radians with bounds, pose validity, and named landmarks
(face reference, left/right width endpoints, mouth center) with individual
validity and closed x/y uncertainty intervals around each estimate in upright
normalized display coordinates. Reject out-of-frame points and mismatched
bindings.

#### Canonical landmark bytes

The lookup key is SHA-256 of the canonical header bytes above. The immutable
revision is SHA-256 of those same bytes immediately followed by SampleArray.
Hash binary payloads directly, without JSON, padding or a header hash in
place of the header. Use this field order for the entire sample suffix.

```text
SampleArray = UInt32 count, Sample[count]
Sample      = Int64 pts, Bool valid, Bool occluded, Bool poseValid,
              [Bound yaw, Bound pitch, Bound roll if poseValid], Point[4]
Point       = Bool valid, [Bound x, Bound y if valid]
Bound       = Float64 lower, Float64 estimate, Float64 upper
```

Encode all numeric fields little-endian. Use signed two's-complement PTS
and finite IEEE-754 binary64 bounds. Canonicalize negative zero to positive zero. Bool is one byte
(00 false, 01 true). Brackets around conditional fields contribute no bytes
when false. No additional tags. Point slots always occur in ordinal order
FaceReference, LeftWidthEndpoint, MouthCenter, RightWidthEndpoint, without
names or a point count. Encode absent points as invalid. An invalid sample
requires false pose and point validity flags. Preserve its occlusion flag.
Reject unknown or duplicate names, inverted bounds, estimates outside bounds,
noncanonical encodings, unordered PTS, count mismatches and trailing bytes.
An empty array encodes as four zero bytes and supplies no usable evidence.

Recompute the key on any header change. Invalidate dependent calibrations on revision change and publish only complete
verified tracks. Missing landmarks disable only their dependent calculations.

Boxes plus framing and validity evidence enable relative motion only.
Metric depth requires a tracked landmark and calibrated scale. Camera range
also needs the ray. Derived mic range requires mouth geometry. Independently
measured mic range remains usable without video.

### 2.2 Face-area modulation

For the same face and stable projected pose under a pinhole approximation,
projected width and height each scale inversely with axial depth. Let
`A = Width * Height` and `F = fx * fy` with focal lengths in normalized
display coordinates after crop. Use `a = A / F`. With verified constant
framing the common F cancels, so raw A suffices for ratios. Reject uncorrected
lens distortion outside the qualified region.

1. Work in source time. Reject outliers and smooth log area within each valid
   run using the frozen time window and support rules. Use the median smoothed
   log area in a reviewed anchor interval, otherwise the first qualified
   window of the complete bounded run. Store its bounds. Never re-anchor on seek.
2. Compute `r(t) = sqrt(aAnchor / a(t))` from the filtered areas.
   `log2(r)` drives relative modulation. Positive means receding. A quarter
   of the corrected area implies twice the estimated axial depth. Relative
   mode has no absolute near/far label or metres.
3. With a measured axial anchor for that landmark, `Z(t) = ZAnchor * r(t)`.
   Alternatively use a calibrated landmark of known physical width W,
   pose-corrected projected width w and `Z = fx * W / w`. A detector box
   alone cannot supply W. Never assume an average face size.
4. With undistorted landmark coordinates and calibrated principal point,
   `P = Z * ((x-cx)/fx, (y-cy)/fy, 1)`. Report camera range as `norm(P)`.
   Keep axial depth distinct at the edge of frame. Propagate anchor, pose,
   box, lens and timing uncertainty through the calculation using bounded
   input intervals. Reject invalid denominators and suppress results whose
   uncertainty exceeds the qualified limit. Retain a valid relative result
   if only metric scale is missing.

### 2.3 Microphone and recorded perspective

Accept a reviewed microphone measurement over its stated validity interval
or compute `norm(Pmouth(t) - Pmic(t))` in a shared metric frame. Require
a mouth landmark or calibrated landmark-to-mouth offset, synchronized
capsule pose, active channel routing and bounded uncertainty. A rigid camera
mic requires a measured camera-to-capsule transform. A boom needs its own
trajectory. A worn mic may use a reviewed constant range. Split on routing
changes. Mixed or unknown microphones, missing transforms and conflicting
measurements yield unknown mic range. Camera depth alone cannot fill it.

A separately qualified 3B estimator may infer apparent perspective from
clean isolated reference speech and a calibrated room response. Reject
overlap, music, separation residue, uncontrolled gain changes and unsupported
rooms. Level alone is insufficient. Keep direct-to-reverberant evidence in
the perceptual result only. ADR, compression and editorial mixing can make
the recorded perspective differ from physical geometry.

## 3. Selection and rendering

Persist project mode `Off | MatchSource | FollowCamera | Manual`. Off bypasses
all new reads and processing. In enabled modes a reviewed speaker and interval
override wins, including explicit bypass. Reject overlapping overrides for the
same speaker. Never infer an assignment from adjacency.

| Mode | Ordered choice for each supported interval |
| --- | --- |
| MatchSource | Qualified recorded perspective, then verified mic range with an approved mic and room mapping, otherwise bypass |
| FollowCamera | Calibrated camera range with an approved range mapping, otherwise qualified relative axial motion around the anchor, otherwise bypass |
| Manual | Reviewed near, neutral, far or authored perspective curve, otherwise bypass |

Resolve one driver at a time. Disagreement between recorded and geometric
perspective is visible in the receipt. Never average them. Unknown identity
or timing disables automatic control. Off-screen speech may retain independent
mic or recorded evidence. An override needs a verified target and mapping.
Record unknown separately from a measured neutral value.

### 3.1 Driver and table contract

| Driver | Input x and interpolation coordinate |
| --- | --- |
| Recorded | 3B calibrated apparent distance score in [-1,1], increasing with distance |
| Mic, Camera | Positive finite straight-line metres, converted to log2(metres / 1 metre) before interpolation |
| Relative | Finite log2(r) in octaves of axial depth |
| Manual | Finite [-1,1] keyframes. Near = -1, neutral = 0, far = 1 |

Interpolate linearly in x between supported samples. Hold reviewed constants
only inside their intervals. A recorded score requires a versioned mapping
from validated 3B evidence. Never substitute raw reverb ratios for scores.

PerspectiveTableV1 is an ordered tuple of version, driver, room profile
digest (null for direct-only), channel configuration, mapping digest,
qualification report digest, safety policy digest and ordered entries
(x, directDeltaDb, sendDeltaDb), all entry values finite Float64. Hash
canonical V2 bytes with the schema name prefix. Require an exact approved
tuple match. Reject duplicate or descending x, fewer than two entries,
missing required endpoints, or a missing (0,0,0) for Manual and Relative.
Manual and Recorded require first and last x exactly -1 and +1. For Mic,
Camera and Relative the approved safety policy stores an ordered finite
Float64 pair (MinX, MaxX) per driver and profile in the interpolation
coordinate above. Relative requires MinX < 0 < MaxX. Mic and Camera limits
are already log2 metres. Compare first and last x exactly to these stored
values after zero normalization. Never recompute them from rounded display
metres. Reject an absent pair or mismatch before enabling that combination.
Freeze pairs through Phase 0 and include them in the safety policy digest.
Clamp outside the table and linearly interpolate each delta in x. Reject
out-of-policy values, increasing direct gain or increasing direct minus send
in wet profiles. Direct-only requires zero send delta and no active return.
Absolute direct gain cannot exceed baseline. Consequently neutral-anchored
tables may plateau on the near side. Wet send may rise only within the
qualified 3A cap. Never enable a send from silence.

### 3.2 Time, uncertainty and prepared envelopes

Use [Phase 2B mapping and guards](acoustic-matching-phase-2b1.md).
Partition complete valid runs from their first source PTS into consecutive
half-open blocks of at most MaxRunTicks in the source timebase. Each block
is an independent run for anchor selection and filtering. Reset at cuts,
gaps, driver or binding changes and block edges. A reviewed anchor must
belong to that block. Otherwise use the first supported window when no
anchor was requested. Never move an anchor to the preview edge.

For v1 cap a block at 60 source seconds (MaxRunTicks is 60 divided by
seconds per tick, rounded down). MaxClosureBytes is 256 MiB of resident
perspective working data including decoded samples, indices and envelopes.
These are proposed resource budgets subject to profiling. Version changes
invalidate reuse. The versioned policy freezes window radius,
outlier residual limit, minimum support, uncertainty limits, knot step in
mix frames, guard, ramp and minimum interior frames, and positive per-channel
slew in dB/second through Phase 0. Require positive resource bounds before
activation. Include whole blocks even for distant anchors. If the transitive
closure exceeds MaxClosureBytes, stream complete blocks with bounded storage
and bypass preview caching. Check the complete dependency set before playback.
If bounded streaming cannot fit, report PerspectiveResourceLimit visibly.

- Preview fails the entire request before playback. Discard staged samples,
  insert no cache entry and leave earlier successful previews intact.
- Export v1 fails the job. Discard temporary output, preserve the prior
  export and publish no success receipt or reusable result. Explain that
  the user can explicitly switch perspective Off and start a new export.
  No automatic bypass, shortened evidence or partial file is permitted.

Use centered time windows clipped to the run. Reject log-area outliers
against the window median, then take the median of retained samples. Use
the lower middle order statistic for even counts throughout. Carry closed
intervals with outward rounding. For a median take the same rank of lower
and upper endpoints separately, including for the anchor. If uncertainty
can change an outlier decision or anchor eligibility, invalidate that window.
Use interval arithmetic for transforms and ratios (positive numerator lower
over denominator upper through numerator upper over denominator lower).
Apply monotone functions to endpoints, include zero for squared intervals
crossing zero, and bound table outputs over endpoints and every enclosed
breakpoint. Include time uncertainty by taking the hull over all feasible
sample times and knots. Reject ambiguous support or bounds over policy
before rendering. Measure empirical containment against synchronized truth
for every estimate and gain interval alongside abstention by fixture class.

After measured fit, take the latest possible start and earliest possible
end, inset both by the guard and round inward to mix frames. Bypass unmapped
or inverted support. Place knots at both bounds, every mapped sample,
manual keyframe, table crossing, ramp edge and fixed step from run start.
Use nearest frame with ties to even for internal knots. Evaluate coincident
knots once at that frame using the continuous source curve. Keep a terminal
zero knot at the exclusive end. Interpolate target dB linearly between knots.

The final manual keyframe is the left-hand limit at the exclusive source
end. Map it through the measured fit using the left segment, retaining
fractional frame precision. It shapes the last interpolation segment and
never becomes a rendered sample. For mapped end E, earliest plausible
end Emin and guard G in frames, the terminal zero is at B = floor(Emin - G).
Evaluate the authored curve at each retained knot frame through the inverse
measured map before table lookup and easing. Never move the limiting value
to B or B - 1. Discard internal knots rounding outside the open guarded
interval. Boundary zero wins all collisions. With E = Emin = 12.75 and
G = 0, B is 12 and frame 11 is the last eligible frame. An exact end of
12 has the same B but a different interpolation denominator. If fit trims
the curve, intersect its support with measured audio without stretching the
last keyframe to the trim point. Bypass unsupported mapping segments.

For each delta multiply by the smaller of unity and the two distances to
the edges divided by ramp length. Use positive linear ramps entirely inside
support. Bypass if two ramps plus minimum interior cannot fit. At knots
compute the largest absolute adjacent slope for each delta in dB/second.
Scale both delta sequences by one common factor, the minimum of unity and
each configured slew divided by its nonzero peak slope. Interpolate the
result linearly in dB per frame. Store immutable (absolute Int64 frame,
Float64 direct dB, Float64 send dB) knots and the factor per run. Evaluate
the same envelope across measured EQ children, referencing the run and
clipped frame range from each child. Never restart smoothing, change donor
support or split an EQ decision at a perspective knot.

### 3.3 Gain and monitoring

EQ dry retains unity EQ. Independently authorized perspective may still
apply. Unsupported channels bypass perspective. Full perspective bypass
reproduces the base mix including any existing room return.

1. Fit, apply one selected EQ path and its compensation, then existing clip
   gain. Tap this mono signal for both branches. Apply direct delta before
   pan and send delta to baseline room excitation before convolution.
2. Preserve room tails and existing pan. Duck beds from planned dry regions
   independently of these gains. Sum speech, returns, beds and timeline media
   in floating point. Keep project duration and timing unchanged.
3. Check direct and room ceilings before summing. Reject a violating run
   as PerspectiveHeadroomExceeded and regenerate both branches at baseline
   over the full run including tails. Preserve existing baseline failures.
   Apply existing output normalization once at its declared scope, then
   check the final true peak. Fail unsafe output before encoding. No new
   limiter, sample clipping or independent span loudness correction.
4. For matched audition render both variants over identical frames before
   normalization. Compute linear RMS across all channels and frames.
   Multiply each by min(RMS_base,RMS_candidate) / its own RMS. If either
   is silent use unity for both. Apply a common attenuation if needed to
   meet the monitoring peak ceiling. Keep these playback gains downstream
   of cached pre-normalization PCM and outside export settings, receipts and cache identity.

## 4. Preparation, identity and receipts

Extend the [shared preparation workflow](acoustic-matching-phases-0-2a.md).
Application loads immutable published inputs once, Domain resolves evidence
and Media evaluates the prepared envelopes. FollowCamera requests visual
evidence even when pan and pooling are disabled. Preserve mandatory pan
failures. Optional missing evidence bypasses with a reason. Transient read
failures require retry and prevent reuse. Cancellation publishes no partial
plan. Preview never waits for a new calibration or estimator job.

### 4.1 Entry points and outcomes

Reconcile active dependencies before PlanMixAsync or resume assessment.
Use the [alignment lifecycle](acoustic-matching-phase-2b1.md) for direct
and pipeline calls. Snapshot published inputs. Queue or join eligible
landmark and recorded analysis by header key or 3B artifact key. Human
review, calibration and manual import are never awaited or auto-created.

| LoadState | Warning suffix and behavior |
| --- | --- |
| NotRequested | No row or warning |
| Loaded | Verified current input, no warning |
| Pending | Pending, temporary bypass of dependent driver |
| Unavailable | Unavailable, absent import or unsupported producer |
| Stale | Stale, superseded dependency or binding |
| SourceMismatch | SourceMismatch, reject foreign evidence |
| Invalid | Invalid, malformed, corrupt or failed validation |
| RetryableFailure | RetryableFailure, transient provider or storage error |

Warning code is the concatenation of Perspective, exact kind and suffix.
Report per candidate and choose remaining eligible drivers in priority
order. If none qualify, bypass. Mandatory shared visual failures retain
their original fatal policy. Terminal optional rejections may be reused
only with complete identity including a verified absence or rejected blob
digest. Pending and transient states force RetryRequired, skip cache reads
and writes and prevent export reuse even when a fallback succeeds.

Preview returns immediately with available evidence and nonblocking warnings.
Export shows cancellable progress and awaits one shared attempt per missing
eligible key before planning. Never export pending results. A transient
outcome permits degraded export with warning and mandatory retry next time.
Cancellation detaches immediately, cancels unowned jobs and returns no
render or receipt. Publish only for current keys, invalidate generation
and resume together, then recheck generation before lookup and commit.

### 4.2 Versioned identity

Off uses existing formats and reads no perspective inputs. Enabled projects
require a project reader capability PerspectiveV1 checked before opening for
render or writing. Persist enabled state only in a project version that old
readers already reject. PerspectiveV1 alone cannot protect against a
reader that ignores unknown fields. Gate every enabled release, including
early Manual, on archived pre-capability readers across supported project
open, import, autosave, save-as, migration and export paths. Exercise both
active and all-bypass enabled fixtures. Require rejection before opening or
rewriting, no downgraded copy and unchanged project and artifact hashes.
Record build IDs, fixture hashes and outcomes. Any untested supported path
or successful legacy open blocks release. Off-only legacy fixtures must
still open normally. Switching Off never silently down-versions a project
that retains perspective data.
New readers preserve schemas 1–3 with absent perspective, never infer
measurements and reject unsupported future enabled versions. Every mode
change invalidates preparation and resume even when all runs bypass.

Use the shared canonical V2 encoder, nullable tags and ordering primitives.
For enabled plans encode the V2 root in declaration order with format set
to 3 and updated pipeline version, followed by exactly these fields in order.
Use length-prefixed UTF-8 strings, lowercase SHA-256 hex strings for digests,
Int64 source frames and canonical arrays. Question marks denote nullable
fields. IDs use the canonical text of their owning records.

```text
Mode string, ResolverVersion string, PolicyDigest digest,
ProfileRegistryDigest digest, PerspectiveInputs Row[]
Row = (PlannedSpanId digest, SpeakerId string?, SourceStartFrame Int64?,
       SourceEndFrame Int64?, Kind string, CandidateKey digest,
       RevisionId string?, DecisionId string?, LoadState string,
       ContentDigest digest?, DependencyDigest digest)
```

Kind is one of Visual, Landmark, Calibration, Routing, Mic, Recorded,
Override or Table. For enabled modes with no pooled EQ use the same Phase 2B.1 parent and
measured child identity rules for timing alone. This never activates pooling.
Use exact enum names. Include every active candidate
before quality rejection, including missing attempts. For each parent and
kind use the producer lookup key for CandidateKey or hash the V2 tuple
(kind, parent ID, speaker, paired bounds, decision ID) for imports.
DependencyDigest hashes the ordered V2 tuple of nullable source hash,
visual revision, geometry digest, clock mapping digest, producer key,
block bounds (paired nullable Int64 source PTS), and sorted referenced
payload digests. Use explicit absence for missing inputs. Unknown required
hashes yield Incomplete. PolicyDigest covers all temporal, safety, resource
and uncertainty rules. ProfileRegistryDigest binds the active registry
version and selection rules. Table rows bind individual candidate bytes.
Sort rows lexicographically in field order, ordinal strings, numeric frames,
nulls last, retaining duplicates. Include source candidates even if predicted
output is unknown. Exclude measured fit, selected driver, observed anchors,
rejection decisions from DSP, gain knots and monitoring results.

Use PreviewMixCacheKey field order with ProjectionVersion 2 and projected
format 3 inputs. Namespace by format and projection. Keep global fields,
project PerspectiveInputs by surviving parents and their complete block,
filter, anchor, headroom and tail dependencies. Add PreviewNodeV1 edges
with collection and role PerspectiveInputs using the shared typed rules.
Preserve FullOutput closure. Never read projection 1 entries in this mode.

### 4.3 Receipt schema 4

Extend schema 3 with mode, format 3 digest, ordered candidate rows and their
warning codes, run envelopes and child references. For every measured child
record speaker ID, override decision ID if any, planned parent and child IDs,
output bounds, nullable source bounds, requested mode, actual driver or
Bypass, evidence IDs, anchor interval, mic ID, uncertainty, status and reason.
Retain separate records for simultaneous speakers. Include physical estimates
with nullable lower, central and upper values in their declared units, x,
table digest, applied ramps and safety fallback. Keep raw observations out.

For each speaker use the union of measured voiced frames in the requested
scope including bypass as denominator. Divide voiced frames selected per
driver (including bypass) and independently voiced frames with a valid
estimate per physical quantity by that denominator. Physical estimates
may overlap. Aggregate by summing speaker counts before division. With
zero voiced support report undefined fractions and ZeroVoicedSupport.

## 5. Qualification before release

Freeze numerical thresholds through the Phase 0 measurement process before
held-out evaluation. Version the gates for support, pose, uncertainty, smoothing,
slew, transition length, maximum gain and send changes, intelligibility,
distance error, coverage and false motion. No enabled default follows from
passing one gate.

- Capture synchronized landmark and capsule ground truth independently.
  Report axial, camera range and mic range errors separately, interval coverage,
  abstentions and relative motion direction by lens, pose, speaker and mic type.
- Verify quarter-area motion, constant-depth zoom with matching focal change,
  unknown crop, off-axis movement, head turns, occlusion, cuts, sparse tracks,
  moving booms, worn mics, off-screen speech, ADR and conflicting evidence.
  Require no fabricated metres and no unsupported modulation.
- Compare baseline, manual, recorded, mic and camera modes blind on held-out
  scenes. Score intended depth, dialogue clarity, pumping and continuity.
  Include a camera push-in with unchanged production audio.
- Verify pan and EQ decisions remain identical, bypass is sample-identical,
  and preview matches full-render slices under the shared normalization and
  tolerance rules. Exercise tail-only seeks, stale calibration, cancellation,
  restart, missing hashes and edits outside the preview that move its anchor.
  Promote each driver independently. Keep unqualified drivers unavailable.
- Exercise competing imports, rollback, simultaneous speaker overrides,
  same-speaker conflicts, invalid tables, uncertainty bounds, missing landmarks,
  closure overflow, slew across EQ splits, monitoring isolation, old-reader
  rejection and Off versus enabled bypass cache separation.
