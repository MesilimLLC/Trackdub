# Phase 3C — Speaker distance and acoustic perspective

**Proposed, opt-in, off by default.** This follows [room rendering](../plans/acoustic-matching-plan.md#phase-3a--render-calibrated-room-profiles).
Measurement can run in the lab before 3A. Automatic audio analysis depends on
separate 3B qualification. Manual and visual modes can ship independently.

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

Use the [pan resolver](../plans/face-tracked-pan-plan.md) once in shared
preparation. Read original normalized `VisualObservation` boxes by source PTS
only for a reviewed, current, uniquely associated visible speaker. Use the
original query window before reflow. Never use box size to choose a speaker.
Exclude overlap from automatic visual estimation in v1. Extrapolated pan,
center fallback and `MeanFaceAreaFraction` summaries supply no motion samples.

A reviewed calibration binds source hash, visual revision, shot, track,
speaker, half-open PTS interval, detector and decode recipe, image geometry,
projection model, pose validity and uncertainties. Record fixed framing
attestation or a synchronized focal length and crop transform per sample.
Validate orientation, pixel aspect and stabilization in the same coordinate
system as the boxes. Unknown framing, clipped or occluded faces, unsupported
pose, unreliable boxes or missing transforms break the run. Require reviewed
validity intervals where the detector lacks these signals. Split at edits,
camera switches, track breaks and calibration changes. Never bridge a gap.

### 2.1 Face-area modulation

For the same face and stable projected pose under a pinhole approximation,
projected width and height each scale inversely with axial depth. Let
`A = Width * Height` and `F = fx * fy` with focal lengths in normalized
display coordinates after crop. Use `a = A / F`. With verified constant
framing the common F cancels, so raw A suffices for ratios. Reject uncorrected
lens distortion outside the qualified region.

1. Work in source time. Reject outliers and smooth log area within each valid
   run using the frozen time window and support rules. Use the median smoothed
   log area in a reviewed anchor interval, otherwise the first qualified
   window of the complete run. Store its bounds. Never re-anchor on seek.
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

### 2.2 Microphone and recorded perspective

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

Use [Phase 2B mapping and guards](acoustic-matching-phase-2b1.md) for
source intervals and finalize against measured fit. Attach control knots to
measured children without splitting EQ decisions or altering donor support.
Use half-open output frames, interpolate between supported knots in log
distance, and ease to baseline inside valid support at uncertain boundaries.
Reset visual anchors at cuts. Reject runs too short for guards, ramps and
usable interior. No carry across unverified gaps or unmapped output.

Apply the selected pooled, local or dry EQ path once. After EQ compensation,
use one versioned profile table to map the driver to direct gain and room
send deltas in dB relative to the approved 3A baseline. Interpolate linearly
between table entries and clamp at endpoints. Relative unity and manual
neutral give zero deltas. Receding motion must not increase direct gain or
direct-to-reverberant ratio. Apply direct gain before pan and send gain at
room excitation. Preserve existing tails, decay, pan law, ducking, timing and
output extent. Never rescale an already ringing tail or normalize each span.
No additional spectral curve, propagation delay or second reverb in v1.

Require a qualified profile for each driver and room combination. Explicit
dry rooms stay dry and support only independently qualified direct gain.
Bypass unsupported channels and legacy convolution. EQ dry means unity EQ.
A separately authorized perspective effect is recorded independently.
Full bypass reproduces the base mix including any existing room return.

## 4. Preparation, identity and receipts

Extend the [shared preparation workflow](acoustic-matching-phases-0-2a.md).
Application loads immutable published inputs once, Domain resolves evidence
and Media evaluates the prepared envelopes. FollowCamera requests visual
evidence even when pan and pooling are disabled. Preserve mandatory pan
failures. Optional missing evidence bypasses with a reason. Transient read
failures require retry and prevent reuse. Cancellation publishes no partial
plan. Preview never waits for a new calibration or estimator job.

For enabled plans introduce fingerprint format 3, preview projection 2 and
receipt schema 4. Keep disabled plans on their existing formats. Append to the
canonical V2 fields in order using the same primitive encoding and null rules.

- Mode, resolver version, calibration policy digest, profile table digest.
- Ordered input rows keyed by planned parent ID, source start, end, evidence
  kind and content digest, nulls last. Include active candidates before
  rejection, load states, observation windows, anchor dependencies, overrides,
  routing, transforms, source hashes and model versions. Bind all curve data
  by verified content hash. Missing required hashes make reuse incomplete.
- Preview closes over complete contributing runs, anchors, smoothing windows,
  competing candidates, transitions and prior wet tails. Retain full-output
  normalization rules. Recompute membership before lookup. Invalidate preparation
  and resume together on any relevant edit or publication. Rebuild from content
  after restart. Never fingerprint measured outcomes as planned inputs.

For each measured child record parent and child IDs, output bounds, nullable
source bounds, requested mode, actual driver, evidence IDs, anchor interval,
mic ID, uncertainty, status and reason. Store ordered output knots with nullable
depth ratio, axial metres, camera range metres and mic range metres (each
estimate with lower and upper bounds), perspective value, direct and send
deltas and applied ramps. Use null for unavailable values. Keep raw face
observations out of receipts. Report coverage by voiced duration per driver
and separately for each physical estimate. Zero support gives undefined coverage.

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
