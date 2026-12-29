# LatentSync temporal bring-up (development, not enabled)

The existing LatentSync 1.6 catalog artifact is a legacy single-frame scaffold. The
release gate must stay closed until a versioned temporal graph, genuine face-aligned
repair, runtime admission and visual/time-quality validation are proven. A model
download, session construction or one U-Net call is not lip repair.

## Verified legacy failure

A static inspection of locally cached `unet.onnx` and `unet_int8.onnx` found the public
sample tensor is four-dimensional, `[batch,4,64,64]`. The FP32 graph concatenates a
constant zero tensor to the sample and inserts a singleton temporal axis before the
conditioned U-Net. Thus it supplies neither the keep mask nor masked/reference image
latents, and cannot process a sequence of frames. The Whisper export produces only
`[batch,time,384]`, not the intermediate states used by upstream conditioning.
The old VAE output is a single latent rather than separately selectable posterior moments.
These are model artifact problems, not a missing "enable" switch.

Upstream's [inference guidance](https://github.com/bytedance/LatentSync) specifies
8 GB for 1.5 (256 pixel faces) versus 18 GB for 1.6 (512 pixel faces). The former is
the initial consumer-GPU research target; the latter needs its own high-resolution,
higher-memory qualification. No license approval or default alias change follows just
from these probes.

## Corrected 1.5 development bundle

Pinned source revision: [a229c3948406bc2cf6eaf4873e662e70c6a04746](https://github.com/bytedance/LatentSync/tree/a229c3948406bc2cf6eaf4873e662e70c6a04746).
Checkpoint revision `32a20d29aead0498e3e885e90dbbe8027da1b61b` and VAE revision
`31f26fdeee1355a5c34592e401dd41e45d25a493`; the source checkpoint's SHA-256 is
`6440b49a7ccceff56cdc001f5f17605216337f5bbd66fa360139768926e23f51`.
Keep these local until redistribution, dependency licenses, parity and qualification
are separately reviewed.

| Graph | Fixed FP32 I/O contract |
|---|---|
| U-Net | sample [2,13,16,32,32]; timestep INT64 [2]; audio [32,50,384]; noise [2,4,16,32,32] |
| VAE encoder | image [1,3,256,256]; latent_mean and latent_logvar each [1,4,32,32] |
| VAE decoder | scaled latent [1,4,32,32]; RGB [1,3,256,256] |
| Whisper encoder | mel [1,80,3000]; encoder_embeddings [1,1500,5,384] |

The U-Net uses 4 noise, 1 keep-mask, 4 masked-image and 4 reference channels.
Upstream tiny Whisper exposes the positional/convolution state and all four encoder
block states before final normalization. A ten-timestamp audio context therefore
has **50** tokens, not ten. The earlier 1.5 feasibility export (10 audio tokens,
final-state-only Whisper) is superseded for qualification.

The developer exporters produce four graphs, mask and versioned model config.
`audit-latentsync-temporal-bundle.py` checks graph names, element types, fixed
shapes, config identity, and referenced external-data presence without executing
the graph. A changed conditioning schema has its own version (2).
Example:

```sh
python tools/dev/model-conversion/audit-latentsync-temporal-bundle.py /path/to/bundle   --profile 1.5 --output /path/to/new-audit.json
```

The audit deliberately never claims production qualification. Retain immutable
hashes and runtime evidence for each proposed variant. Python is development-only;
the desktop must use the managed/native runtime, not depend on Python installation.

## Managed runtime groundwork

- `LatentSyncTemporalBatch` packs the 13 channels with conditional and unconditional
  audio guidance, starts from shared per-frame noise, pads only the fixed graph tail
  and discards padded frames. A caller may supply exact initial noise for parity.
- `LatentSyncWhisperConditioning` provides state-aware audio windows and posterior
  VAE sampling; the shared Whisper extractor uses centered reflect padding,
  periodic Hann and Slaney normalization instead of the previous HTK approximation.
- DDIM uses leading spacing, offset 1, 20 steps, and the specified final alpha.
- `LatentSyncTemporalGraphRunner` validates the fixed graph metadata and calls the actual Whisper, VAE and temporal U-Net sessions; separate caller-owned sessions allow CPU helpers and GPU denoising to have independent lifetimes.
- `LatentSyncFaceAlignment` and `LatentSyncFaceComposite` implement affine crop,
  normalized masked inputs, latent mask, and inverse masked paste without changing
  pixels outside the synthesis mask before video encoding. The new raw-frame
  face detector/landmarker seams consume the same decoded frame and preserve pooling.
  Single-face continuity was measured on a private development clip; multi-speaker
  association, occlusion safety and broad anchor correspondence remain unqualified.

## Recorded validation

On RTX 5070, Windows, standalone stock ORT 1.32, an eight-GiB CUDA arena cap
is deliberate. The full 16-frame **FP32** graph exported and passed static
checking with all 711 referenced external-data files. An initial symbolic
VAE output declaration was corrected by fixed posterior reshape, re-exported
and the complete bundle then passed the static audit.

- The corrected layered Whisper and both VAE components executed on CPU with
  finite expected tensors; actual audio was used for Whisper, synthetic aligned
  input for VAE. Both managed .NET TFMs also passed the explicit opt-in probe through
  LatentSyncTemporalGraphRunner (66/66 focused tests with the bundle). This is
  component-level evidence only. Per-frame detection/landmark seam tests: 58 passed.
- U-Net SHA-256:
  `15a513d584b6795010e22b85292d812e241fa60e62dc9a63829b1eeaf6735c12`.
- CUDA session construction passed (4.7 s); a forward initially failed because
  an installed cuDNN 9 DLL directory was absent from the process search path.
  With process-local cuDNN discovery, the same graph hit the arena cap at a
  down-block convolution. This is a concrete measured admission/allocation
  blocker, not evidence that the GPU can't load the weights. Do not increase
  limits blindly. A converter-derived mixed FP16 graph was statically valid but failed
  model loading due to mismatched Cast output types. We preserved each of the 114
  original FP32 casts and inserted an explicit narrowing cast for the annotated
  FP16 output. The corrected 16-frame experimental candidate actually executed:
  session 11.20 s, one temporal forward 2.07 s, finite nonzero [2,4,16,32,32]
  output (RMS 0.823), 3,196 profiled CUDA node events, sampled whole-adapter
  peak 6,900 MiB, 8 GiB arena limit. The managed 20-step scheduler then completed
  all twenty steps on the same synthetic candidate: 12.86 s setup, 6.15 s denoise,
  finite [16,4,32,32] output (RMS 0.5925), 63,920 profiled CUDA node events, sampled
  whole-adapter peak 6,902 MiB. Corrected graph SHA-256:
  `55b361c84d062b5b32d73177f8416b3e1845ab92a8c15002a7130e0e6dc0e464`.
  An independently exported eight-frame FP32 variant also completed one forward:
  5.94 s setup, 1.65 s inference, finite [2,4,8,32,32] (RMS 0.8210),
  2,594 profiled CUDA node events, sampled whole-adapter peak 8,734 MiB.
  Neither synthetic result establishes visual repair, matching-seed parity or
  quality approval. Smaller groups need separate qualification.
  The developer conversion utility reproduces the exact Cast mismatch repair,
  keeps Resize/normalization precision and FP32 I/O, and writes a hash receipt.
- The broad Windows ONNX suite reproduced an unrelated VitisAi Windows ML policy
  assertion failure on the earlier baseline as well. The focused LatentSync / face
  tests pass; do not claim the entire suite is green.
- No production app preview/export, diverse video identity/sync, or high-resolution
  1.6 bundle has been qualified.

## Private tracked-clip pilot

A visually inspected frontal single-speaker development excerpt was decoded to
16 RGBA frames at 1280x720 and 25 fps (0.64 s) with its original speech. No
held-out media or private material is included in Git. The opt-in
`LatentSyncTrackedClipDevTests` exercise the actual managed face detector,
landmarker, affine preparation, Whisper, VAE encoding/decoding and compositor,
using a separate native CUDA denoising process to keep the CPU helpers out of
the CUDA memory budget.

- 16/16 detections and visible mouth masks passed. Minimum face confidence
  approximately 0.95; minimum adjacent box IoU approximately 0.93. Pose
  remained frontal; the aligned face and masked crop were visually inspected.
- CPU tracking 1.15 s; Whisper including initialization 1.53 s; 32 VAE
  encodes including initialization 56.96 s.
- Corrected 16-frame mixed FP16 graph, real face/audio conditioning: 20 steps,
  12.51 s CUDA session setup, 6.28 s denoising, finite output (RMS 0.879),
  63,920 profiled CUDA node events, whole-adapter peak 6,902 MiB within the
  eight-GiB CUDA arena cap. No CPU node events in the profiled U-Net.
- CPU decode and inverse compositing 67.29 s. Every frame contained changed
  mouth-area pixels (approximately 26,568 to 30,724 pixels per frame);
  **zero violations** among the conservatively protected pixels and zero
  changes to source alpha. A 16-frame H.264/AAC export decoded cleanly,
  with both streams exactly 0.64 s. Three sampled frames showed plausible
  mouth movement and preserved upper-face/background pixels; the synthesized
  region is somewhat soft. This is not an objective lip-sync or identity score.
- The CPU VAE was the bottleneck. A separate matched-input/seed FP32 CUDA
  encode/decode probe completed 32 encodes in 1.23 s and 16 decodes in 0.68 s
  (setup 0.79 s and 0.25 s); encoder reference/masked latent MAE 0.000677 /
  0.000476, max decoded composited channel difference 1 of 255. Sampled
  whole-adapter peak 1,808 MiB; no CPU node events in either VAE profile.
- Integrated native CUDA encode, 20-step temporal denoise, and decode using
  independently disposed session lifetimes: 1.12 + 5.35 + 0.65 s = 7.13 s
  processing (including CPU crop/paste), plus 12.38 s session setup. Whole-adapter
  sampled peak 6,902 MiB (four-GiB VAE and eight-GiB U-Net arena limits).
  Profiles contained 6,240 / 63,920 / 4,080 CUDA node events respectively.
  The integrated denoised latent MAE versus the CPU-helper pilot was 0.000673;
  largest RGB channel difference after paste was 1 of 255. A separate
  raw-pixel verifier found zero protected-pixel and alpha violations;
  the resulting H.264/AAC clip decoded cleanly. This supports staged native
  GPU helpers rather than keeping four simultaneous GPU sessions, but it is
  still a single short fixture, not upstream FP32 parity or app qualification.

The new single-face detection mode rejects disjoint confident detections;
the temporal continuity guard rejects invalid landmarks, discontinuous boxes,
out-of-envelope pose and a mouth outside the mask. These are conservative
gates, not active-speaker recognition or robust occlusion detection; the
release gate stays closed for that reason and for packaging/quality review.
Strict single-face preparation was rerun; all four prepared tensor files and
the transform file were SHA-256-identical to the first pilot.

To reproduce the split pilot, use authorized development input, model bundle
and companion MediaPipe models only. Set `TRACKDUB_LATENTSYNC_DEV_PHASE=prepare`,
`TRACKDUB_LATENTSYNC_DEV_CLIP` (16 1280x720 RGBA frames in
`source-rgba.bin`, full original mono 16 kHz `speech-16k.wav`, 256x256
byte `keep-mask.bin`), `TRACKDUB_LATENTSYNC_DEV_PREPARED` (new output),
`TRACKDUB_LATENTSYNC_DEV_BUNDLE`, `TRACKDUB_LATENTSYNC_DEV_DETECTOR` and
`TRACKDUB_LATENTSYNC_DEV_LANDMARKS` to local paths. Run the opt-in
`Prepare_private_single_face_clip` test on one TFM. The external CUDA
development probe consumes the four prepared FP32 arrays and writes
`denoised.bin` as frame-major [16,4,32,32]. Set
`TRACKDUB_LATENTSYNC_DEV_PHASE=compose`,
`TRACKDUB_LATENTSYNC_DEV_DENOISED` and
`TRACKDUB_LATENTSYNC_DEV_COMPOSED` (new output); run
`Compose_private_single_face_clip` on one TFM. The generated
`repaired-rgba.bin` and JSON observations are local evidence only. No
runtime gates or model governance records are altered by either test.
## Multi-group proof and gated desktop integration

The actual managed temporal turn runner and `LatentSyncVideoTurnPipeline`, built
against the stock inference-worker ORT 1.32 assembly, now processed 65 real
frames (2.60 s; groups 16/16/16/16/1) in five groups with strict CUDA CPU-fallback
disabled. The VAE encoder, U-Net and VAE decoder sessions were sequential and
disposed before opening the next phase. CPU face tracking and whole layered
Whisper took 1.23 s and 1.28 s. CUDA phases processed in 2.85 + 23.83 + 2.48 s,
plus 9.88 s total setup. Sampled adapter peak 6,930 MiB. Profiles recorded
25,350 VAE encode, 319,600 U-Net and 16,575 VAE decode CUDA node events, no CPU
node events within those phases. Both H.264/AAC streams decoded with exactly
65 video frames and 2.6 s duration. Protected-pixel and alpha violations: zero.

A same-source/model/seed counterfactual offset the driving speech by 480 ms.
Every one of the 65 synthesized frames changed, mean modified-region channel
difference 5.05/255, protected pixels unchanged in both runs. Local SyncNet
diagnostics used the upstream pinned auxiliary network
(SHA-256 `961e8696f888fce4f3f3a6c3d5b3267cf5b343100b238e79b2659bff2c605442`),
MediaPipe/BlazeFace boxes and the upstream crop and distance math. The common
source-derived boxes were used for all three variants. This differs from the
upstream S3FD/JPEG detection/preparation and is not a production rubric score.

| Development comparison | Offset (frames at 25 fps) | Confidence | Zero-offset distance (lower is better) |
|---|---:|---:|---:|
| Original source / original audio | -1 | 6.75 | 7.27 |
| Repaired / original audio | 0 | 7.62 | 4.70 |
| Repaired / deliberately shifted audio | +12 | 7.72 | 14.10 |
| Shifted repair / shifted audio | 0 | 7.03 | 5.31 |
| Shifted repair / original audio | -12 | 6.52 | 12.48 |

A separate translated-audio pilot on a crowded, real multi-person development
scene was rejected on frame 1, before CUDA allocation or staging any repaired
pixels. The source frame visibly contains multiple people; choosing the largest
face would risk modifying the wrong speaker. Explicit speaker-to-face
association (or a user-approved face anchor and validated tracking) is still
required for this class of clip. This is intentional safe failure, not a
successful cross-language quality result.

The deliberate offset was recovered in both directions, which is evidence of
audio-dependent timing rather than a static lower-face repaint. Neither a
single same-language fixture nor this diagnostic establishes general identity,
multi-person, occlusion, cross-language or production quality.

The desktop adapter no longer executes the obsolete single-frame diffusion
code. Its gated route explicitly requests a verified CUDA temporal variant,
extracts at 25 fps, stages input and dubbed audio in a unique directory, sends
one scoped request to a dedicated stock-ORT worker, and assembles only a fully
successful, frame-count-matched result. The dedicated worker refuses other
inference requests, checks one unambiguous NVIDIA adapter and available budget,
the approved catalog variant, every declared file hash and model config, and
serially admits 4 GiB VAE / 8 GiB U-Net arenas with strict CUDA placement.
The actual worker executable handshook as ORT 1.32 CUDA, rejected a wrong
request type, and skipped an unqualified repair without creating output.
A staged multi-group development run used the same stock worker assembly,
not a production app preview/export request.

The package candidate is assembled privately from individually hashed ONNX
graphs, one external U-Net weights file, pinned model-config.json, mask.png,
and keep-mask.bin. The latter is exactly the 256x256 grayscale byte mask
used in the real pilot; exporter emits it and the static auditor has
`--require-runtime-mask`. No package or media is uploaded. The future manifest
entry must be `ByteDance/LatentSync-1.5@temporal16-cuda-fp16`, with all files
pinned and commercial/redistribution review recorded. Published 1.6 legacy
artifacts remain disabled for this engine. The pinned
[1.5 model card](https://huggingface.co/ByteDance/LatentSync-1.5/tree/32a20d29aead0498e3e885e90dbbe8027da1b61b)
identifies OpenRAIL++, the pinned [VAE card](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493)
identifies MIT, and [Whisper](https://github.com/openai/whisper) identifies MIT
for code and weights. These are source-license evidence, not a new commercial
approval or waiver of use restrictions. The full redistribution/notice and
model governance review remains required.

For a repeatable Windows development proof, build the stock inference worker
and run `tools/dev/model-conversion/latentsync-pilot/Run.ps1` with
`-WorkerDirectory` (built native worker output), `-Bundle` (local temporal16
candidate), `-Clip` (directory containing sequential 1280x720 RGBA files under
`frames`, 25 fps starting at 1 s, full mono 16k speech-16k.wav and 256x256
keep-mask.bin), `-Detector`, `-Landmarks` (pinned MediaPipe ONNX files), and
`-Output` (new local evidence directory). Use `-ShiftFrames 12` for the
counterfactual. The script builds an isolated diagnostic host against the
actual worker assembly and bounds runtime and sampled whole-adapter memory.
It never calls the production worker RPC or changes the rollout gate.
## Gates before making it selectable in Trackdub Desktop

1. Obtain finite, nonzero outputs from the corrected graph on the target native
   provider within the measured admission budget. Record per-operator execution,
   whole-adapter and process memory separately. If using FP16, check against
   matching-seed FP32; do not infer parity from graph loading.
2. Wire a version/variant-resolved manifest and the genuine 16-frame (or separately
   qualified smaller group) runner. Reject legacy graph contracts and incompatible
   devices before any session allocation; retain explicit source-preserving skips.
3. Track the speaking face per decoded frame, detect identity swaps, occlusions,
   cuts and non-frontal poses; skip the unsafe span. Align to the same transform,
   keep the complement of the synthesis mask pixel-identical, handle exact frame
   rate/tail trimming and no patched-clip publication on failure/cancellation.
4. Measure matching-input/seed parity against upstream, document the MediaPipe
   replacement for non-commercial InsightFace weights, and separately evaluate
   frontal, motion and cross-language clips with objective SyncNet and face-mask
   checks. Reuse independently approved dev fixtures; no holdout leakage.
5. Only after artifact and license records, provider/quality evidence and app
   integration pass: publish the pinned bundle privately/approved mirror, add
   accurate device/variant eligibility, and enable the gated Desktop acquisition,
   preview and export path. Never ship while HasValidatedRepairPipeline is false.

Existing app behavior is intentionally unchanged: Maxine may run if separately
available, while LatentSync remains unavailable and preserves original footage.

### Manual targets on crowded development footage

The caller may supply an explicit normalized target region and SHA-256 of the
first decoded RGBA frame, bound to that specific speaker turn. The workflow
and dedicated worker carry the anchor; an engine unable to honor it skips,
rather than choosing the primary face. The anchored path requires a unique
weighted-NMS candidate with sufficient overlap and confidence, per-frame
continuity, scene/pose/landmark checks, and no detected alternate-face
intersection with any potentially changed mask pixel. The default single-face
guard is unchanged. A manually selected box is not automatic speaker
attribution, a general occlusion detector, or proof against every identity
swap. UI selection and qualification are still required.

On a real crowded cross-language development shot, a 65-frame span was refused
at the first frame; a second 65-frame span was refused after 18 accepted
frames. Neither published partial output. A separately defined 16-frame
(0.64 s) sub-window in the second span succeeded using the actual staged CUDA
runner and tone-matched English dubbed speech only. The run checked 686,895
pixel instances across detected non-target face boxes (overlapping checks can
count a pixel more than once): zero changed. Source alpha and all fully
protected mask pixels were unchanged, and the 16-frame H.264/AAC output
decoded with matching 0.64 s stream durations. Peak sampled whole-adapter
memory was 6,930 MiB. The three CUDA stages took 1.16 / 5.42 / 0.70 s after
session setup. A short, noncanonical SyncNet diagnostic (11 windows, valid
overlap +/-4 frames) against dubbed English speech reported source zero-offset
distance 15.02 and repaired 7.81; best offset moved from +3 frames to zero.
This is evidence for the short separately selected repair, not for the
failed longer turn, general speaker tracking, or production readiness. Use
the developer harness's optional `-Anchor 'x,y,width,height'` in first-frame
pixels after inspecting the target; it records the frame hash and candidates.

### Frame-bound selection for desktop or SDK

`ILipSynthesisFaceTargetDiscovery` is registered in composition and accessible
from the scoped SDK session services. It obtains exactly one first-frame RGBA
image using the same FFmpeg seek, 25 fps filter, pixel format, and full
requested turn window as synthesis, but caps output to one frame. It validates
the installed detector against its approved manifest SHA-256, returns an
in-memory source preview and normalized candidate boxes, and attaches a
selectable anchor only when a candidate meets the same first-frame
confidence, ambiguity, and bounds checks as repair. Low-confidence or
partially cropped faces are shown without an anchor. Callers must present
this preview to a user and apply only the explicitly selected candidate's
anchor to the corresponding turn through
`LipSynthesisRunRequest.ApprovedFaceAnchors`. The service does not select
a speaker, enable synthesis, or call a cloud service. The exact first-frame
hash is checked again during repair.

A private real FFmpeg probe read the actual 1920x1080 source: first-frame
discovery and independent full-window 25 fps extraction returned identical
RGBA SHA-256 for both 38- and 37-frame windows. Five faces were detected;
four were selectable, one below the confidence gate. An independently
inspected, explicitly selected center face from that preview was passed
unchanged to the native staged development runner. The 38-frame full-size
window failed the pose guard at its last frame and produced no patch.
A separately defined 37-frame window passed through the same strict guards
and the actual staged CUDA runner (16+16+5), preserving every checked
non-target face pixel and source alpha. The corresponding resized 38-frame
private development window also passed, but this is not evidence that the
larger intended speaker turn can be safely patched. Do not relax the pose
or continuity guards or silently publish partial turns.

The private diagnostic harness accepts an explicitly selected anchor JSON
via `-ApprovedAnchorFile` with `-FrameWidth` and `-FrameHeight` (default
1280x720), or a developer pixel rectangle via `-Anchor`, not both. The
hash-bound anchor is validated against the actual decoded first frame before
any repair. It remains a developer-only harness, not a production bypass.

A separate per-frame crop diagnostic showed that a previously rejected
transition was actual visible motion: full-frame detection and a higher
relative-resolution ROI agreed (IoU .95) but both failed adjacent continuity
(.626/.64). Merely increasing detector crop resolution is not a reliable
fix. The original strict guard remains. A longer independently selected
38-frame window at 1280x720 passed (16+16+6); 2,068,611 detected other-face
pixel checks and all protected pixels/alpha remained unchanged. The 37-frame
native-size window extended that to 4,456,758 other-face pixel checks,
zero changes. Peak sampled whole-adapter memory was 6,930 MiB for each.
Provisional native-size SyncNet (32 valid windows, +/-10 frames) against
tone-matched English dubbed speech: zero-offset distance 14.64 to 7.63,
best offset +2 frames to zero. These are narrow tests on selected development
windows, not quality qualification across whole turns or automatic
speaker-to-face attribution.

Two additional natural, single-speaker development controls (source speech
driving the original language, not a translated dub) passed 65 frames
each at native 1920x1080 landscape and 720x1288 portrait. Both produced
16+16+16+16+1 groups, all strict CUDA phases, 2.60 s fully decoded streams,
and no changes to protected pixels or source alpha. Peak whole-adapter
memory 6,930/6,939 MiB. Provisional 60-window SyncNet zero-offset distance
improved 13.98 to 5.62 (best offset -2 to 0 frames) and 9.82 to 7.37
(-1 to 0 frames). The closer portrait visibly softens mouth/teeth details;
the 256-pixel repair profile is not a substitute for higher-resolution
quality qualification. The crowd test remains manually targeted;
unanchored multiple-face repair remains prohibited.

The exact eight-file, 2.574 GB private qualification bundle is described
in [the development candidate descriptor](latentsync-1-5-qualification-candidate.json).
The resolver must see both the qualified graph filename and individually
pinned external U-Net data, mask and config, and every other required
artifact before running. Presence of the external data on disk without
its manifest declaration is rejected. This descriptor is not a deployed
catalog entry, does not assert commercial approval, and has no download
URL. Publisher metadata identifies OpenRAIL++ for 1.5 but the pinned model
tree does not include an exact standalone license text. Resolve the
specific terms and notice/use restrictions before distribution.
