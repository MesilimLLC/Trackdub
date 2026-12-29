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
  Frame-to-frame speaker/face tracking and correct MediaPipe anchor correspondence
  still need measured validation; no release path uses these helpers yet.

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
- No full temporal clip, end-to-end provider placement, visual lip repair/identity or
  end-to-end timing result has been qualified.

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
