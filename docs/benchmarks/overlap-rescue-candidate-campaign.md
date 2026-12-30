# Multi-speaker overlap rescue: developer qualification campaign

Status: experimental, not a production inference route. All candidate models remain
outside the bundled manifest and default routing until their exact artifacts, license
obligations, runtime compatibility, and quality gates are validated. This campaign does
not change the two-output overlap rescue contract, release packaging, or model downloads
in the application.

## Shared controls

Use a private, authorized corpus. Do not commit source video, transcripts, model weights,
face crops, enrollment samples, or separated audio. Run this in an isolated developer
environment; Python is not an end-user dependency.

- Prepare 16 kHz mono source tracks with non-overlapping enrollment (3 seconds) and
  evaluation (4 seconds) spans from verified original recordings. Input SHA-256 is
  required. Record source groups explicitly and keep all derivatives of a source in the
  same split. The initial private dev-only set had 16 unique source combinations
  (5 two-track, 5 three-track, 5 four-track, 1 five-track). Four repeat orderings of the
  five-track mixture in the first run are excluded from aggregate statistics.
- These are **synthetic mixtures of existing recordings**, not clean, independently
  adjudicated speaker stems. Some original recordings may contain ambient audio;
  source-track count is not independently validated speaker count. Do not use this
  pilot to establish production quality thresholds.
- Use synchronized 25-fps source videos, with a separate original media hash and a
  verified mouth crop artifact. The synthesized multi-panel video is a controlled
  proxy for a real camera view. If tracking fails, only the still-visible target can
  be evaluated; never substitute fabricated crops or count missing targets as success.
- The target-conditioned methods use identified, independent enrollment or mouth
  tracks. Blind source separation uses a best-permutation assignment for scoring,
  not a production speaker identity. Count mismatch is reported separately.
- Report target coverage, SI-SDR improvement over the mixture, per-target worst case,
  inference time/RTF, actual provider and (for CUDA) PyTorch peak allocated/reserved
  memory. Generative models can reconstruct phase differently: also assess content
  and leakage with speaker-attributed WER, listening and timing before choosing them.
  Torch allocation telemetry is not total adapter or process VRAM.

## Run

Developer dependencies are separately pinned per environment (NumPy/SciPy/ONNX Runtime,
PyTorch, OpenCV/MediaPipe, and model-specific Python packages). The scripts require
local weight files and pinned reference-source checkouts rather than automatically
fetching remote code. Check each repository and its dependencies/weight notices before
running. Example:

```text
python scripts/benchmark-kit/overlap-rescue-campaign.py prepare --spec ../trackdub-overlap-private/private-sources.json --output ../trackdub-overlap-private/fixtures
python scripts/benchmark-kit/overlap-rescue-campaign.py run --model sepformer --fixtures ../trackdub-overlap-private/fixtures --weights ../trackdub-overlap-private/sepformer.onnx --output ../trackdub-overlap-private/baseline
python scripts/benchmark-kit/overlap-rescue-campaign.py run --model voxlock-int8 --fixtures ../trackdub-overlap-private/fixtures --weights ../trackdub-overlap-private/voxlock-weights --voxlock-source ../trackdub-overlap-private/voxlock-source --output ../trackdub-overlap-private/voxlock-run
python scripts/benchmark-kit/prepare-overlap-video-controls.py --fixture-dir ../trackdub-overlap-private/fixtures --source-videos ../trackdub-overlap-private/private-videos.json --face-model ../trackdub-overlap-private/face_landmarker.task --output ../trackdub-overlap-private/video
python scripts/benchmark-kit/overlap-rescue-torch-reference.py --model libri3 --fixtures ../trackdub-overlap-private/fixtures --weights ../trackdub-overlap-private/libri3-weights --device cuda --output ../trackdub-overlap-private/libri3-run
python scripts/benchmark-kit/overlap-rescue-torch-reference.py --model falcon --fixtures ../trackdub-overlap-private/fixtures --weights ../trackdub-overlap-private/falcon-weights --source ../trackdub-overlap-private/Falcon --video-dir ../trackdub-overlap-private/video --device cuda --output ../trackdub-overlap-private/falcon-run
python scripts/benchmark-kit/overlap-rescue-torch-reference.py --model mossformer --fixtures ../trackdub-overlap-private/fixtures --weights ../trackdub-overlap-private/mossformer-weights --source ../trackdub-overlap-private/ClearerVoice-Studio --video-dir ../trackdub-overlap-private/video --device cuda --output ../trackdub-overlap-private/mossformer-run
python scripts/benchmark-kit/overlap-rescue-torch-reference.py --model trelis --fixtures ../trackdub-overlap-private/fixtures --weights ../trackdub-overlap-private/trelis-weights --source ../trackdub-overlap-private/trelis-space --device cuda --output ../trackdub-overlap-private/trelis-run
python scripts/benchmark-kit/tests/test_overlap_rescue_campaign.py
```

The source spec is an array of objects with `fixtureId`, `sourceGroupId`, `language`,
`path`, `sha256`, `enrollSeconds`, and `startSeconds`. Video spec is an ordered array
with matching `fixtureId`, original video `path` and original video `sha256`.
Output paths must be new. Keep them outside Git. The Trelis directory must also contain
the pinned diarizer and encoder feature extractor directories (`diarizer/` and
`encoder-preprocessor/`). The Trelis reference is the published pure soft-STNO path,
not the hosted service or a claim about its self-enrollment implementation.

**Execution gate:** the historical pilot below predates the completed candidate governance review.
The reference loaders now fail closed before loading VoxLock, Libri3Mix, Falcon,
AV MossFormer2, or Trelis artifacts until a separate reviewed change adds manifest
coverage and commercial-use verification for the exact reference weights and dependencies.
Their command examples above are historical recipes, not currently runnable model routes.
Fixture preparation and scoring remain available. Only the existing commercially
verified SepFormer reference may execute, after checking its exact manifest-pinned SHA-256.
There is no command-line override or inference fallback around this gate.
## Exact candidate identities

| Candidate | Upstream artifact or code revision | License metadata / gate |
| --- | --- | --- |
| Current SepFormer | existing manifest-pinned WHAMR16k ONNX | existing 2-output route only |
| VoxLock INT8/FP32 | model `arbazsiddiqui/voxlock@2413b292bc2c337bfc19a9802aaf3e011e68e9c4`, code `c42b0bc84ef431bc5f26222dd38b659c292f7bcf` | Apache-2.0 tag, audit upstream WeSpeaker/REAL-TSE weights |
| SepFormer Libri3Mix | `speechbrain/sepformer-libri3mix@1f2d824e2333aec9e60d0030fb144885c1afc426` | Apache-2.0 tag, 8 kHz fixed 3 outputs |
| Falcon | `JusperLee/Falcon@e50af93425c65dfabf15a7f6ea62991c5b632838`, code `398f92215b13476e5a11c9dd583dd6f8b32483b5` | Apache-2.0 tag, review inherited weight terms |
| AV MossFormer2 | `alibabasglab/AV_MossFormer2_TSE_16K@f168d2502161cf7ef5d55872d5f01f89e88e4c2e`, code `6b3774dc79c46ae8bed2a4fa5f706f0ac8c75c61` | Apache-2.0 tag, review dependencies and exact model; shared mouth crop is diagnostic, not upstream preprocessing parity |
| Trelis | `Trelis/speaker-separation-1@17683298bff2f67672887b16bb7b8ef80afa9630`, Space code `46feb06cda4992f692f14d22f5a9c393c3ff7237` | Apache-2.0 model tag, audit dependencies, exact diarizer metadata openmdw-1.1 |
| SAM-Audio TV | existing manifest-pinned Trackdub small-TV variant | existing stage; targeted overlap comparison pending |
| MultiDecoderDPRNN | `JunzheJosephZhu/MultiDecoderDPRNN@cc9bb5b89e258919fa7893add25113e5552d849e`, fine-tune `Namadgi/MultiDecoderDPRNN-finetuned@679e897ad3221b7b14598ce29fe874155cb6a5cc` | upstream CC-BY-SA version discrepancy vs MIT-tagged derivative; hold production integration pending review |

## Initial RTX 5070 / CPU diagnostic

Mean SI-SDR improvement, dB; number of source tracks. CPU and CUDA times are
not a matched provider comparison. For Falcon and MossFormer the figures represent
only targets with valid visual coverage, not all speakers. Across the 16 unique
mixtures, both models measured 30 of 50 targets (6/10 two-track, 9/15 three-track,
12/20 four-track, 3/5 five-track). The five-track fixture is one unique combination.

| Candidate | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: |
| Current SepFormer CPU | -0.52 | unsupported | unsupported | unsupported |
| Libri3Mix CUDA | unsupported | +10.43 | unsupported | unsupported |
| VoxLock INT8 CPU | +6.91 | +3.47 | +2.93 | +2.60 |
| VoxLock FP32 CPU | +6.90 | +3.47 | +2.93 | +2.61 |
| Falcon CUDA (visible targets only) | +6.21 | +5.25 | +4.84 | +4.51 |
| AV MossFormer2 CUDA (visible targets only) | +17.25 | +14.47 | +12.86 | +10.32 |
| Trelis CUDA (strict aligned waveform; count mismatches omitted) | -27.48 | -26.60 | -26.54 | -23.89 |

Trelis emitted outputs for all nominal track counts but undercounted twice and had
poor sample-aligned SI-SDR. A bounded lag correlation diagnostic also showed low
correlation. This does not establish its perceptual or transcription performance.
Do not promote or disqualify solely by that metric.

Next: acquire AMI synchronized room video and close microphones, verify exact speaker
identities and overlap windows using official annotations, add multilingual independent
speaker groups, and test no-overlap/same-voice/occlusion/offscreen/false-count controls.
The official AMI download endpoint returned repeated 503 responses for several files;
no natural multi-speaker quality claim is made. Measure ASR error and identity leakage,
and repeat on the pinned holdout only after tuning is frozen.

## Product integration sequence

1. Generalize the existing two-output `OverlapRescueRequest`, candidate
   artifact publication and downstream retranscription into a variable-length
   source collection. Maintain existing 2-source compatibility and preserve
   source identity separately from output order; never infer identity from an
   arbitrary separator channel. Add tests for count mismatch, partial coverage,
   cancellation and atomic publication.
2. Implement manifest-driven adapters by conditioning capability: blind fixed count,
   blind variable count, enrolled audio target and visible track target. Export
   Libri3Mix to ONNX with explicit 8-kHz sample-rate and three-output validation.
   VoxLock INT8 is a strong CPU candidate; port its enrollment and streaming state
   through native ONNX with CPU reference parity. Avoid Python as a shipping runtime.
3. Use the persistent Speaker–Visual Map for reusable verified mouth frames and
   enrollment. AV MossFormer2 is the strongest visible-target candidate in this
   provisional pilot; compare its runtime/export with lightweight Falcon and the
   existing SAM-Audio TV model. No visual extraction on ambiguous/offscreen tracks.
4. Route by validated stage capability, hardware admission, legal readiness and
   quality; benchmark and publish evidence independently. No default routing,
   release availability, model mirror distribution or production go/no-go is implied
   by this developer spike.
## Acceptance benchmark for published overlap rescue

Run this benchmark after executing the Trackdub workflow on a fixed, locally authorized suite. Use the same case manifest and thresholds across revisions. The scorer reads WAVs and recorded workflow decisions. It runs without weights, downloads, or provider changes.

```sh
python scripts/benchmark-kit/overlap-rescue-campaign.py accept \
  --spec suite.json --run run.json --output acceptance.json
```

Use Python 3.12 with the campaign's existing NumPy and SciPy dependencies. Keep the manifests, media, and resulting reports local. Each audio field below is an object with `path` relative to its manifest (or an absolute local path) and `sha256` containing the lowercase hex digest of the WAV bytes. Exports for quality scoring must be sample-aligned mono 16 kHz PCM16 or float32 WAVs.

| File | Required fields |
| --- | --- |
| Suite | `schemaVersion` set to 1, `thresholds`, and `cases` |
| Every suite case | Unique `id`, `kind` (`confirmed`, `absent`, or `ambiguous`), and `original` |
| Confirmed suite case | `samples`, `target`, nonempty `competitors` array, and `background` |
| Run | `schemaVersion` set to 1, `suiteSha256` of the suite file, `scope` (`workflow` or `candidate-only`), and `cases` |
| Every run case | Matching `id` and workflow `decision` (`published`, `review`, `preserved`, `failed`, or `not-run`) |
| Delivered audio | `delivered` for each case with workflow output, plus `targetStem` for each published confirmed rescue |
| Candidate-only evidence | `decision` of `candidate`, `failed`, or `not-run`. Supply `targetStem` for a confirmed candidate. |

Build the suite with independently aligned references. Include confirmed targets, off-screen or absent targets, and ambiguous selections caused by cuts or occlusion. Include non-silent background in the confirmed cases. Export the target stem at the gain and alignment it has in the published mix. For negative cases, capture the original and delivered WAV at the same pipeline boundary before any format conversion. Record decisions and artifact paths from the workflow's actual output. Keep the source revision, exact model hashes, provider, and invocation with the run records.

Set `minTargetGainDb`, `minTargetMarginDb`, and `minBackgroundSdrDb` in the suite thresholds before comparing runs. Provisional control values are 3, 6, and 15 dB. Confirmed rescues must improve target SI-SDR over the original, lead the strongest competing speaker by the specified margin, and retain the original background at its reference gain after subtracting the target stem. Absent and ambiguous cases must record review or preservation and keep the original bytes. A published rescue fails those cases even if the audio sounds clean.

The report includes the suite and run hashes and a result for every expected case. Exit 0 requires a workflow pass across all three case kinds. Exit 1 accompanies failed or unverified evidence. Missing cases are unverified. A `candidate-only` run can score a confirmed stem and always leaves workflow acceptance unverified unless it fails a criterion. The positive and negative controls establish results for their own fixtures. Release qualification requires representative footage, reviewed references and a separately approved model inventory.
