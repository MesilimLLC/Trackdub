# Lip alignment and repair status

The canonical stage names are `lip-sync` for forced alignment and phoneme
stretching, and `lip-synthesis` for video repair. The desktop calls the latter
**Repair lips**; the pipeline CLI flag is `--repair-lips`.

## Headless selection

Full `run pipeline` calls omit both lip stages unless opted in. `--lip-sync`
selects alignment after TTS. `--repair-lips` selects the mix-producing Export,
then video repair, then a final Export when repair succeeds or partially
succeeds. Both flags select both lip stages. `--only` names stages directly and
cannot be combined with either flag. A flag is rejected if `--from-stage`
starts after its stage. `--only lip-synthesis` requires a pre-existing dubbed
mix and reports `LipSynthesisNoDubbedMix` when it is absent.

For a pipeline run, use `--model lip-synthesis:latentsync-1.6` to pin the
repair model. `run stage --stage lip-synthesis --model latentsync-1.6` takes a
bare alias. A successful standalone repair refreshes the final Export and
reports its outcome and artifact paths.

## NVIDIA Maxine LipSync engine

Video repair can run through NVIDIA Maxine AR SDK LipSync on a local install.
When it is configured, the stage prefers it and falls back to LatentSync
otherwise. Pass `--model nvidia-maxine-lipsync` to pick it explicitly, or
`--model latentsync-1.6` to pick LatentSync.

Nothing NVIDIA ships is bundled in the Trackdub binaries. Install the AR SDK
from the model catalog (below), or configure a local install in the desktop
Settings, in `settings.json`, or with environment variables. Precedence is
settings, then environment variable, then the catalog-installed component
(`maxine-arsdk-lipsync` in the component store). Settings changes apply on the
next run without a restart.

| Setting | Variable | Value |
| --- | --- | --- |
| `MaxineLipSyncArSdkRoot` | `TRACKDUB_MAXINE_ARSDK_ROOT` | AR SDK root containing `bin/nvARPose.dll`, `bin/models/` and `features/` |
| `MaxineLipSyncHostPath` | `TRACKDUB_MAXINE_LIPSYNC_HOST` | LipSync host executable: Trackdub's persistent host built from `tools/native/maxine-lipsync-host` (recommended), or the `LipSyncApp` sample from [NVIDIA-Maxine/AR-SDK-Samples](https://github.com/NVIDIA-Maxine/AR-SDK-Samples) |
| `MaxineLipSyncLanguage` | `TRACKDUB_MAXINE_LIPSYNC_LANGUAGE` | Optional: `es`, `de`, `fr` or `generic` (default) |

The AR SDK needs the `nvarlipsync`, `nvarfaceboxdetection`,
`nvarlandmarkdetection` and `nvarfaceexpressions` features and their models.
On Windows, GeForce RTX 50 cards (compute capability 120) use the sm100 model
packages, as NVIDIA's `install_feature.ps1` does. A model alias with a language
suffix, such as `nvidia-maxine-lipsync-es`, overrides the default language.

Every engine is driven by the dubbed speech alone: before running, the stage
renders the saved mix plan with the original-audio bed, extra timeline media and
timbre polish turned off, to `artifacts/lip-synthesis/driver/dubbed-speech.wav`.
If there is no mix plan, it falls back to the exported dubbed mix.

The engine runs the host out of process, because the AR SDK loads its own CUDA
and TensorRT DLLs. For each speaker turn it snaps the turn to whole video frames,
cuts the matching dubbed audio (16 kHz mono PCM), and returns a full-frame clip
of exactly the turn's frame count for the video recomposer to overlay.

The engine asks the host for its protocol handshake (`--protocol`) once per
executable. The persistent host stays running for the whole stage: FFmpeg
decodes each turn to raw frames, the host streams them through LipSync, and
FFmpeg encodes its output straight to the patched clip, with no intermediate
video files. The protocol is described in
`tools/native/maxine-lipsync-host/README.md`. If the host crashes or a turn
exceeds its timeout, that turn fails and the next turn starts a new host. Any
other executable, such as `LipSyncApp`, is started once per turn with file
arguments.

On the EN→ES test clip (RTX 5070, 704×1280 at 30 fps), the persistent host ran
the 81- and 147-frame turns in 48.7 s for the whole stage, against 55–107 s
per turn with `LipSyncApp`.

### Catalog install

The desktop app (Trackdub-gated) adds the catalog entry `nvidia/maxine-arsdk-lipsync` (aliases `nvidia-maxine-lipsync`, `maxine-lipsync`) as a manifest fragment; core's bundled catalog carries no NVIDIA package URLs, hashes or NGC references. With that entry, `trackdub models download nvidia-maxine-lipsync --accept-license` sets `MaxineLipSyncLicenseAccepted` and installs the matching libs package plus the matching models package for the host OS, CPU architecture and detected GPU compute capability (`nvidia-smi`, or `TRACKDUB_NVIDIA_SM=<sm>` to override) into the component store folder `maxine-arsdk-lipsync`. After install it runs offline. The entry is excluded from `models download --all-missing`, and the NIM container is not used.

Packages (NGC `nvarlipsync` 1.2.1.0 with the AR SDK core and the face box and landmark detection features):

| OS / arch | Libs | Model SMs |
| --- | --- | --- |
| Windows x64 | `lib_windows` | 75, 86, 89, 100 (100 also serves 120) |
| Windows ARM64 | `lib_woa` | 121 |
| Linux x64 | `lib_linux` | 75, 80, 86, 89, 90, 100, 120 |

A models package serves its own SM and any SM listed in its `compatible_sms` (NVIDIA's installer uses the Windows sm100 models for sm120, RTX 50). A GPU whose SM no package serves is refused with a "no package for this GPU" reason; there is no other fallback.

Distribution is disabled: every package carries `"distribution": "disabled"` until the per-artifact license records it contains are confirmed (see [legal](../legal/legal.md#nvidia-maxine-audio-effects-afx-studio-voice-and-ar-sdk-lipsync)); the install gate refuses it with "distribution disabled: redistribution rights not confirmed". Part URLs come from the host's `IComponentPackageAuthorizer` (the desktop app asks the Trackdub activation service for short-lived signed URLs); size and SHA-256 always come from the catalog. Downloads resume across runs and renew expired URLs.

The host executable stays user-supplied through `MaxineLipSyncHostPath`. Packaging the NGC downloads into these archives is a Trackdub-gated maintainer task.

Known limits:

- Turns shorter than 15 frames are skipped: LipSync buffers 14 frames before
  it outputs an animated one.
- `NvAR_ResetState` is not implemented for LipSync in AR SDK 1.2.0.0, so the
  persistent host still reloads the feature for every turn (about 5 s on an
  RTX 5070) to keep turns from bleeding into each other. `LipSyncApp` starts a
  process and loads its models for every turn (about 12 s). Steady-state speed
  is roughly 7–10 fps, and peak GPU use is about 2.6 GB above idle.
- The Spanish model buffers 40 frames at 30 fps (its `NumInitialFrames`)
  before its first output frame; the host flushes those at the end of each turn.
- The mouth returns to the original footage at each turn end, which can show a
  visible snap, and a turn can end on one repeated frame when the host returns a
  frame short.

## Current model boundary

The published `latentsync` alias still resolves to 1.6. The shipped ONNX
repair engine remains unavailable: its renderer still operates on individual
frames and writes over the whole frame, whereas the upstream 1.5 U-Net takes a
13-channel, five-dimensional temporal input. The guard preserves original
video and prevents an unvalidated render from being reported as repaired.
Neither a registered provider nor downloaded weights means repair succeeded.
The disabled engine's input preparation now parses RIFF chunks rather than
assuming a 44-byte WAV header, downmixes common PCM/float encodings to mono
16 kHz, computes Whisper features once per 30-second audio window, and selects
centered 10-step contexts at the 50 Hz feature rate. Longer turns are processed
as consecutive encoder windows instead of being silently truncated. These
helpers are unit-tested, but they do not enable repair.

See [the subsequent temporal bring-up](latentsync-temporal-bringup.md) for the corrected 50-token layered Whisper export, static audit, managed batch/mask groundwork, and measured CUDA memory blocker. The earlier 10-token probe below is historical, not a candidate shipping contract.

A development-only export probe lives at
`tools/dev/model-conversion/export-latentsync-1-5.py`. It exports fixed temporal
shapes and guidance branches, checks the ONNX graph, and hashes the external
data files. `export-latentsync-1-5-components.py` exports the VAE encoder,
decoder, and Whisper encoder. Source and component hashes are recorded in
`latentsync-1-5-component-export-probe.json`. The U-Net graph contract and
operator domains are recorded in `latentsync-1-5-unet16-probe.json`; its 711
external-data tensor hashes are in `latentsync-1-5-unet16-external-data.sha256.json`.

Local sources are pinned to LatentSync code
`a229c3948406bc2cf6eaf4873e662e70c6a04746`, LatentSync 1.5 weights
`32a20d29aead0498e3e885e90dbbe8027da1b61b`, and SD VAE weights
`31f26fdeee1355a5c34592e401dd41e45d25a493`. The generated U-Net uses the
upstream 256-pixel, 16-frame, 20-step, guidance-1.5 profile. The guided graph
inputs are `sample=[2,13,16,32,32]`, `timestep=[2]`, and
`encoder_hidden_states=[32,10,384]`. Its 13 sample channels concatenate four
noisy latent channels, one mask channel, four masked-image latent channels,
and four reference latent channels.

Local runtime probes on an RTX 5070 (12,227 MiB reported total VRAM):

| Probe | Result |
| --- | --- |
| VAE encoder, VAE decoder, Whisper encoder | ONNX Runtime CPU session and zero-input inference passed with outputs `[1,4,32,32]`, `[1,3,256,256]`, and `[1,1500,384]`. |
| One-frame guided U-Net `[2,13,1,32,32]` | DirectML forward pass returned finite `[2,4,1,32,32]` output. One-second `nvidia-smi` sampling peaked at 10,454 MiB total GPU use. |
| Eight-frame guided U-Net | Session loaded; inference failed at `up_blocks.0.upsamplers.0/Resize` with DirectML `80070057`. Sampled peak: 11,319 MiB. |
| Sixteen-frame guided U-Net | Session loaded; inference failed at the same `Resize` node with DirectML `80070057`. Sampled peak: 11,515 MiB. |

The one-frame result is only an operator/runtime spike; it does not prove the
temporal model runs. The 8- and 16-frame failures block the intended temporal
path on this DirectML runtime. This ONNX Runtime build exposed DirectML and CPU
providers, not CUDA. It also warned that some nodes were assigned away from the
preferred provider. Peak GPU values are sampled totals, not isolated
per-process VRAM measurements.

Two experimental graph rewrites of the failing temporal `Resize` also failed
to initialize DirectML sessions (`80070057`): static 5D scales and a manual
flatten/2D resize. Those rewrites were not retained.

The application has no supported per-process VRAM probe, so there is no
memory-based preflight gate today. The stage remains unavailable independently
of reported GPU memory. When a versioned repair path becomes viable, measured
requirements plus headroom belong in runtime planning; an actual allocation
failure should be reported as a failed turn with its original video preserved.
Existing runtime-unavailable and failed outcomes cover those cases; this work
does not add a success-like memory status.

The candidate bundle layout is `unet.onnx`, `vae_encoder.onnx`,
`vae_decoder.onnx`, `whisper_encoder.onnx`, all U-Net external-data files,
`mask.png`, and a versioned `model-config.json` with face/latent sizes, audio
context, guidance, and scheduler settings. The proposed mirror remains
`tonythethompson/latentsync-1.5-onnx`, pinned to an immutable revision after
review; no mirror or 1.5 manifest entry exists yet. The official model card
identifies the weights as `openrail++`; dependency and weights license review
is incomplete, so 1.5 is not approved for commercial default use
([model card](https://huggingface.co/ByteDance/LatentSync-1.5)).

Remaining gates are a DirectML-compatible temporal U-Net or a separately
verified runtime, version-resolved graph input checks, temporal batches,
per-frame face tracking and masked compositing, matching-seed parity, three
5–10 second clip comparisons, license review, and bundle publication. The 1.5
default alias migration waits for all gates; explicit `latentsync-1.6` pins
remain unchanged. Olive work follows a passing unoptimized clip baseline.
TensorRT remains excluded until graph import and runtime tests support it.

For optimization acceptance, record median runtime and peak VRAM across a
frontal speech, head movement, and cross-language 25 fps fixture. Require at
least 10% lower median runtime or peak VRAM, SyncNet score loss no greater
than 0.2, face-crop LPIPS increase no greater than 0.02, PSNR at least 35 dB
against matching-seed unoptimized ONNX output, and zero pre-encode pixel
difference outside the compositing mask.
