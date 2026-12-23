# Windows provider smoke failure investigation — 2026-12-23

Follow-up to [the six downloaded-model smokes](windows-provider-smoke-missing-models-2026-12-22.md). Times below are single smoke observations, not benchmarks. Work is local on `fix/chatterbox-trt-rtx-shapes`, based on `60d24d7d746fca7c3f7586066459e4270c59cfbc`. Provider routing, export guards, admission budgets and package pins were not changed.

**The Chatterbox correction remains an unqualified candidate. These results do not establish that all smoke failures are fixed.**

## Chatterbox changes

The multilingual conditional decoder failed before inference because its squeeze-or-identity `If` branches return different ranks. Trackdub's production adapter feeds one voice at a time. A static `batch_size=1` session override folds these branches without modifying the downloaded model.

An isolated graph copy with only its input batch dimensions specialized passed the original rank error, then failed TensorRT's default one-token optimization shape with `960 != 480` at `/Mul_218`. The existing smoke already uses eight speech tokens because one token is too short for the decoder's 960-sample / 480-hop ISTFT. Session creation lacked a matching valid optimization profile.

The implementation adds:

- Batch size 1 for TensorRT-RTX conditional-decoder sessions (plain, fp16, quantized, q4 and q4f16 file names).
- Explicit profiles with speech-token min/opt/max of 2/8/1277, speaker width 192, and speaker-feature min/opt/max of 1/8/1024 frames at width 80.
- The same profiles in pooled runtime sessions, direct session creation and AOT compilation.
- Preservation of explicit caller profiles and inclusion of defaults in pooled session fingerprints.
- A batch-specialization marker in EP-context identity, preventing reuse of artifacts stamped without the override.

The profile is bounded. The speech-token maximum is the longest sequence the engine sends: 250 reference prompt tokens, 1024 generated tokens and 3 turbo silence tokens. The 250 comes from a CPU probe of the turbo and multilingual speech encoders, which truncated longer reference clips to 10 s (500 feature frames). The maximum of 1277 has not been run on TensorRT-RTX. This change does not establish complete synthesis coverage or output quality.

Trackdub's TensorRT-RTX op scan rejects the downloaded turbo decoders (`MultiHeadAttention`), so the profile cannot take effect on them.

Hardware qualification remains incomplete. The diagnostic trial used a speech-token maximum of 1024 and otherwise equivalent batch/profile values. It passed the earlier parser errors but timed out in session creation after **900.454 seconds**. It recorded no executed node events, no runtime-cache files and no EP-context files. Passing the earlier parser errors does not establish successful inference.

A retry using the same workspace also timed out after **240.429 seconds**, again with no executed nodes or complete cache artifacts. With no complete cold artifact, it cannot establish warm-cache performance. The automatic first warm attempt was interrupted to use this shorter bound; its partial logs are preserved separately.

| Trial | Result | Executed nodes | Complete cache/context files |
|---|---|---:|---:|
| Cold, 900 s bound | timeout at 900.454 s | 0 | 0 |
| Same-workspace retry, 240 s bound | timeout at 240.429 s | 0 | 0 |

## Whisper retest

Fresh isolated, unmodified ONNX Whisper large-v3:

| Phase | Result | Elapsed | Executed graph placement |
|---|---|---:|---|
| Cold | passed, exit 0 | 138.477 s | encoder and decoder each recorded one TensorRT-RTX event |
| Warm | passed, exit 0 | 31.465 s | encoder and decoder each recorded one TensorRT-RTX event, using EP contexts |

The earlier cold CUDA OOM did not reproduce in this run. No Whisper memory default was changed. This does not explain or invalidate the original OOM.

## Compute Sanitizer

Installed tool: Compute Sanitizer 2026.4.0.0 from CUDA Toolkit 13.5. The memcheck attempt returned `Target application terminated before first instrumented API call`, with no application report or graph metadata.

Initial launcher probes also failed for `dotnet --version`, `whoami.exe`, and a `cmd.exe` command that should have written a diagnostic marker; the marker was not created. Those attempts produced no successful sanitizer verdict.

### Retry with Windhawk stopped

On the subsequent retry, Windhawk's service was observed `Stopped` with PID 0. A native CUDA allocation/free probe ran successfully under memcheck with exit 0 and `ERROR SUMMARY: 0 errors`. The sanitizer and Trackdub processes were inspected during the model run; neither had `windhawk.dll` loaded.

The cached ONNX Whisper large-v3 smoke then **passed under memcheck** in **176.698 seconds**, exit **0**, with **0 reported errors**. ORT 1.30.1 traces recorded one `NvTensorRTRTXExecutionProvider` event on each of the encoder and decoder, both loaded from EP contexts. This validates that the model actually executed in this cached smoke; it does not establish that the earlier cold OOM is fixed or that other models are clean.

The launcher blocker is resolved in this configuration. Windhawk injection is strongly implicated by the before/after observations; it was not deliberately re-enabled for a controlled reversal. No service or security setting was changed by the retry.

[Retry result](evidence/windows-provider-smoke-fixes-2026-12-23/sanitizer-retry/result.json), [memcheck log](evidence/windows-provider-smoke-fixes-2026-12-23/sanitizer-retry/whisper-memcheck.log), [graph placement](evidence/windows-provider-smoke-fixes-2026-12-23/sanitizer-retry/placement.json), and [native probe log](evidence/windows-provider-smoke-fixes-2026-12-23/sanitizer-retry/native-probe-memcheck.log).

The tagged NVIDIA CUDA app had no tools available in this session's tool inventory; diagnostics were run locally.

## Checks and evidence

- Windows CLI Release build: zero warnings, zero errors.
- New Chatterbox checks: the same 11 passed on each target (`net11.0` and the Windows target).
- Existing Windows EP-context artifact-stamp checks: 14 passed.
- Existing Windows EP-context profile checks: 22 passed.
- Total: 58 passing executions of 47 distinct checks. Only the 11 Chatterbox checks are new.
- These checks do not cover hardware execution. The Chatterbox hardware trials used the diagnostic prototype, not a build of this branch.

The counts and source patch above describe the original run. After review added the two file names, the larger speech-token maximum and a test for the batch-size wiring, the Chatterbox class has 15 checks, which passed on both targets.

[Source patch](evidence/windows-provider-smoke-fixes-2026-12-23/source-fix.patch), [check summary](evidence/windows-provider-smoke-fixes-2026-12-23/checks.json), [diagnostic prototype patch](evidence/windows-provider-smoke-fixes-2026-12-23/diagnostic-prototype.patch), and [prototype binary hashes](evidence/windows-provider-smoke-fixes-2026-12-23/prototype-binaries.json).

Whisper raw results and ORT profiles are under `evidence/windows-provider-smoke-fixes-2026-12-23/whisper-retest/`, sanitizer logs under `evidence/windows-provider-smoke-fixes-2026-12-23/sanitizer-attempt/`, and Chatterbox logs/results under `evidence/windows-provider-smoke-fixes-2026-12-23/chatterbox-profile-trial/`.

The Chatterbox hardware trial uses diagnostic instrumentation in `D:\Dev\td-win-ep-placement-60d24d7d`, with equivalent static batch and profile values. Raw trial files are under `D:\Temp\td-chatterbox-profile-60d24d7d`; the preceding batch-only experiment is under `D:\Temp\td-chatterbox-batch1-60d24d7d`.

Phi and GenAI Whisper still require qualified TensorRT-targeted exports. Both Qwen 1.7B models still exceed the existing admission budget. Their earlier rejection results remain applicable.
