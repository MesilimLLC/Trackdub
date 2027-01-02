# Pin-range verification: core `e385ff23..bc336aaa`

Date: 2027-01-01. Verification only. No code was changed for this item.

## Recommendation

**Keep the range. Do not narrow it.** The range does contain one known regression, wrong-frame paused seeks from #1052, which #1067 fixed after the range. The tests run here found no other product failure, but several areas were not exercised on real hardware or models (see "Not verified").

The range is also behind us: gated PR 290 has merged, and app `main` now pins `7ed12a36`, which includes that fix.

## 1. Core CI at `bc336aaa`: pass

37 jobs succeeded and 15 were skipped. Every Build & Test leg is green.

- [CI](https://github.com/MesilimLLC/Trackdub/actions/runs/52985558722)
- [CodeQL](https://github.com/MesilimLLC/Trackdub/actions/runs/52985556325), [containers](https://github.com/MesilimLLC/Trackdub/actions/runs/52985558720), [kits](https://github.com/MesilimLLC/Trackdub/actions/runs/52985558735)

## 2. Smoke tests

This is automated-test evidence. The app was not launched.

### Core tests at `bc336aaa` (Windows x64, Release)

`dotnet test --project tests/<project>/<project>.csproj -c Release`

| Project | Passed | Skipped | Failed |
|---|---|---|---|
| Application | 1,815 | 0 | 0 |
| Composition | 1,571 | 44 | 0 |
| Inference.Onnx | 2,573 | 56 | 0 |
| Inference | 2,170 | 67 | 0 |
| Sdk | 1,296 | 38 | 0 |
| Infrastructure | 736 | 4 | 0 |
| Inference.Ggml | 149 | 5 | 0 |

The first Composition and Inference.Onnx runs had 6 and 3 failures. Those runs used scratch data and cache roots and a `models/` folder copied into the checkout. Both projects passed on a rerun without these. Application was also rerun that way after an MSBuild crash. The other projects ran only once; Inference, Infrastructure and Inference.Ggml had the local models enabled.

One of the first-run failures, `InferenceWorkerClientSeparationTests.A_worker_whose_replies_break_is_stopped_before_the_call_ends` (`garbles-on-cancel`), does not obviously depend on that setup. It then passed in the clean full run and in 10 repeated runs (4 cases each), so it is an intermittent failure seen once, with no confirmed cause. The repeats ran on their own, while the failure happened during a full-project run.

### App tests at `79f021b8` (the app commit that pins `bc336aaa`)

The app's CI never completed at this pin: all 9 runs on gated PR 286 were cancelled ([example](https://github.com/MesilimLLC/Trackdub-gated/actions/runs/52986566004)). These local runs are the only app-level evidence.

| Command | Result |
|---|---|
| `dotnet test tests/Trackdub.App.Avalonia.Tests -m:1` | 1,411 passed per target, 0 failed |
| `dotnet test tests/Trackdub.UI.Tests -m:1 -f net11.0-windows10.0.19041.0` | 1,458 passed, 22 skipped, 0 failed |

### By area

| Area | PRs | Result | What the evidence covers |
|---|---|---|---|
| SAM-Audio / GGML Vulkan | #1043, #1046, #1048 | Pass, **not verified on device** | 84 passed, 3 skipped. Module guard, device routing, plan labelling and the engine with fakes. The skipped tests are the ones needing a real GPU and the native library, including separation and the smoke test. Local GGUF hashes match the manifest (3 of 3). |
| Model-download integrity | #1041 | Pass | 105 passed, 1 skipped (opt-in large-file fingerprint). Corrupt bytes are rejected and not published (mirror fallback, all sources corrupt, sidecar hash, optional delta file). Sparse and legacy partial downloads are discarded on resume. No live download was made. |
| Diarization reuse | #1032, #1038, #1039, #1050 | **Partial** | 397 passed in 9 Application classes, with fake engines. Separately, `StageArtifactResumeEvaluatorTests` shows that a completed diarization with its artifact on disk is judged resumable and a partial one is not. No test found that runs a pipeline a second time and shows diarization being skipped. |
| Lip synthesis / Kokoro | #1036, #1037 | Pass; lip sync is unit-level only | 99 Kokoro, manifest and repository tests and 26 lip-synthesis Application tests passed (the 2 first-run failures among the 99 passed on the clean rerun). `KokoroTtsEngine_SynthesizesWithBundledModel` ran real synthesis. |

### Model pins

Manifest pins were compared with Hugging Face listing metadata, without downloading: Kokoro (34 LFS files), every SAM-Audio variant and FluidAudio (6 LFS files) match, with nothing missing. SortFormer's revision is `cache-installed`, so it cannot be compared. Local Kokoro files: 34 match, 0 differ, 1 not present.

## 3. Narrower pin (only #1052): claim confirmed

`bc336aaa` is the merge of #1052 (parents `bbdde83c` and `9a1faa98`), and it is the last first-parent commit in the range. No commit on `main` has #1052 without the other changes.

The branch head `9a1faa98` is not a usable substitute: it contains `e385ff23` but lacks `0459642d` (#1042), which the app already depended on.

First-parent history, newest first (85 commits in total):

```
bc336aaa #1052 paused seek
bbdde83c #1050 resume skip assessment
7ee98a85 #1048 SAM-Audio Vulkan policy
306832d1 #1046 GGML native coexistence
0459642d #1042 overlap face catalog
b744e547 #1040 WhisperKit language detection
a356d0af #1039 rerun speaker orphans
4ab44155 #1041 model download performance
023b4bca #1043 GGML native coexistence
af91fce3 #1038 ghost speaker placeholder
4a421f8c #1037 lip-synthesis carry-forward
91004eb1 #1032 diarization recovery
e66edecf #1036 Kokoro and FluidAudio pins
```

## Not verified

- SAM-Audio separation on Vulkan hardware. The model files are local; the missing piece is `audio-v0.9.9-lib-windows-x64-vulkan.zip` (about 34.6 MB, from the `0xShug0/audio.cpp` v0.9.9 release).
- Diarization reuse end to end, on a second pipeline run.
- Real SortFormer diarization (only 1 of its 5 files is local).
- Real lip-synthesis model output.
- Launching the app and using it.
- UI tests on the plain `net11.0` target at this commit.

Local logs are in `C:\ClaudeTemp\claude\s\116747383457\scratchpad\pin\` and are temporary.
