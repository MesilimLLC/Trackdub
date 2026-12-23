# Handoff: remaining TensorRT RTX and CUDA model smoke testing

Written 2026-12-23. Repository `MesilimLLC/Trackdub`. It includes the former Chatterbox optimization-shape handoff. This file is not committed.

## Where things stand

- [#826](https://github.com/MesilimLLC/Trackdub/pull/826) (`31d06b16`): Chatterbox profiles and the audits. Open.
- [#827](https://github.com/MesilimLLC/Trackdub/pull/827) (`72139dcd`): pins the plugin route and moves SepFormer and CosyVoice behind DirectML. Open. It changes no `src` file that #826 changes.
- Every hardware result below comes from a diagnostic build at `60d24d7d`, Windows, one RTX 5070 (12 GB). That build has neither PR. Nothing here ran on Linux.
- No model or variant is qualified for production by these runs.

TensorRT RTX, 45 catalog targets: **15 passed, 30 did not.** This merges the [placement sweep](../audits/windows-provider-smoke-placement-2026-12-22.md), the [follow-up for downloaded models](../audits/windows-provider-smoke-missing-models-2026-12-22.md) and the [retests](../audits/windows-provider-smoke-fixes-2026-12-23.md).

CUDA: only Kokoro has a recorded pass.

## What counts as a pass

The sweep's passes are weaker than this. For each model:

1. Production-sized input, not the generic smoke's dynamic dimensions of 1.
2. Default allocator, which is what production uses.
3. ORT profile node events on the intended provider for every hot graph.
4. Output compared with CPU.
5. A cold run (no EP-context or runtime cache) and a warm run.
6. For memory correctness, Compute Sanitizer memcheck with 0 errors **and** recorded GPU execution.

## Work, in order

### 1. Rebuild the diagnostic harness

The strict provider check is in the normal CLI, but per-graph events need the diagnostic patch.

- The current patch is uncommitted in `D:\Dev\td-win-ep-placement-60d24d7d`. It adds `TRACKDUB_AUDIT_ORT_TRACE` (profiles; also makes `providers trt-rtx smoke` cover all 45) and `TRACKDUB_AUDIT_SYNC_ALLOCATOR`.
- The committed [placement patch](../audits/evidence/windows-provider-smoke-placement-2026-12-22/diagnostic-only.patch) and [Chatterbox prototype patch](../audits/evidence/windows-provider-smoke-fixes-2026-12-23/diagnostic-prototype.patch) are older and lack the allocator override. Save the worktree diff before removing the worktree.
- Rebase it onto a base with #826, #827 and current `main`. #827 also edits `OnnxExecutionProviderSmokeTester.cs`, which the patch changes.
- The cold/warm runner is [run-placement-audit.py](../audits/evidence/windows-provider-smoke-missing-models-2026-12-22/run-placement-audit.py). It hardlinks models into an isolated tree. Its paths are hard-coded.

### 2. Finish the routes the planner sends to TensorRT RTX

These passed, and the planner can pick TensorRT RTX for them by default, so they matter most.

| Model | What the pass covered | Still needed |
|---|---|---|
| Whisper ONNX (tiny, base, small, medium, large-v3) | one-token decoder input | real 30 s audio, multi-token decode including the cache branch. Only large-v3 has a memcheck run. One large-v3 cold start ran out of CUDA memory and did not reproduce |
| Parakeet TDT | encoder and decoder-joint ran | real speech and a transcript check; `nemo128.onnx` had no node event |
| MADLAD `trt-fp16` | both graphs ran | real sentences and output check. Earlier controlled runs returned `STAGE_FAILED` although the smoke passed (see [validity audit](../audits/windows-provider-smoke-validity-2026-12-22.md)) |
| Sortformer diarization | one graph event | real audio and speaker output |
| Spleeter (used when SAM-Audio is not) | `vocals.onnx` only | the accompaniment graph and separation output |

The audits record no memcheck run for any of these except Whisper large-v3.

### 3. Passed, but not sent to TensorRT RTX by default

| Model | What the pass covered | Why it is not routed, and what is still needed |
|---|---|---|
| Qwen3-TTS 0.6B Base and CustomVoice | `talker_prefill.onnx` only | planner excludes it until multi-graph init is clean. Decode, code predictor and vocoder are untested |
| Nemotron ASR | encoder and decoder-joint ran | out of auto-planning because of empty transcripts. Needs speech longer than one streaming block, carried caches and a nonempty transcript |
| DeepFilterNet3 | `enc.onnx`, one frame | runs on CPU unless a provider is pinned. On TensorRT the app keeps both decoders on CPU by design. Needs longer audio and output comparison for the encoder |

### 4. CUDA

This is the largest gap. The CUDA smoke catalog has 48 targets.

- **Passed:** Kokoro, with 1,895 CUDA and 182 CPU node events. A `cuda` label does not mean every op ran on CUDA.
- **Failed:** `--model qwen` attempted 6, passed 0, skipped 2. Text refinement and Qwen ASR 1.7B exceeded the memory budget. The others reported effective DirectML. The two skipped 1.7B TTS bundles have since been downloaded.
- **Not run:** everything else.
- On Windows, CUDA comes from the inference worker. On `origin/main` it hosts `kokoro`, `qwen-genai` and `sam-audio` only. A plain sweep of other families will mostly report DirectML. That is a routing result, not a verdict on the model.
- Qwen translation through the worker and SAM-Audio are not in the smoke catalog. Each needs its own run; SAM needs codec, all diffusion steps and a clip longer than 30 s.
- #822 changed how worker memory is reserved after the audit base. Re-check the audit's finding that host admission ignores the worker.

### 5. Other TensorRT RTX failures

Lower priority: once #827 merges, a normal dub tries none of these on TensorRT RTX first. The planner excludes Chatterbox, prefers DirectML for Qwen ASR and ranks SepFormer and CosyVoice behind DirectML. Both forced aligners build their sessions with default options, on CPU.

| Model | Failure | Next step |
|---|---|---|
| SepFormer | engine build; still falls back to DirectML with #827's 4 s input | explicit shape profile |
| CosyVoice | bundle ended on CPU; only the text encoder ran | find which graph falls back. Start with the five that wrote no EP context |
| Qwen ASR 0.6B | CPU fallback, **cause unknown**; profile warnings only | verbose ORT logs, explicit profiles |
| Wav2Vec2 alignment | engine build: the assumed shape is too short for the first convolution; the smoke fell back to DirectML. It loaded an FP16 file, so no conversion was tested | explicit shape profile with 1, 5 and 10 s of 16 kHz speech, if a GPU route is wanted. Whether warmup tries TensorRT RTX for it was not checked |
| Qwen forced aligner | `MatMulNBits` needs FP16; after conversion, UInt8 zero points are rejected | UInt8 incompatibility unresolved |
| Chatterbox multilingual and ONNX | session creation does not finish (multilingual); ONNX not retried since the batch fix | see [Chatterbox decoder](#chatterbox-decoder-on-tensorrt-rtx) |

### 6. FP16 copies

- 134 graphs: 79 converted and checked, 8 already FP16 or nonfloating, 47 failed. Most converted graphs have never run on a GPU.
- Each needs its own default-allocator memcheck. SCRFD FP16 fails it and 2D106 FP16 passes.
- 13 of the failures are Python exceptions in the converter and say nothing about the model. Details in the [FP16 audit](../audits/windows-fp16-conversion-2026-12-23.md).
- Converted Silero passes the checker but does not load in ORT. Do not promote it.

### 7. Upstream

- [NVIDIA/TensorRT-RTX-EP-ABI#19](https://github.com/NVIDIA/TensorRT-RTX-EP-ABI/issues/19) (FP16 allocation order): open with no comments on 2026-12-23.
- Not filed: with the synchronous allocator and graph capture on, the second inference fails for FP32 and FP16 (`cudaMalloc` during stream capture). It needs its own reproduction.
- The Compute Sanitizer 2026.4.0 release notes have not been checked for a known issue matching #19.

## Blocked by design: rerunning will not help

| Targets | Blocker | What would unblock |
|---|---|---|
| Whisper GenAI (tiny, base, small, medium, large-v3), Qwen2.5 1.5B, Phi-4 mini (7) | GenAI exports are barred from TensorRT RTX after host-process crashes | a TensorRT-targeted export |
| MADLAD quantized, nine OPUS-MT decoders (10) | export not qualified; session construction killed the process | a qualified export and an isolated-process retest |
| Qwen ASR 1.7B, both Qwen3-TTS 1.7B, LatentSync (4) | over the 8,957 MiB admission budget | a smaller variant or a budget decision |

The other 9 of the 30 are in section 5, plus Chatterbox turbo and Silero below.

## Do not spend time on

- **SCRFD and 2D106 routing:** both pass, but show no latency gain at one inference per call. SCRFD FP16 must not go to TensorRT RTX.
- **Chatterbox turbo decoders:** Trackdub's op scan rejects the plain, `_fp16` and `_q4f16` files (`MultiHeadAttention`). `_q4` was not scanned.
- **Silero on TensorRT:** excluded by the planner; engine build fails and the model is tiny.

## Running the smokes

```powershell
dotnet build src/Trackdub.Cli/Trackdub.Cli.csproj -c Release -f net11.0-windows10.0.19041.0 -m:1
```

```powershell
$cli = 'src/Trackdub.Cli/bin/Release/net11.0-windows10.0.19041.0/Trackdub.Cli.exe'
```

```powershell
& $cli providers trt-rtx status
```

```powershell
& $cli providers trt-rtx smoke --model parakeet-tdt
```

```powershell
& $cli providers cuda smoke --model kokoro
```

- On a clean build, `providers trt-rtx smoke` covers 37 targets. The other 8 (diarization, Qwen ASR, Phi, MADLAD quantized, Chatterbox turbo and others in `StarterPackTurboGpu`) are reachable through `Trackdub.Benchmarks --scope trt-rtx-smoke`, which is a benchmark, not the strict provider check. That command was not run for this handoff.
- The CLI uses the real model cache, so a run there is not a clean cold run.

## Pitfalls

- Use a short workspace path. Three models failed with "Serialized engine stream was empty" under a long one and passed under `D:\Temp`. The length limit is unknown.
- `--model` is a substring filter. One failing match makes the exit code 2 even if the target you wanted passed, so read each verdict.
- Zero memcheck errors with no GPU node events is not a pass.
- Compute Sanitizer failed to start programs until Windhawk was stopped.
- Memcheck destroys the CUDA context at the first error, so later errors and the failed inference are usually side effects.
- Check `TRACKDUB_TRT_RTX_EP_DIR` in the shell you use. The user-level value was `0.5.1\cu13` on 2026-12-23; older notes and open shells may still have 0.5.0, which lacks the 1.8 DLLs.
- Other sessions use this checkout and GPU. Check `git status -sb` before committing, commit by path, and do not compare timings taken while the GPU is busy.

## Evidence not in the repository

In `D:\Temp`, so a cleanup can remove it:

- `td-scrfd640`: SCRFD and 2D106 harnesses (`run.py`, `run106.py`), sanitizer controls, Nsight traces.
- `td-sanitizer-others-60d24d7d`: sanitized runs of the original graphs, `run-others.py` and the profiler lifetime patch.
- `td-fp16-conversion-60d24d7d`, `td-fp16-smokes-60d24d7d`, `td-fp16-smokes-schema-60d24d7d`: conversion logs and FP16 smoke results.

## Chatterbox decoder on TensorRT RTX

Detail for the Chatterbox row in section 5. Branch `fix/chatterbox-trt-rtx-shapes`, PR [#826](https://github.com/MesilimLLC/Trackdub/pull/826), head `31d06b16`.

### The open item

A review finding on `ChatterboxTrtProfiles` was skipped:

> TensorRT is told to optimise for 8 tokens and 8 feature frames, far shorter than real speech. These match the smoke test's input sizes rather than a dub line. Fix: measure decode time and pick an opt shape from typical utterance and reference lengths.

No decode time could be measured, because session creation for the decoder never finished. `trt_profile_opt_shapes` is still `speech_tokens:1x8,speaker_embeddings:1x192,speaker_features:1x8x80`.

**The next problem to solve is session creation, not the shape.** Until a session builds, there is nothing to time.

This does not affect normal dubs today: the planner (`StageRuntimeRequirements`) excludes the TensorRT families for `chatterbox` and `qwen3-tts`.

### What is already done on the branch

Commit `18975e33`:

- Speech-token maximum raised from 1024 to 1277 (250 prompt + 1024 generated + 3 turbo silence). **Not run on TensorRT.**
- `_q4` and `_q4f16` decoder names added to the profile.
- A test now fails if session creation stops applying the batch-size override.

### What is known

#### Which decoders can be tried

| Decoder | TensorRT-RTX |
|---|---|
| `ResembleAI/chatterbox-turbo-ONNX`: `conditional_decoder.onnx`, `_fp16`, `_q4f16` | Rejected by Trackdub's op scan (`MultiHeadAttention`; `_q4f16` also has `MatMulNBits`). No fallback on a pinned route. `_q4` was not scanned. |
| `onnx-community/chatterbox-multilingual-ONNX`: `conditional_decoder.onnx` | Passes the scan. Session creation has not finished (below). |
| `onnx-community/chatterbox-ONNX`: `conditional_decoder.onnx` | Passes the scan. Failed in the smoke sweep on an `If` rank mismatch before the batch-size fix. Not retried through session creation since. |

#### Session creation attempts on the multilingual decoder

| Attempt | Profile (opt tokens / frames, max tokens) | Outcome |
|---|---|---|
| Audit trial, cold, diagnostic prototype | 8 / 8, 1024 | Timed out at 900.454 s. No executed nodes, no cache or context files. |
| Audit trial, same workspace retry | 8 / 8, 1024 | Timed out at 240.429 s. |
| Timing probe, this branch at `321bec51` | 8 / 8, 1024 | Stopped by hand after about 19 minutes. |

Observations from those attempts:

- The audit trial's `cold/stderr.log` holds five TensorRT import warnings, spread over 13 seconds near the start. Nothing further was logged before the timeout.
- In the timing probe, the process had used 933 CPU-seconds after about 18 minutes, roughly one busy core. Its working set was 6.8 GB early on and 215 MB near the end, with 7.3 GB private memory. One sample of GPU utilization near the end read 3%.
- Only the `.epc-capture-*` staging directory existed. No `.epc` artifact was published.
- Another session was using the GPU during the probe.

Audit logs: `docs/audits/evidence/windows-provider-smoke-fixes-2026-12-23/chatterbox-profile-trial/`. Write-up: `docs/audits/windows-provider-smoke-fixes-2026-12-23.md`.

#### Real input sizes

Measured on CPU from the exported speech encoders (turbo and multilingual gave the same lengths). The encoder truncates the reference clip to 10 s.

| Reference clip | Prompt tokens | `speaker_features` |
|---|---|---|
| 3 s | 75 | 1 x 150 x 80 |
| 10 s, 20 s, 30 s | 250 | 1 x 500 x 80 |

`speech_tokens` at decode time is prompt tokens plus generated tokens (up to 1024), plus 3 for turbo.

### Suggested next steps

None of these has been tried. The likely cost is in engine build or context capture, but that is a guess from the logs above.

1. With the GPU idle, run one session build with a long time limit (hours) and verbose ONNX Runtime logging, to learn whether it ever finishes and which stage takes the time.
2. `OnnxExecutionSessionFactory` turns on EP-context capture when no current artifact exists (`EpContext/EpContextCapture.cs`). Compare a build with capture and one without.
3. Try a much smaller maximum shape (for example 350 tokens) to see whether build time depends on the shape range.
4. Try the `onnx-community/chatterbox-ONNX` decoder.
5. Once a session builds, run the timing configurations below and pick the opt shape from the results. Also confirm that a 1277-token input runs, and that 1100 tokens fails under a 1024 maximum.
6. If no session can be built, record that in the audit and keep the planner exclusion. The profile values then have no practical effect.

### Reproducing the timing probe

The probe was a temporary xUnit test and has been deleted. Put it back as `tests/Trackdub.Inference.Onnx.Tests/ZzTmpChatterboxTimingProbe.cs` and delete it again before committing.

```csharp
using System.Diagnostics;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Trackdub.Domain;

namespace Trackdub.Inference.Onnx.Tests;

public sealed class ZzTmpChatterboxTimingProbe
{
    [Fact]
    public async Task DecoderTiming()
    {
        string report = Environment.GetEnvironmentVariable("TD_PROBE_OUT")!;
        string model = Environment.GetEnvironmentVariable("TD_PROBE_MODEL")!;
        int[] config = [.. Environment.GetEnvironmentVariable("TD_PROBE_CONFIG")!.Split(',').Select(int.Parse)];
        int[] lengths = [.. Environment.GetEnvironmentVariable("TD_PROBE_LENGTHS")!.Split(',').Select(int.Parse)];
        string label = $"{Path.GetFileName(model)} opt={config[0]}/{config[1]} max={config[2]}";
        var options = new Dictionary<string, string>
        {
            ["trt_profile_opt_shapes"] = $"speech_tokens:1x{config[0]},speaker_embeddings:1x192,speaker_features:1x{config[1]}x80",
            ["trt_profile_max_shapes"] = $"speech_tokens:1x{config[2]},speaker_embeddings:1x192,speaker_features:1x1024x80",
        };
        var watch = Stopwatch.StartNew();
        using var lease = await OnnxExecutionSessionFactory.CreateSingleAsync(
            model,
            ExecutionProviderKind.TensorRTRtx,
            TestContext.Current.CancellationToken,
            new OnnxExecutionSessionFactory.SingleSessionOptions { AdditionalTrtOptions = options, AllowTrtInitFallback = false });
        File.AppendAllText(report, $"{label} provider={lease.SelectedProvider} create={watch.Elapsed.TotalSeconds:F1}s{Environment.NewLine}");

        var random = new Random(11);
        var embedding = new float[192];
        var features = new float[500 * 80];
        for (int i = 0; i < embedding.Length; i++) embedding[i] = (float)(random.NextDouble() - 0.5);
        for (int i = 0; i < features.Length; i++) features[i] = (float)(-4 + random.NextDouble());
        foreach (int length in lengths)
        {
            var tokens = new long[length];
            for (int i = 0; i < length; i++) tokens[i] = random.Next(0, 6000);
            NamedOnnxValue[] inputs =
            [
                NamedOnnxValue.CreateFromTensor("speech_tokens", new DenseTensor<long>(tokens, [1, length])),
                NamedOnnxValue.CreateFromTensor("speaker_embeddings", new DenseTensor<float>(embedding, [1, 192])),
                NamedOnnxValue.CreateFromTensor("speaker_features", new DenseTensor<float>(features, [1, 500, 80])),
            ];
            try
            {
                var times = new List<double>();
                for (int run = 0; run < 6; run++)
                {
                    watch.Restart();
                    using var results = lease.Session.Run(inputs);
                    times.Add(watch.Elapsed.TotalMilliseconds);
                }

                double first = times[0];
                times.RemoveAt(0);
                times.Sort();
                File.AppendAllText(report, $"{label} tokens={length} first={first:F0}ms median={times[2]:F0}ms min={times[0]:F0}ms{Environment.NewLine}");
            }
            catch (OnnxRuntimeException ex)
            {
                File.AppendAllText(report, $"{label} tokens={length} FAILED {ex.Message.ReplaceLineEndings(" ")}{Environment.NewLine}");
            }
        }
    }
}
```

It reads four variables: `TD_PROBE_OUT` (report file), `TD_PROBE_MODEL`, `TD_PROBE_CONFIG` (`optTokens,optFrames,maxTokens`) and `TD_PROBE_LENGTHS`.

Use a short model path. The probe used hard links under `D:\Temp`, and capture files are written next to the model, so this also keeps them out of the model cache. Deleting the links later leaves the cached originals in place.

```powershell
New-Item -ItemType Directory -Force D:\Temp\td-probe\mtl; foreach ($n in 'conditional_decoder.onnx', 'conditional_decoder.onnx_data') { New-Item -ItemType HardLink -Path "D:\Temp\td-probe\mtl\$n" -Target "D:\Trackdub\model-cache\onnx-community\chatterbox-multilingual-ONNX\onnx\$n" }
```

```powershell
$env:TRACKDUB_TRT_RTX_EP_DIR = 'D:\Trackdub\Providers\trt-rtx\0.5.1\cu13\win-x64'
```

The branch needs the TensorRT-RTX 1.8 DLLs in the 0.5.1 folder. The user-level value pointed there on 2026-12-23, but a shell opened earlier may still hold the 0.5.0 folder, so set it in the shell.

```powershell
$env:TD_PROBE_OUT = 'D:\Temp\td-probe\timing.txt'; $env:TD_PROBE_MODEL = 'D:\Temp\td-probe\mtl\conditional_decoder.onnx'; $env:TD_PROBE_CONFIG = '8,8,1024'; $env:TD_PROBE_LENGTHS = '350,600,1100,1277'
```

```powershell
dotnet test tests/Trackdub.Inference.Onnx.Tests/Trackdub.Inference.Onnx.Tests.csproj -f net11.0-windows10.0.19041.0 -- --filter-class "*ZzTmpChatterboxTimingProbe"
```

Planned configurations, in order: `8,8,1024`, `350,500,1277`, `8,8,1277`, then `8,8,1024` again as a drift check. Delete `conditional_decoder.epc.*` beside the model between configurations so each one builds afresh.
