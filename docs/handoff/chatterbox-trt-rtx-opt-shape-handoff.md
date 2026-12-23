# Handoff: Chatterbox decoder optimization shape on TensorRT-RTX

Written 2026-12-23. Repository `MesilimLLC/Trackdub`, branch `fix/chatterbox-trt-rtx-shapes`, PR [#826](https://github.com/MesilimLLC/Trackdub/pull/826), head `31d06b16` when written.

## The open item

A review finding on `ChatterboxTrtProfiles` was skipped:

> TensorRT is told to optimise for 8 tokens and 8 feature frames, far shorter than real speech. These match the smoke test's input sizes rather than a dub line. Fix: measure decode time and pick an opt shape from typical utterance and reference lengths.

No decode time could be measured, because session creation for the decoder never finished. `trt_profile_opt_shapes` is still `speech_tokens:1x8,speaker_embeddings:1x192,speaker_features:1x8x80`.

**The next problem to solve is session creation, not the shape.** Until a session builds, there is nothing to time.

This does not affect normal dubs today: the planner (`StageRuntimeRequirements`) excludes the TensorRT families for `chatterbox` and `qwen3-tts`.

## What is already done on the branch

Commit `18975e33`:

- Speech-token maximum raised from 1024 to 1277 (250 prompt + 1024 generated + 3 turbo silence). **Not run on TensorRT.**
- `_q4` and `_q4f16` decoder names added to the profile.
- A test now fails if session creation stops applying the batch-size override.

## What is known

### Which decoders can be tried

| Decoder | TensorRT-RTX |
|---|---|
| `ResembleAI/chatterbox-turbo-ONNX`: `conditional_decoder.onnx`, `_fp16`, `_q4f16` | Rejected by Trackdub's op scan (`MultiHeadAttention`; `_q4f16` also has `MatMulNBits`). No fallback on a pinned route. `_q4` was not scanned. |
| `onnx-community/chatterbox-multilingual-ONNX`: `conditional_decoder.onnx` | Passes the scan. Session creation has not finished (below). |
| `onnx-community/chatterbox-ONNX`: `conditional_decoder.onnx` | Passes the scan. Failed in the smoke sweep on an `If` rank mismatch before the batch-size fix. Not retried through session creation since. |

### Session creation attempts on the multilingual decoder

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

### Real input sizes

Measured on CPU from the exported speech encoders (turbo and multilingual gave the same lengths). The encoder truncates the reference clip to 10 s.

| Reference clip | Prompt tokens | `speaker_features` |
|---|---|---|
| 3 s | 75 | 1 x 150 x 80 |
| 10 s, 20 s, 30 s | 250 | 1 x 500 x 80 |

`speech_tokens` at decode time is prompt tokens plus generated tokens (up to 1024), plus 3 for turbo.

## Suggested next steps

None of these has been tried. The likely cost is in engine build or context capture, but that is a guess from the logs above.

1. With the GPU idle, run one session build with a long time limit (hours) and verbose ONNX Runtime logging, to learn whether it ever finishes and which stage takes the time.
2. `OnnxExecutionSessionFactory` turns on EP-context capture when no current artifact exists (`EpContext/EpContextCapture.cs`). Compare a build with capture and one without.
3. Try a much smaller maximum shape (for example 350 tokens) to see whether build time depends on the shape range.
4. Try the `onnx-community/chatterbox-ONNX` decoder.
5. Once a session builds, run the timing configurations below and pick the opt shape from the results. Also confirm that a 1277-token input runs, and that 1100 tokens fails under a 1024 maximum.
6. If no session can be built, record that in the audit and keep the planner exclusion. The profile values then have no practical effect.

## Reproducing the timing probe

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

The user-level value of that variable points at the 0.5.0 folder, which lacks the TensorRT-RTX 1.8 DLLs this branch needs. Set it in the shell only.

```powershell
$env:TD_PROBE_OUT = 'D:\Temp\td-probe\timing.txt'; $env:TD_PROBE_MODEL = 'D:\Temp\td-probe\mtl\conditional_decoder.onnx'; $env:TD_PROBE_CONFIG = '8,8,1024'; $env:TD_PROBE_LENGTHS = '350,600,1100,1277'
```

```powershell
dotnet test tests/Trackdub.Inference.Onnx.Tests/Trackdub.Inference.Onnx.Tests.csproj -f net11.0-windows10.0.19041.0 -- --filter-class "*ZzTmpChatterboxTimingProbe"
```

Planned configurations, in order: `8,8,1024`, `350,500,1277`, `8,8,1277`, then `8,8,1024` again as a drift check. Delete `conditional_decoder.epc.*` beside the model between configurations so each one builds afresh.

## Working notes

- Another Claude Code session commits and pushes from the same checkout, and uses the same GPU. Check `git status -sb` before committing, and commit by path.
- This handoff file is not committed.
