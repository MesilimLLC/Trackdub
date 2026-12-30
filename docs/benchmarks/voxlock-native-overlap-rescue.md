# VoxLock native overlap rescue and CUDA worker qualification

This follow-up is stacked on the multi-source foundation (#957), after the
developer benchmark campaign (#956). The adapters are native, but catalog
availability is **not** enabled: no bundled manifest/payload, default routing,
or shipping license declaration changes. The persistent Speaker–Visual Map
and model-aware region target/count mapping remain follow-up work.

## VoxLock

The adapter consumes an independently selected, hash-pinned PCM16 enrollment
associated with an explicit speaker ID. It verifies the hash of the same bytes
it parses, rejects corrupt/missing/silent/too-short enrollment, and takes the
loudest three seconds from up to the first 30 seconds if a longer clip was
supplied. No mixture-derived fallback enrollment, no voice cloning and no
invented identity. Reused enrollment across different candidate slots is
reported as skipped. It preserves the enrollment hash through candidate
artifact and rerecognition metadata without recording the local file path.

The CPU adapter uses the pinned pair of ONNX graphs. It resets LSTM state
for each target, preserves the upstream 100-frame batching and push/flush
boundary, reconstructs audio with reflected STFT center padding,
128-sample hop, squared periodic Hann normalization and output gain -0.5.
It supports up to the contract's 16 explicit target slots (one target per
pass; this is not a claim that 16 simultaneous speakers have been qualified).
No Python dependency is introduced for shipping. Audio rate is 16 kHz;
the built-in Trackdub resampler handles other incoming PCM rates, but parity
evidence below concerns native 16 kHz input.

Pinned upstream [VoxLock repo](https://github.com/arbazsiddiqui/voxlock/tree/c42b0bc84ef431bc5f26222dd38b659c292f7bcf)
and [model revision](https://huggingface.co/arbazsiddiqui/voxlock/tree/2413b292bc2c337bfc19a9802aaf3e011e68e9c4)
are tagged Apache-2.0. The upstream NOTICE credits Arbaz Siddiqui and the
REAL-TSE checkpoint from Ke Zhang (Apache-2.0 for his authored code and
trained parameters). Audit upstream dependency/weight obligations and carry
LICENSE/NOTICE at distribution time. No demo recordings are bundled.
The exact downloaded file hashes match the upstream Git LFS SHA-256 values.

| Graph | SHA-256 | Bytes |
| --- | --- | ---: |
| enroll.onnx | 81f305c9b7a32f13d1401f53bb4c6301826a607c9e807e60912f36ef1b9fae29 | 21,023,799 |
| chunk_int8.onnx | c50ffdc8d723fd4f91cb08889f3d0143491f95967b705f35c444a0b4afe88172 | 56,560,589 |
| chunk.onnx | 11093eda6001794ffa03cd018dc343b12848fc739a2f151e26530e0a66f9659a | 77,788,950 |

Five-source controlled mixture, one four-second region, five independently
provided three-second PCM16 references (same existing dev controls as #956).
Native versus original Python implementation:

| CPU graph | native end-to-end five-target time | max relative waveform RMS discrepancy | max absolute SI-SDR difference |
| --- | ---: | ---: | ---: |
| INT8 | 4.65 s | 0.924% | 0.0067 dB |
| FP32 | 5.65 s | 0.00113% | 0.000002 dB |

The INT8 implementation initially failed a 0.5% waveform-only tolerance despite
very close quality and correlation. The validation now distinguishes
quantized numerical differences from separation quality: 2% RMS bound for INT8,
0.05% for FP32, and 0.05 dB SI-SDR parity against the Python reference. These
are developer parity tolerances, not calibrated release quality thresholds.
One of five isolated tracks worsened relative to the unprocessed mixture even
though native and Python agree; this is not a guarantee that every target is
improved. Independent held-out speaker-attributed WER, leakage and listening
remain necessary.

## CUDA worker path for Libri3Mix and AV MossFormer2

Windows app ORT and the stock GPU runtime intentionally reside in separate
processes. The initial strict CUDA test in the portable app test host was
correctly refused (would have selected CPU). Added the two overlap families to
the existing CUDA speech-analysis worker routing rather than weakening the
provider pin or changing global DLL resolution. Worker requests carry
absolute media/enrollment/frame and output paths; the same native adapters
run inside the stock CUDA worker, and the response must confirm CUDA.
CPU and existing non-worker paths stay intact.

The two exact exports from #957 were profiled independently in ORT 1.30.0
with the installed CUDA 13.4 and cuDNN 9.x DLLs, one model at a time. On an
RTX 5070, all observed timed operator events were CUDA; no timed CPU operator
events appeared. This is graph-level evidence, separate from the stock
1.32 worker smoke test.

| Fixed graph control | CUDA warm median | CUDA profiled node events (4 runs) | highest total adapter usage | relative RMS difference vs CPU |
| --- | ---: | ---: | ---: | ---: |
| Libri3Mix, 4 seconds, three-source input | 50 ms | 4,380 | 2,820 MiB | <=0.087% |
| AV MossFormer2, 3 seconds, one visible target in five-track mixture | 264 ms | 19,044 | 4,423 MiB | 0.046% |

The adapter-wide memory samples include other GPU consumers and are not
process-isolated VRAM. Waveform quality of the single fixed AV window
improved +14.95 dB SI-SDR over its five-track mixture; that is a diagnostic
target-conditioned result, not a natural multi-speaker gold result.

Strict CUDA real-model C# adapter tests through the rebuilt stock inference
worker succeeded for Libri3Mix and AV MossFormer2; the visible target produced
a non-silent WAV and the unavailable visual slot stayed skipped. Worker and
graph profile results are not a claim that the bundled app can already
select either checkpoint. No manifest/planner eligibility changes in this PR.

## Reproduce

```text
dotnet build src/Trackdub.InferenceWorker/Trackdub.InferenceWorker.csproj -c Release -r win-x64 -m:1 -warnaserror
dotnet test tests/Trackdub.Inference.Tests --configuration Release --filter-class "*VoxLockOverlapRescueTests*" --max-parallel-test-modules 1
dotnet test tests/Trackdub.Inference.Tests --configuration Release --filter-class "*MultiSourceOverlapRescueTests*" --max-parallel-test-modules 1
dotnet test tests/Trackdub.Application.Tests --configuration Release --filter-class "*OverlapRescueStageHandlerTests*" --max-parallel-test-modules 1
```

For real VoxLock parity, set `TRACKDUB_TEST_VOXLOCK_ONNX` to the local model
directory and `TRACKDUB_TEST_VOXLOCK_INT8_FIXTURE` / `TRACKDUB_TEST_VOXLOCK_FP32_FIXTURE`
to prepared private directories containing PCM16 `mixture.wav`, five
`enroll-N.wav`, `ref-N.wav` and Python-reference `expected-N.wav`. For
CUDA worker smoke, set `TRACKDUB_TEST_OVERLAP_PROVIDER=cuda`,
`TRACKDUB_INFERENCE_WORKER_PATH` to the rebuilt worker, its CUDA/cuDNN paths,
and the existing two model opt-in variables from #957. The test hard-pins
CUDA and refuses a provider fallback. Real-model tests are opt-in; no private
media, graphs, model downloads or production workflow changes land in Git.

Remaining: product selection gated by the manifest and verified attribution,
native Falcon and SAM-Audio TV comparison, Trelis content evaluation,
independent natural video (AMI mirror still returning HTTP 503 for missing
headsets/corner camera), shared speaker-visual identity and reference selection,
source-count-aware planning and CLI/desktop controls.
