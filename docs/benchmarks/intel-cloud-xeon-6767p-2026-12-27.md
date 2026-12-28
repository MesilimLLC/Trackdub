# Intel Cloud Xeon 6767P exploratory CPU scaling, 2026-12-27

Exploratory ONNX Runtime CPU measurements on an Intel Developer Cloud JupyterLab playground, captured over a roughly 30 minute session. These are not controlled benchmark evidence: they did not use the portable benchmark kit or `src/Trackdub.Benchmarks`, were not checksummed or uploaded, and ran on a shared KVM guest. The raw console output was copied by hand into the session transcript; the session storage is wiped when it ends.

## Host

| Item | Value |
| --- | --- |
| CPU | Intel Xeon 6767P, 2 sockets x 64 cores, 256 threads, SMT on |
| Memory | 239 GiB total |
| Cache | L1d 4 MiB and L2 512 MiB (128 instances), L3 32 MiB per socket |
| ISA | AVX-512 (incl. FP16, BF16, VNNI), AMX (`amx_bf16`, `amx_int8`, `amx_tile`) |
| Virtualization | KVM guest, one NUMA node reported (CPUs 0-255) |
| Accelerators | None detected (`lspci`, `sycl-ls` empty) |
| OS and runtime | Linux 6.8.0-139-generic, Python 3.12.3, onnxruntime 1.32.0 (providers: CPU, Azure) |

CPUs 0 and 1 share a core; CPUs 128 and 129 are on socket 1. The ISA flags are hardware presence only. This run did not show that onnxruntime used AMX.

## Method

Whisper encoder (`onnx-community/whisper-tiny.en` and `whisper-base.en`, `onnx/encoder_model.onnx`), CPU execution provider, FP32 unless stated, one `[1, 80, 3000]` random input (a 30 s window). Each worker is a separate process with 8 intra-op threads. Per-run time is the mean of 20 runs after one warm-up run (the thread sweep used 10 runs). Throughput is workers divided by mean per-worker latency.

## Thread scaling (tiny encoder, one process)

| Threads | ms per run | Speedup |
| ---: | ---: | ---: |
| 1 | 303.9 | 1.0x |
| 4 | 109.0 | 2.8x |
| 8 | 56.7 | 5.4x |
| 16 | 49.6 | 6.1x |
| 32 | 37.6 | 8.1x |
| 64 | 28.0 | 10.9x |
| 128 | 26.5 | 11.5x |

## Concurrent workers (8 threads each)

| Model | Workers | Per-worker ms (approx.) | Aggregate runs/s |
| --- | ---: | ---: | ---: |
| tiny | 1 | 42-45 | ~22-24 |
| tiny | 4 | ~52 | ~77 |
| tiny | 6 | ~53 | ~113 |
| tiny | 8 | ~64 | ~125 |
| tiny | 12 | ~81 | ~148 |
| tiny | 16, unpinned | ~117 | ~137 |
| tiny | 16, pinned, socket 0, both SMT siblings | ~100 | ~160 |
| tiny | 16, pinned, 8 per socket, both siblings | ~98.5 | ~162 |
| tiny | 16, pinned, one thread per physical core | ~98 | ~163 |
| base | 1 | 106 | ~9.4 |
| base | 4 | ~109 | ~37 |
| base | 8 | ~127 | ~63 |

Single-worker tiny results varied between 42 and 57 ms across runs, and the 2-worker run (70-73 ms) was slower than the 6-worker run, so differences under about 20% are within noise. The two later pinned results were read from console output and are not saved in a results file.

## INT8 (tiny encoder, dynamic MatMul-only quantization)

| Workers | FP32 per-worker ms | INT8 per-worker ms |
| ---: | ---: | ---: |
| 1 | 42 | 58 |
| 8 | ~64 | ~39 |

Conv layers were not quantized. The slower single-worker INT8 result is unexplained; the INT8 model ran second in each loop, so ordering was not controlled.

## Memory bandwidth (sysbench memory, read)

| Threads | 1 MiB blocks, MiB/s (cache-resident) | 256 MiB blocks, MiB/s (DRAM) |
| ---: | ---: | ---: |
| 1 | 44,282 | 9,819 |
| 8 | 336,490 | 69,046 |
| 16 | 634,440 | 131,390 |
| 64 | 1,473,808 | 319,827 |
| 128 | 2,044,918 | 409,575 |

The 1 MiB column fits in per-core L2 and does not measure DRAM. The 256 MiB column is the DRAM figure: about 400 GB/s aggregate and 3.1 GB/s per thread at 128 threads.

## Conclusions and limits

- Throughput for the tiny encoder levels off around 8 to 12 workers of 8 threads. Beyond that, per-worker latency rises faster than throughput.
- The base encoder kept more of its single-worker speed at 8 workers (about 83%) than tiny (about 65%).
- Pinning improved 16-worker latency by about 15% over unpinned. Socket placement and one-thread-per-core versus SMT siblings made no measurable difference.
- DRAM bandwidth was not saturated at 16 threads, so it does not explain the 16-worker slowdown. The cause was not identified. Candidates not tested: all-core clock reduction, noisy neighbors on the VM host, and per-worker costs that do not scale.
- A single run with `ONEDNN_VERBOSE=1` printed no `amx` lines, so the stock onnxruntime CPU provider showed no oneDNN or AMX activity here. This is weak evidence: stock onnxruntime may not route these ops through oneDNN at all, so the check could not have printed anything either way.
- Not established: AMX use, results for other models, INT8 behavior beyond the tiny encoder, and any result outside this single VM.
