# Portable Hardware Benchmark Kit

The portable benchmark kit runs Trackdub's actual inference implementations (`Trackdub.Benchmarks` / `Trackdub.Benchmarks.DevHost`) on local PCs, cloud VMs, and vendor hardware labs **without** a Trackdub source checkout, .NET SDK, or parallel Python inference stack.

## Commands

| Command | Purpose |
| --- | --- |
| `probe` | Discovers CPU model, logical cores, RAM, OS/arch, GPUs/NPUs, drivers, runtime versions, available EPs, and dynamic catalog counts. |
| `asr-bench` | Runs an isolated single-stage ASR benchmark on a SHA-256-pinned PCM WAV fixture (no FFmpeg required), with strict actual-provider verification and optional verified model acquisition (`--acquire`). Supports `--save-transcript <path>` (writes plain text separately without polluting JSON reports), `--accept-trt-rtx-license` (enables TensorRT-RTX planning), and `--allow-native-cuda-windows` (benchmark-only opt-in for native Windows CUDA/TensorRT discovery without changing product defaults). |
| `stage-bench` | Runs isolated non-ASR stages (`translation`, `separation`, `tts`, `vad`, `diarization`, `text-refinement`, `speech-enhancement`, `overlap-rescue`, `forced-alignment`, `face-detection`, `face-landmarks`, `lip-synthesis`). |
| `catalog-matrix` | Loads `bundled-models.manifest.json` and joins raw JSON reports, including report-only models such as OS-managed Apple assets, into one canonical `compatibility-matrix.json` and `compatibility-matrix.md` with separate `QualificationStatus` and `QualityStatus` dimensions. |
| `quality-corpus` | Initializes versioned rubrics (`init-rubric`), validates immutable evalset/rubric/annotation manifests and leakage-free source-group splits (`validate`), and scores validated stages (`asr`, `vad`, `diarization`, `forced-alignment`, `translation`) deterministically against adjudicated gold references and frozen baselines (`score`). Translation supports multiple valid references, `gold-transcript`/`asr-output` input contracts, and independent bilingual semantic/critical-error evidence. |
| `separation-eval` | Runs the routed product separation engine on a JSONL job list and records actual provider, model, native sample rate/channel layout, latency, and CPU/GPU memory. Supports `--allow-native-cuda-windows` for benchmark-only native CUDA discovery. |

## Benchmark Profiles

- `smoke`: 1 cold run, 0 warm runs. Proves hardware/runtime compatibility and actual provider execution only — never reported as a performance recommendation (`SmokeOnly`).
- `quick`: 1 cold run + 3 warm runs (default). Reports median, min, max, mean, RTF, peak RAM, and quality metrics when references exist. `p95Ms` is explicitly `null` because 3 samples are screening evidence only.
- `full`: 1 cold run + 10+ warm runs. Computes `p50Ms` and `p95Ms` alongside full memory and quality evidence.

All missing/unavailable metrics serialize explicitly as `null` — never `0`. Failed, OOM, unsupported, and unintended-fallback runs are preserved as raw JSON evidence.

## Separation Reference-Stem Evaluation

`tools/separation-eval` prepares 44.1 kHz inputs for the shipped Spleeter route, runs the real separator, and scores the stems in the clip's reference domain. It verifies reconstruction, bed leakage/damage, dialogue SI-SDR, and model hashes. For controlled fixtures with known isolated stems, the private r9 post-processor additionally reports SI-SDR improvement over the mixture, speech-preservation error/correlation, residual interference, and STOI/ESTOI deltas. Natural clips without isolated stems are never assigned reference SI-SDR or STOI scores; use subjective listening/non-reference diagnostics for those clips.

Product `separation-eval` output keeps the engine-native layout that downstream ASR and listeners receive: Spleeter writes stereo PCM16 at 44.1 kHz, while SAM-Audio writes mono PCM16 at 48 kHz with its native residual. Spleeter excludes model-only STFT padding, zero-pads the final partial frame back to input duration, and zeroes only unstable extreme Hann-edge samples; SAM-Audio averages all input channels before one model stream. Downstream evaluation must consume these files directly rather than forcing the old mono/stereo-bed assumptions. The Python SAM candidate runner is a 44.1 kHz stereo compatibility profile and its custom `mix - target` bed is not the C# product result.

## Building Standalone Kits

All build scripts validate dependencies with `dotnet restore --locked-mode` first, then publish with `/p:NuGetLockFilePath=obj/packages.<rid>.lock.json` so tracked `packages.lock.json` files are never modified. Each kit includes `build-metadata.json` and versioned archives plus `SHA256SUMS.txt` under `dist/benchmark-kit/releases/`.

Windows (`win-x64`, `win-arm64`, `linux-x64`, `linux-arm64`):

```powershell
.\scripts\benchmark-kit\build-portable-kit.ps1 -Runtime all
```

Local Windows GPU flavors (`-Flavor cpu|winml|cuda`, default `cpu`):

```powershell
.\scripts\benchmark-kit\build-portable-kit.ps1 -Flavor winml -Runtime win-x64
.\scripts\benchmark-kit\build-portable-kit.ps1 -Flavor cuda -Runtime win-x64
```

Linux / macOS (`linux-x64`, `linux-arm64`, `osx-arm64`, `win-x64`, `win-arm64`):

```bash
./scripts/benchmark-kit/build-portable-kit.sh all
```

CI workflow: [`.github/workflows/portable-benchmark-kit.yml`](../../.github/workflows/portable-benchmark-kit.yml) builds all four RIDs (`win-x64`, `win-arm64`, `linux-x64`, `linux-arm64`), asserts zero lockfile drift, verifies downloaded artifacts on clean runners with no checkout or .NET SDK, builds and smoke-tests the multi-arch CPU Docker image (`ghcr.io/mesilimllc/trackdub-bench-cpu`), and publishes GitHub Releases for `benchmark-kit-v*` tags.

Linux CPU container (`linux/amd64`, `linux/arm64`):

```bash
docker build -f Dockerfile.benchmark-cpu -t trackdub-bench-cpu:local .
docker run --rm -v /path/to/models:/data/models -v /path/to/out:/work/output \
  trackdub-bench-cpu:local \
  asr-bench /opt/trackdub-fixtures/source.wav \
  --output /work/output \
  --model whisper-tiny \
  --provider cpu \
  --profile quick \
  --sha256 16352ac5560f521531351ab44febc794b9f937e73b10725b0306cf5c6addf5a7 \
  --quality-eval-set /opt/trackdub-fixtures/eval-manifest.json \
  --model-cache-directory /data/models
```

Optional GPU benchmark kits (published alongside the permanent CPU kits on tagged releases):
- `win-x64-winml` — Windows ML / DirectML / TensorRT-RTX (`-Flavor winml`)
- `win-x64-cuda` — Windows native CUDA ORT 1.32 (`-Flavor cuda`, requires `--allow-native-cuda-windows`)
- `linux-x64-cuda` — Linux native CUDA 13 + ORT 1.32 (`./scripts/benchmark-kit/build-portable-kit.sh linux-x64 dist/benchmark-kit Release "" cuda`), ready for **NVIDIA L4**, Brev, AWS, GCP, and Daytona hosts.

Linux CUDA container (`linux/amd64`, CUDA 13 + cuDNN 9):

```bash
docker build -f Dockerfile.benchmark-cuda -t trackdub-bench-cuda:local .
docker run --rm --gpus all -v /path/to/models:/data/models -v /path/to/out:/work/output \
  trackdub-bench-cuda:local \
  asr-bench /opt/trackdub-fixtures/source.wav \
  --output /work/output \
  --model whisper-medium \
  --provider cuda \
  --profile quick \
  --sha256 16352ac5560f521531351ab44febc794b9f937e73b10725b0306cf5c6addf5a7 \
  --quality-eval-set /opt/trackdub-fixtures/eval-manifest.json \
  --model-cache-directory /data/models \
  --acquire \
  --timeout-seconds 1800
```

The image ships no model weights. `--acquire` downloads them into the mounted cache, and the longer timeout leaves room for that download.

## Running Without a Checkout

Windows:

```powershell
.\run-cpu-asr-benchmark.ps1 -Model whisper-tiny -Profile quick -ModelCacheDir C:\models -OutputDir C:\results
```

Linux:

```bash
./run-cpu-asr-benchmark.sh --model whisper-tiny --profile quick --model-cache-dir /data/models --output-dir /work/results
```

## Private Azure Blob / R2 / S3 Mirror Override

Set `TRACKDUB_MODEL_MIRROR_BASE_URL` (and optionally `TRACKDUB_MODEL_MIRROR_LAYOUT`, defaulting to `content-addressed-sha256`) to pull SHA-256-verified blobs from a private mirror before falling back to pinned Hugging Face revisions. Query strings (such as Azure Blob SAS tokens) are stripped before logging or writing descriptions.

```bash
export TRACKDUB_MODEL_MIRROR_BASE_URL="https://<account>.blob.core.windows.net/<container>/blobs/sha256?<read-only-sas>"
./run-cpu-asr-benchmark.sh --model whisper-tiny --acquire --max-cache-gb 20 --timeout-seconds 600
```

## Guardrails

- **CPU baseline first**: Run the same model, precision, and fixture on CPU on every host before comparing accelerator speedups.
- **No silent fallback**: If actual `SelectedProvider` differs from requested provider, `asr-bench` records `outcome: "UnintendedFallback"` and exits `2`.
- **Bounded cloud spend**: Always pass `--timeout-seconds` and `--max-cache-gb` on billable cloud machines.
- **Olive untouched**: Offline optimization remains in the developer/release toolchain; Olive is not removed in Milestone 1.
