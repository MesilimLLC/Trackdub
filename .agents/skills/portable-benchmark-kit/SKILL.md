---
name: portable-benchmark-kit
description: Build, pull, run, or release Trackdub's Portable Hardware Benchmark Kit (CPU baseline or CUDA/TensorRT-RTX/DirectML ASR benchmarks without a checkout or .NET SDK), regenerate the canonical compatibility matrix, or tag and verify a `benchmark-kit-v*` GitHub Release and GHCR image.
---

# Portable Hardware Benchmark Kit

Runs Trackdub's actual inference stack (`Trackdub.Benchmarks` / `Trackdub.Benchmarks.DevHost`) on local PCs, cloud VMs, and vendor hardware labs without a source checkout or .NET SDK. Covers **all 13 catalog stages**: **`asr`** (`asr-bench`) plus the 12 non-ASR stages via `stage-bench` (`translation`, `separation`, `tts`, `vad`, `diarization`, `text-refinement`, `speech-enhancement`, `overlap-rescue`, `forced-alignment`, `face-detection`, `face-landmarks`, `lip-synthesis`).

## Sources of truth

- **Full-catalog campaign methodology** (all 13 stages, hardware matrix, variant independence, fixture policy, cloud/multi-GPU rules, qualification gates): [`docs/benchmarks/benchmark-campaign-spec.md`](../../../docs/benchmarks/benchmark-campaign-spec.md)
- CLI flags, profiles, mirror env vars, and container examples: [`docs/benchmarks/portable-benchmark-kit.md`](../../../docs/benchmarks/portable-benchmark-kit.md)
- CI build, clean-host verification, GHCR push, and tagged release pipeline: [`.github/workflows/portable-benchmark-kit.yml`](../../../.github/workflows/portable-benchmark-kit.yml)
- Container definitions: [`Dockerfile.benchmark-cpu`](../../../Dockerfile.benchmark-cpu), [`Dockerfile.benchmark-cuda`](../../../Dockerfile.benchmark-cuda)
- Windows native GenAI CUDA crash investigation: [`docs/benchmarks/investigation-genai-cuda-windows-crash.md`](../../../docs/benchmarks/investigation-genai-cuda-windows-crash.md)

Read only the branch below that matches the task.

## 1. Run on a target host (no checkout, no SDK)

1. **Select and verify the artifact.**
   - **CPU container:** `docker pull ghcr.io/mesilimllc/trackdub-bench-cpu:<version>` (multi-arch `linux/amd64,linux/arm64`).
   - **Release archive (CPU or optional GPU: `linux-x64-cuda`, `win-x64-cuda`, `win-x64-winml`):** download the archive and `SHA256SUMS.txt` from `https://github.com/MesilimLLC/Trackdub/releases/tag/benchmark-kit-v<version>`, verify with `sha256sum -c` (or `Get-FileHash`), and extract.
   - **Linux CUDA note:** `.github/workflows/portable-benchmark-kit.yml` builds `Dockerfile.benchmark-cuda` with `push: false` (build check only), so use the `linux-x64-cuda` release tarball or build `Dockerfile.benchmark-cuda` locally until GHCR push is enabled.
2. **Probe before scheduling.** Run `Trackdub.Benchmarks.DevHost probe --format json` to capture exact CPU/GPU/NPU, driver, runtime, and available EPs.
3. **CPU baseline first.** Run the same model, precision, and SHA-256-pinned PCM WAV fixture on `--provider cpu` on the same host before measuring accelerators.
4. **Run isolated accelerator benchmarks.** Pass `--provider cuda|tensorrt-rtx|directml`, `--acquire`, `--model-cache-directory <dir>`, `--timeout-seconds <n>`, and `--max-cache-gb <n>`. Use `quick` (1 cold + 3 warm) for screening and `full` (≥10 warm) for `p95`. Test each size, quantization, and runtime (`ONNX` vs `GenAI`) independently — see [`benchmark-campaign-spec.md`](../../../docs/benchmarks/benchmark-campaign-spec.md). Set `TRACKDUB_MODEL_MIRROR_BASE_URL` (query string SAS tokens are stripped before logging) to prefer the private Azure Blob mirror.
5. **Done when:**
   - Raw JSON reports are uploaded and remotely checksum-verified via `upload-evidence-run.{sh,ps1}` (`--overwrite=false`, scoped SAS) before any cloud shutdown (see [`benchmark-campaign-spec.md`](../../../docs/benchmarks/benchmark-campaign-spec.md)).
   - `HostId` (optional `--host-id`/`--run-id`) and execution device are recorded honestly; ONNX sessions run with per-operator profiling (`ExecutionVerificationLevel: "PerOperatorPartitionVerified"`), flagging pathological CPU/Memcpy fallbacks as `UnintendedFallback` (exit `2`), while native ORT GenAI `Model` runs stay `SelectedProviderOnly`. Pass `--grant-voice-cloning-consent` explicitly for voice-cloning TTS models; CLI runners arm a hard process watchdog at `--timeout-seconds + 15s` (exit `124`).
   - Speedups compare apples-to-apples (`warm` vs `warm`, or `cold` vs `cold`) against the same-host CPU baseline.
   - Stage-specific quality metrics (WER/CER for `asr`, F1 for `vad`, 250 ms collar + zero-collar/overlap DER for `diarization`, boundary error & coverage for `forced-alignment`, chrF 0–100 for `translation`) are scored via `Trackdub.Benchmarks.DevHost quality-corpus` against pinned immutable evalset (`evalsets/v1/<sha256>.json`), rubric (`rubrics/v1/<sha256>.json`), and adjudicated `gold` references (`annotations/v1/<fixture-id>/<revision>/reference.json`) from the private `benchmark-fixtures` container. Draft/unreviewed annotations remain `Unscored` and missing metrics stay `null`. Keep private media and annotations out of public Git repos and public release kits.

## 1a. Private video fixture library (full dubbing / media smoke tests)

- **Source:** the user-selected private MP4 corpus is stored in Azure Blob account `sttd242dkfedvehtze`, container `benchmark-fixtures`. Base URL: `https://sttd242dkfedvehtze.blob.core.windows.net/benchmark-fixtures`. It is distinct from the model mirror and `benchmark-evidence`.
- **Catalog:** read `manifest.json` (initial catalog snapshot), hash its bytes with SHA-256, and pin the identical immutable `manifests/<manifest-sha256>.json` in the campaign plan. The manifest records source name, content-addressed blob path, original file SHA-256, bytes, duration and ffprobe stream metadata. Initial verified snapshot: 25 MP4s, 1,091,916,421 bytes; manifest SHA-256: cfeab2c338f1b775e99bc0d7b0b102090eba64e932e3aefc3f44148d11848e1e. Select clips by the catalog, not guessed filenames. Unknown language/speaker count/reference annotations are null; do not invent them or claim quality qualification without ground truth.
- **Authorization:** internal benchmark use only; rights for redistribution are unverified. Never publish this private library, include it in a public kit/release, or export original media to a third-party model/telemetry service without explicit authorization. Prefer the checked-in CC0 fixture and approved public-domain fixtures for public reproduction.
- **Access:** when the coordinator has Azure CLI access use `--auth-mode login`. Remote workers get a short-lived HTTPS-only user-delegation SAS scoped to the fixture container (`rl` only, or `r` for a selected blob; when using a blob-scoped `r` SAS, also pass a separate read-only SAS for the pinned catalog blob or supply the coordinator-verified catalog/entry metadata directly). Generate a fresh token from the coordinator as needed. Do not use storage account keys or the evidence upload token; do not store SAS values in recipes/manifests, print URLs with query strings, or put tokens in logs. Pass secrets through the approved secure environment channel. For example, in PowerShell on the authenticated coordinator:

  ```powershell
  $env:TRACKDUB_FIXTURE_STORAGE_URL = 'https://sttd242dkfedvehtze.blob.core.windows.net/benchmark-fixtures'
  $expiry = (Get-Date).ToUniversalTime().AddHours(4).ToString('yyyy-MM-ddTHH:mmZ')
  $env:TRACKDUB_FIXTURE_SAS_TOKEN = az storage container generate-sas --account-name sttd242dkfedvehtze --name benchmark-fixtures --permissions rl --expiry $expiry --auth-mode login --as-user --https-only --only-show-errors -o tsv
  ```

- **Download workflow:** read the pinned catalog, or use coordinator-verified metadata for the selected entries when the worker has only a blob-scoped `r` SAS, and download only the selected entries' `blobPath` from the base URL. Validate the path matches `clips/sha256/[a-f0-9]{64}.mp4`, download to an isolated fixture cache, and compare size AND SHA-256 with the catalog or supplied verified entry metadata on every host before running. Use authenticated Azure CLI, or HTTPS (e.g. curl with the scoped SAS in a non-logged environment variable). Reject missing/expired auth, checksum mismatch, or unavailable media; never silently substitute a clip. Retain only the fixture ID/hash in raw benchmark evidence; do not include credential-bearing URLs or private source paths.
- **Choose the right inputs:** the original `cosmonaut.mp4` and its `multi speaker clip.mp4` excerpt remain comparability anchors, not independent fixtures. Full video is for end-to-end dubbing/media smoke tests through the pinned Trackdub CLI/worker. For isolated ASR, diarization, separation and other stage tests, derive or acquire the exact pinned stage-specific fixture required by the campaign spec; record original hash, deterministic conversion parameters/tool version and derived hash. Never substitute the original MP4's hash for its derived WAV or label unannotated video as a quality benchmark. For long clips choose an explicit bounded excerpt or full run based on the approved budget and timeout.
- **Campaign handoff:** planner records manifest hash, selected fixture IDs/paths/hashes, permitted hosts and extraction rules; each worker downloads and validates the same selected inputs, uses the matched same-host CPU baseline and records the fixture identity in its evidence. Do not change the benchmark methodology or thresholds based on a clip's filename.

## 2. Collect evidence and regenerate the compatibility matrix

1. Run `rebuild-matrix-from-storage.{sh,ps1}` to sync `runs/` from `TRACKDUB_EVIDENCE_STORAGE_URL` (or `--local-runs-dir`), verify every `SHA256SUMS.txt`, and invoke `catalog-matrix` over `bundled-models.manifest.json`.
2. **Done when:**
   - Rows stay separated by `HostId`, GPU model, device index, and driver version, and preserve `QualityStatus` (`Unscored`, `Provisional`, `Pass`, `Fail`, `NotApplicable`) separately from runtime `QualificationStatus` (`quick`, `Provisional`, non-gold annotations, and `SelectedProviderOnly` non-CPU runs stay `Preliminary`; `Qualified` requires `full` + calibrated gold quality `Pass` + baseline + per-operator verification for accelerators; critical quality errors force `Disqualified`).
   - Committed JSONs contain zero local machine paths and missing metrics remain `null` (never `0`).
   - Static analyzer findings (for example `winml analyze`) stay separate from real-inference execution compatibility, and failures/OOMs/fallbacks are preserved.

## 3. Build standalone kits locally (zero lockfile drift)

- Windows: `scripts/benchmark-kit/build-portable-kit.ps1 -Runtime <rid|all> -Flavor <cpu|winml|cuda>`
- Linux/macOS: `scripts/benchmark-kit/build-portable-kit.sh <rid|all> dist/benchmark-kit Release "<version>" <cpu|cuda>`
- **Done when:** `git status --porcelain` is empty (scripts validate `--locked-mode` first, then publish with `/p:NuGetLockFilePath=obj/packages.<rid>.lock.json` so tracked `packages.lock.json` files stay untouched).

## 4. Cut and verify a `benchmark-kit-vX.Y.Z` release

1. Verify `origin/main` includes every target PR (`git fetch origin --tags && git log -n 5 --oneline origin/main`) and confirm the tag does not already exist (`git ls-remote --tags origin "refs/tags/benchmark-kit-*"`).
2. Create and push the annotated tag on `origin/main`:
   ```bash
   git tag -a benchmark-kit-vX.Y.Z origin/main -m "Portable Benchmark Kit vX.Y.Z"
   git push origin benchmark-kit-vX.Y.Z
   ```
3. Watch the tag-triggered `Portable Benchmark Kit` run to completion (`gh run list --workflow portable-benchmark-kit.yml --limit 5` then `gh run watch <run-id> --exit-status`).
4. Verify the release with `gh release view benchmark-kit-vX.Y.Z --json tagName,name,url,isDraft,isPrerelease,assets`.
5. **Done when:** all workflow jobs pass, the release is non-draft and non-prerelease, all 4 CPU archives + 3 optional GPU archives (`win-x64-winml`, `win-x64-cuda`, `linux-x64-cuda`) + `.metadata.json` files + merged `SHA256SUMS.txt` are present and non-empty. Never move or force-push an existing release tag — investigate failed jobs with `gh run view <run-id> --log-failed` instead.

## Gotchas & guardrails

- **Windows opt-in flags:** Pass `--allow-native-cuda-windows` for native Windows CUDA/TensorRT discovery (benchmark-only; does not alter product defaults) and `--accept-trt-rtx-license` to enable TensorRT-RTX planning.
- **Windows GenAI CUDA crash (scoped):** On the tested configuration (`onnxruntime-genai-cuda.dll 0.20.0` + `onnxruntime_providers_cuda.dll 1.32.0`, Windows x64, RTX 5070, CUDA 13.5 driver), `whisper-*-genai` hits a host-side `0xC0000005` AV (0 GPU memory errors in Compute Sanitizer `memcheck 2026.4.0.0`). Keep it marked **Incompatible** for that tested configuration and re-test when runtime or driver versions change.
- **Linux CUDA runtime requirement:** ORT `1.32.0` Linux GPU native libs link CUDA 13 (`libcublas.so.13`, `libcudart.so.13`) + cuDNN 9.
- **VRAM measurement:** FP32 `whisper-large-v3` (`6 GiB` weights; `7.1–10.9 GiB` measured CPU RAM) was deferred locally on 12 GB GPUs pending measurement on 24 GB+ hosts (e.g., NVIDIA L4). Do not assume it universally exceeds 12 GB or infer VRAM from download size.
- **ARM64 status:** `win-arm64` is build-verified and checksummed in CI only — state clearly that it is not execution-tested on ARM64 hardware until run on one.
- **Evidence honesty:** Report `smoke` passes as compatibility only (never performance recommendations), and always bound billable cloud runs with `--timeout-seconds` and `--max-cache-gb`.

## Diagnostics & related skills

- **Windows ML / DirectML / TensorRT-RTX EP issues:** Load [`windows-ml`](../windows-ml/SKILL.md) when diagnosing EP registration, selection, or version conflicts.
- **Native CUDA crashes or AVs (`0xC0000005` / `SIGSEGV`):** Use `compute-sanitizer-diagnose-cuda-bugs` (if installed; otherwise run `compute-sanitizer --tool memcheck` directly) to separate GPU-side memory faults from host-side bugs.
- **EP, CUDA, and ORT doc lookups:** Follow "Documentation lookup routing" in [`CLAUDE.md`](../../../CLAUDE.md) (`trackdub-gpu-docs`, `runtime/trt-rtx-ep.manifest.json`, and vendor docs).
