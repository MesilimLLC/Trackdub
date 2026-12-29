# Trackdub Benchmark Campaign Specification

This specification defines the methodology for building Trackdub's evidence-backed compatibility and recommendation matrix across the full model catalog. It complements the operational runner guide in [`portable-benchmark-kit.md`](portable-benchmark-kit.md).

## 1. Dynamic Catalog & Pipeline Stages

Discover models, variants, and stages dynamically from [`src/Trackdub.Inference/Runtime/ModelManifest/bundled-models.manifest.json`](../../src/Trackdub.Inference/Runtime/ModelManifest/bundled-models.manifest.json). Never hardcode model counts.

> **Implemented vs planned:** `asr` (`asr-bench`) and the 12 non-ASR stages (`stage-bench`) have portable stage runners. Deterministic local quality scoring via `quality-corpus score` is validated for **`asr`**, **`vad`**, **`diarization`** (250 ms collar primary + zero-collar and overlap-only diagnostics), **`forced-alignment`**, and **`translation`** (best-of-N chrF 0–100, independent bilingual human semantic quality, and critical-error checks). Translation evalsets distinguish `gold-transcript` translation-only scoring from `asr-output` pipeline scoring. Gold reference translations require at least two distinct bilingual reviewers. The separate `tools/separation-eval` reference-stem toolkit measures SI-SDR, speech preservation, residual interference/leakage, and STOI/ESTOI on controlled synthetic fixtures; it does not promote natural clips or generated references to gold. Stages without a validated scorer implementation remain `Unscored` (never `NotApplicable`, which is reserved for genuinely inapplicable fixtures/stages).

Every `task` stage in the manifest uses stage-specific quality metrics. Record a metric **only** when a valid adjudicated `gold` reference and evaluator exist; missing metrics serialize as `null`, never `0`. Draft or unreviewed annotations remain `Unscored` and never qualify a model. `CatalogMatrixGenerator` tracks `QualityStatus` (`Unscored`, `Provisional`, `Pass`, `Fail`, `NotApplicable`) separately from runtime/performance `QualificationStatus` (`Untested`, `SmokeOnly`, `Preliminary`, `Qualified`, `Disqualified`).

| Stage (`task`) | Example families | Quality metrics |
| --- | --- | --- |
| `asr` | Whisper (ONNX/GenAI), Parakeet, Qwen | WER, CER, word/segment timestamp error |
| `separation` | SAM-Audio, Spleeter | SI-SDR improvement, speech preservation, residual interference/leakage, STOI/ESTOI (known isolated stems only) |
| `speech-enhancement` | Enhancement models | PESQ, STOI, DNSMOS, or SNR delta |
| `vad` | VAD models | Precision, recall, F1, boundary error |
| `diarization` | Sortformer | DER, speaker attribution accuracy |
| `overlap-rescue` | Overlap-separation models | SI-SDR, separated-speaker WER (verified overlapping speech only) |
| `translation` | MADLAD, Phi, Qwen | Best-of-N chrF, bilingual human semantic quality, critical-error checks; COMET when configured |
| `text-refinement` | Refinement models | Edit distance, preservation, domain score (when reference exists) |
| `tts` | Kokoro, CosyVoice, Chatterbox, Qwen | Intelligibility (ASR round-trip WER), speaker similarity, naturalness (UTMOS/MOS) |
| `forced-alignment` | Aligner models | Phoneme/word timestamp error |
| `face-detection` | Detector models | Precision, recall, IoU, failure rate |
| `face-landmarks` | Landmark models | NME, landmark jitter |
| `lip-synthesis` | Lip-sync models | LSE-D, LSE-C sync accuracy, visual quality (FID/LPIPS when evaluator exists) |

## 2. Hardware & Execution Provider Coverage

Use a **two-pass strategy** rather than brute-forcing every model × variant × provider × device combination:
1. Smoke-test feasible combinations against manifest and planner restrictions.
2. Run controlled performance and quality comparisons only on compatible routes.

| OS / Platform | Implemented kits | Planned coverage |
| --- | --- | --- |
| Linux | `linux-x64` CPU (tarball + GHCR multi-arch), `linux-arm64` CPU (tarball + GHCR multi-arch), `linux-x64-cuda` (tarball; `Dockerfile.benchmark-cuda` build-checked only) | TensorRT, TensorRT-RTX, OpenVINO, AMD ROCm (as hardware becomes available) |
| Windows | `win-x64` CPU, `win-arm64` CPU (build-verified only), `win-x64-cuda` (benchmark-only opt-in), `win-x64-winml` (DirectML / TensorRT-RTX) | Classic TensorRT, Intel OpenVINO, Qualcomm QNN, AMD GPU |
| macOS | None yet (build script supports `osx-arm64` CPU) | Apple CoreML, CPU |

- Record **unsupported combinations, OOMs, and fallbacks explicitly** as raw evidence.
- Derive discrete VRAM compatibility tiers (4 / 8 / 12 / 16 / 24 / 48+ GB) **strictly from measured telemetry** — never infer VRAM requirements from download size.
- Keep **UMA / shared-memory devices** separate from discrete VRAM classes.

## 3. Model Variant Independence

Test every variant independently across:
- Model size (e.g., `tiny`, `base`, `small`, `medium`, `large-v3`, `large-v3-turbo`)
- Precision / quantization (`FP32`, `FP16`, `INT8`, `INT4`)
- Runtime format (`ONNX` vs `GenAI`)

Passing one variant **never** qualifies other sizes, precisions, or runtimes within the same model family.

## 4. Benchmark Protocol & Modes

### Identity & Metadata (every run)
- Pin artifact, model revision, and fixture **SHA-256** hashes.
- Record exact CPU, GPU, or NPU model, vendor, architecture, dedicated/shared memory, system RAM, OS, driver version, ORT/GenAI/runtime version, EP configuration, and thread/batch settings.
- Record license, provenance, and redistribution status from the manifest.

### Required Measurements
- **Separate timings:** model acquisition/download time, model load / session init / engine compile time, engine-cache size, cold inference latency, and warm inference latency.
- **Memory:** pre-run baseline, sampled peak dedicated GPU memory, incremental process GPU memory, peak system RAM, and shared/UMA or NPU memory where available. Mark unavailable telemetry explicitly as `null` (with measurement scope and sampling interval recorded).
- **Throughput & cost:** RTF, throughput, concurrency, and **cost per dubbed minute** on cloud hosts (`instance $/hr × active job seconds / 3600 / dubbed audio minutes`).

### Profiles
| Profile | Runs | Purpose & reporting rule |
| --- | --- | --- |
| `smoke` | 1 cold | Compatibility proof only (`SmokeOnly`). Never report as a performance recommendation. |
| `quick` | 1 cold + 3 warm | Screening evidence only (`median`, range, peak memory, RTF). `p95Ms` must remain `null`. |
| `full` | 1 cold + ≥10 warm | Reliable `p50` / `p95`, longer representative workloads, sustained memory pressure, and cold vs reused engine-cache comparisons. |

Run each stage in an **isolated process**, cleanly releasing the prior session and capturing baseline memory before every run. Keep isolated stage footprints separate from end-to-end pipeline runs.

## 5. Fixture Policy & Ground Truth

Pin original and derived fixtures by SHA-256, recording processing settings, source language, duration, license, and reference annotations. Distribute only authorized fixtures and never silently substitute inputs.

- **`source.wav`:** deterministic English ASR smoke/quick fixture.
- **`multi speaker clip.mp4` (25-second Cosmonaut excerpt) & `cosmonaut.mp4` (full video):** these two clips are **not independent quality samples** because the 25-second clip is an excerpt of `cosmonaut.mp4`. Use `multi speaker clip.mp4` for `overlap-rescue` only if verified to contain actual overlapping speech.
- **Stage-specific precomputed fixtures:** feed competing models identical pinned inputs rather than rerunning upstream models:
  - Identical PCM audio for `asr`, `separation`, `speech-enhancement`, `vad`, and `diarization` (include noisy and multilingual clips as coverage expands).
  - Identical transcript segments for `translation` and `text-refinement`.
  - Identical text, reference voice, and timing constraints for `tts`.
  - Identical aligned audio/video clips for `forced-alignment`, `face-detection`, `face-landmarks`, and `lip-synthesis`.
- **Translation input contracts:** `gold-transcript` evalsets score translation from the pinned reference source transcript alone; `asr-output` evalsets consume a pinned ASR transcript and require the upstream ASR report SHA-256. Report the two modes independently. Multiple valid references are supported by best-of-N chrF, with the selected reference index recorded. Semantic quality is the median independent bilingual human fidelity rating ×20, not COMET; COMET stays `null` until a local checkpoint is configured. Missing entities/critical terms, changed numbers, changed negation, empty output, and copied source are critical errors.
- **Separation references:** synthetic controls must retain exact isolated dialogue and background stems, measured SNR, fixture/model hashes, actual provider, latency, and memory. Natural clips without isolated stems are subjective/non-reference diagnostics only. Preserve legacy additive controls as smoke anchors, but report them separately from the expanded controlled dev set. `quality-corpus` does not treat SI-SDR/STOI as a substitute for human review or natural-domain qualification.

### Quality corpus v1 review and split checks

Keep candidate collections outside the pinned dev and holdout sets until provenance review
groups related recordings, alternate encodes, excerpts and synthetic derivatives. Validate
the combined split manifest before freezing it. Within one manifest, `quality-corpus validate`
rejects a source group or media SHA-256 shared across splits, including a stage input reused
as an original. Separate manifests, different crops and re-encodes still need a joint lineage
check. Recompute hashes from the actual media before each run.

Keep the review queue separate from scoring. Have reviewers listen independently before
revealing captions or model drafts. Resolve disagreements against the pinned audio, record
uncertain spans and preserve the previous revision. A reviewed transcript alone supplies
no evidence for speaker turns, overlap, translation or word boundaries. Keep models that
contributed drafts out of independent accuracy comparisons against those drafts.

Calibrate each stage on adjudicated dev labels and freeze the rubric, normalizer, evaluator,
baseline outputs and input hashes before opening holdout. Report sample counts by language,
condition and independent source group. Report synthetic placement and additive-noise controls
separately from natural speech. Keep private review artifacts in the fixture store.

## 6. Central Evidence Storage & Multi-Machine Matrix Rebuild

Store raw benchmark evidence centrally in Azure Blob Storage so multiple machines contribute to one reproducible matrix:

- **Container / prefix:** `https://<account>.blob.core.windows.net/benchmark-evidence/` configured via `TRACKDUB_EVIDENCE_STORAGE_URL` (scoped SAS token; never commit credentials or embed query strings in logs/JSON).
- **Run-ID convention:** `<yyyyMMddTHHmmssZ>-<host-slug>-<os>-<arch>-<gpu-slug>-<kit-ver>-<short-guid>` (for CPU-only runs use `cpu` for `<gpu-slug>`).
- **Layout:**
  ```text
  benchmark-evidence/
    runs/<run-id>/
      probe.json
      run-manifest.json
      SHA256SUMS.txt
      reports/*.json
    matrices/<yyyyMMddTHHmmssZ>-<git-sha>/
      compatibility-matrix.json
      compatibility-matrix.md
  ```
- **Upload & verify before cloud shutdown:** use the packaged script (`scripts/benchmark-kit/upload-evidence-run.sh` or `.ps1`), which generates and locally checks `SHA256SUMS.txt`, enforces no-overwrite (remote HEAD check + `azcopy --overwrite=false`), uploads with `--put-md5 --check-length=true`, and downloads back to verify every file's SHA-256 against `SHA256SUMS.txt`:
  ```bash
  ./upload-evidence-run.sh --run-dir "<run-dir>" --gpu-slug "<gpu>" --kit-version "<ver>"
  ```
- **Multi-machine rebuild workflow:** use the packaged script (`scripts/benchmark-kit/rebuild-matrix-from-storage.sh` or `.ps1`), which syncs `runs/` from storage (or reads `--local-runs-dir`), verifies every run's `SHA256SUMS.txt`, invokes `catalog-matrix`, and optionally uploads the matrix snapshot with `--overwrite=false`:
  ```bash
  ./rebuild-matrix-from-storage.sh --output-dir "<out>" --upload-matrix
  ```

## 7. Cloud Execution & Multi-GPU Policy

- Enforce approved spend caps, `--timeout-seconds`, `--max-cache-gb`, and automatic shutdown on every billable host.
- Isolate **one job per GPU** (`CUDA_VISIBLE_DEVICES` / container GPU pinning).
- Export and checksum raw JSON evidence and logs to `benchmark-evidence/runs/<run-id>/` **before** shutting down the instance.
- Measure **single-job latency** separately from **multi-GPU or concurrent throughput**.

## 8. Qualification & Execution Verification Rules

1. **Grouping & baseline identity:** `CatalogMatrixGenerator` groups rows by `(modelId, revision, variant, osPlatform, hostId, cpuModel, gpuModel, executionDeviceIndex, gpuDriverVersion, requestedProvider, actualProvider, fixtureSha256)` so different GPUs, driver versions, or hosts never collapse into one row. CPU baselines match strictly by `HostId` (privacy-safe SHA-256 prefix, overridable via `--host-id`), falling back to `osPlatform:cpuModel` only for legacy reports without `HostId`.
2. **Execution device attribution:** `asr-bench` records `ExecutionDeviceName`/`Kind`/`Index` only when unambiguous (exact single matching device or single `CUDA_VISIBLE_DEVICES` pin). On mixed/multi-GPU hosts without an engine-reported device index, it leaves the device null with an explicit caveat, and `CatalogMatrixGenerator` labels legacy multi-device rows `ambiguous-accelerator` rather than guessing the first discrete GPU.
3. **Execution verification levels:**
   - `SelectedProviderOnly` (current `asr-bench` level): verifies `SelectedProvider` matched requested provider and marks `UnintendedFallback` if it differs, **without** profiling per-operator graph partitioning. Non-CPU passes stay **`Preliminary`**.
   - `PerOperatorPartitionVerified` (planned): verifies actual executed EP per operator/partition, separating permitted CPU utility/control ops (normal shape/control partitioning) from unintended CPU fallback (core compute executing on CPU).
4. **Matrix statuses (enforced by `CatalogMatrixGenerator`):**
   - `Untested` — no raw evidence joined for this catalog entry.
   - `SmokeOnly` — passed a `smoke` run (compatibility only; never a performance recommendation).
   - `Preliminary` — passed a `quick`/`full` run without fallback, but is screening-only (`quick` or `< 10` warm samples), verified via `SelectedProviderOnly` (non-CPU), missing a same-host CPU baseline (non-CPU), or missing required stage quality metric (for ASR, `WordErrorRate == null`).
   - `Qualified` — passed a `full` run (`>= 10` warm samples) without fallback, meets stage quality threshold (default ASR `WER <= 0.20`), has required quality evidence, and (for accelerators) has `PerOperatorPartitionVerified` execution plus a comparable same-host CPU baseline.
   - `Disqualified` — failed, OOM, unsupported, unintended fallback, or exceeded stage quality threshold.
5. **Apples-to-apples speedups:** `SpeedupVsCpuBaseline` compares `warm` vs `warm` (median with `WarmSampleCount > 0`) or `cold` vs `cold` only. Missing comparable baseline leaves speedup `null`.
6. **Static vs runtime evidence:** keep static analyzer outputs (for example `winml analyze`) strictly separate from actual execution compatibility.
7. **Preserve negative evidence:** retain failures, OOMs, unsupported routes, and unintended fallbacks in the matrix. Do not remove the desktop optimizer (Olive) until verified variant coverage, recommendation logic, and rollback are ready.
