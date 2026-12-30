"""Private overlap-rescue campaign, research only; never promotes catalog models."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.io import wavfile


SR = 16000
LENGTH = 4 * SR


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require_model_governance(model: str, weights: Path | None = None) -> None:
    """Fail closed before importing a candidate source checkout or opening model weights.

    The historical pilot is evidence, not authorization. Only the existing catalog
    SepFormer reference is supported until each new reference artifact and its
    dependencies have manifest coverage and commercial-use verification.
    """
    if model != "sepformer":
        raise ValueError(f"Blocked: {model} reference execution is deferred until manifest and license governance are complete")
    manifest = Path(__file__).resolve().parents[2] / "src/Trackdub.Inference/Runtime/ModelManifest/bundled-models.manifest.json"
    entries = json.loads(manifest.read_text(encoding="utf-8"))["models"]
    matches = [entry for entry in entries if entry.get("model_id") == "tonythethompson/sepformer-whamr16k-onnx"
               and entry.get("engine_family") == "sepformer" and entry.get("task") == "overlap-rescue"]
    if len(matches) != 1:
        raise ValueError("Blocked: canonical SepFormer manifest entry is absent or ambiguous")
    entry = matches[0]
    if (entry.get("commercial_allowed") is not True or entry.get("commercial_use_verified") is not True
            or not entry.get("license") or entry["license"].casefold() in {"unknown", "unverified"}):
        raise ValueError("Blocked: SepFormer manifest license is not commercially verified")
    expected = entry.get("sha256")
    if not expected or weights is None or not weights.is_file() or digest(weights).lower() != expected.lower():
        raise ValueError("Blocked: SepFormer reference must match the exact manifest-pinned model SHA-256")

def read(path: Path) -> np.ndarray:
    sr, data = wavfile.read(path)
    if sr != SR or data.ndim != 1:
        raise ValueError(f"Expected mono {SR} Hz: {path}")
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768
    elif data.dtype == np.float32:
        data = data.copy()
    else:
        raise ValueError(f"Unexpected type: {data.dtype}")
    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite audio: {path}")
    return data


def checked_slice(data: np.ndarray, start: float, length: int) -> np.ndarray:
    offset = round(start * SR)
    if offset < 0 or offset + length > len(data):
        raise ValueError("Source span out of bounds")
    span = data[offset:offset + length]
    rms = float(np.sqrt(np.mean(span ** 2)))
    if rms < 1e-4:
        raise ValueError("Silent source span")
    return span * (0.06 / rms)


def prepare(spec: Path, output: Path) -> None:
    inputs = json.loads(spec.read_text(encoding="utf-8-sig"))
    refs, enrolls, records = [], [], []
    for item in inputs:
        path = Path(item["path"])
        if digest(path) != item["sha256"]:
            raise ValueError(f"Source hash mismatch: {path}")
        data = read(path)
        start, enroll = item["startSeconds"], item["enrollSeconds"]
        if not (enroll + 3 <= start or start + 4 <= enroll):
            raise ValueError("Enrollment and evaluation spans overlap")
        refs.append(checked_slice(data, start, LENGTH))
        enrolls.append(checked_slice(data, enroll, 3 * SR))
        records.append({k: v for k, v in item.items() if k != "path"})
    if len(refs) < 5:
        raise ValueError("Need at least five source tracks")
    output.mkdir(parents=True, exist_ok=False)
    fixtures = []
    seen = set()
    for count in range(2, 6):
        for shift in range(len(refs)):
            indices = [(shift + i) % len(refs) for i in range(count)]
            key = tuple(sorted(indices))
            if key in seen:
                continue
            seen.add(key)
            fixture = output / f"mix-{count}-{shift}"
            fixture.mkdir()
            targets = np.stack([refs[i] for i in indices])
            mixture = targets.sum(axis=0)
            gain = min(1.0, 0.95 / max(float(np.max(np.abs(mixture))), 1e-8))
            targets *= gain
            wavfile.write(fixture / "mixture.wav", SR, mixture * gain)
            for n, idx in enumerate(indices):
                wavfile.write(fixture / f"ref-{n}.wav", SR, targets[n])
                wavfile.write(fixture / f"enroll-{n}.wav", SR, enrolls[idx])
            fixtures.append({"id": fixture.name, "sourceIndexes": indices,
                             "sourceCount": count, "mixGain": gain,
                             "files": {p.name: digest(p) for p in sorted(fixture.glob("*.wav"))}})
    manifest = {"schemaVersion": 1, "split": "dev", "quality": "controlled-source-tracks-not-human-gold",
                "sampleRate": SR, "samples": LENGTH, "sources": records, "fixtures": fixtures}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def si_sdr(estimate: np.ndarray, reference: np.ndarray) -> float:
    if estimate.shape != reference.shape or estimate.ndim != 1:
        raise ValueError("Nonmatching audio shapes")
    if not np.isfinite(estimate).all() or not np.isfinite(reference).all():
        raise ValueError("Non-finite audio")
    est = estimate.astype(np.float64) - np.mean(estimate, dtype=np.float64)
    ref = reference.astype(np.float64) - np.mean(reference, dtype=np.float64)
    energy = float(np.dot(ref, ref))
    if energy < 1e-10:
        raise ValueError("Silent reference")
    projected = ref * (np.dot(est, ref) / energy)
    return 10 * math.log10(max(float(np.dot(projected, projected)), 1e-12) /
                           max(float(np.dot(est - projected, est - projected)), 1e-12))


def score(estimates: list[np.ndarray], refs: list[np.ndarray], mix: np.ndarray,
          targeted: bool) -> dict:
    if len(estimates) != len(refs):
        return {"status": "CountMismatch", "expected": len(refs), "actual": len(estimates)}
    for e in estimates:
        if e.shape != mix.shape or not np.isfinite(e).all() or np.max(np.abs(e)) < 1e-7:
            return {"status": "InvalidOutput"}
        centered = e.astype(np.float64) - np.mean(e, dtype=np.float64)
        if float(np.dot(centered, centered)) < 1e-10:
            return {"status": "InvalidOutput"}
    matrix = np.array([[si_sdr(e, r) for r in refs] for e in estimates])
    if targeted:
        assignment = tuple(range(len(refs)))
    else:
        assignment = max(itertools.permutations(range(len(refs))),
                         key=lambda p: sum(matrix[p[i], i] for i in range(len(refs))))
    base = [si_sdr(mix, r) for r in refs]
    restored = [float(matrix[assignment[i], i]) for i in range(len(refs))]
    gains = [out - before for out, before in zip(restored, base)]
    return {"status": "Measured", "assignment": assignment, "mixtureSiSdrDb": base,
            "outputSiSdrDb": restored, "siSdriDb": gains, "meanSiSdriDb": float(np.mean(gains)),
            "worstSiSdriDb": min(gains), "targeted": targeted}


def run(args: argparse.Namespace) -> None:
    require_model_governance(args.model, args.weights)
    import onnxruntime as ort
    manifest_path = args.fixtures / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    start = time.perf_counter()
    if args.model == "sepformer":
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        session = ort.InferenceSession(str(args.weights), sess_options=opts,
                                       providers=["CPUExecutionProvider"])
        artifact_paths = [args.weights]
        provider = session.get_providers()
        targeted, max_count = False, 2

        def infer(mix, enroll):
            return [np.asarray(x).reshape(-1) for x in session.run(None, {"mix": mix[None]})]
    else:
        import sys
        sys.path.insert(0, str(args.voxlock_source))
        from voxlock import VoxLock
        chunk = "chunk_int8.onnx" if args.model.endswith("int8") else "chunk.onnx"
        artifact_paths = [args.weights / "enroll.onnx", args.weights / chunk]
        if not all(p.is_file() for p in artifact_paths):
            raise FileNotFoundError("Required pinned VoxLock artifacts missing")
        instance = VoxLock(model_dir=args.weights, precision="int8" if args.model.endswith("int8") else "fp32",
                           threads=4)
        provider = instance.chunk.get_providers()
        if provider != ["CPUExecutionProvider"]:
            raise RuntimeError(f"Unexpected provider {provider}")
        targeted, max_count = True, 5

        def infer(mix, enroll):
            return [instance.isolate(mix, sample=sample) for sample in enroll]
    init = time.perf_counter() - start
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    seen = set()
    for entry in manifest["fixtures"]:
        folder = args.fixtures / entry["id"]
        for filename, expected in entry["files"].items():
            if digest(folder / filename) != expected:
                raise ValueError(f"Fixture integrity failure: {entry['id']}/{filename}")
        key = tuple(sorted(entry["sourceIndexes"]))
        if key in seen:
            continue
        seen.add(key)
        count = entry["sourceCount"]
        if count > max_count:
            results.append({"fixture": entry["id"], "sourceCount": count, "status": "UnsupportedCount"})
            continue
        mix = read(folder / "mixture.wav")
        refs = [read(folder / f"ref-{i}.wav") for i in range(count)]
        enroll = [read(folder / f"enroll-{i}.wav") for i in range(count)]
        try:
            t = time.perf_counter()
            stems = infer(mix, enroll)
            elapsed = time.perf_counter() - t
            metrics = score(stems, refs, mix, targeted)
            if metrics.get("status") == "Measured":
                target = args.output / entry["id"]
                target.mkdir()
                for i, stem in enumerate(stems):
                    wavfile.write(target / f"out-{i}.wav", SR, stem.astype(np.float32))
            result = {"fixture": entry["id"], "sourceCount": count, "elapsedSeconds": elapsed,
                      "rtf": elapsed / (len(mix) / SR), **metrics}
        except Exception as exc:
            result = {"fixture": entry["id"], "sourceCount": count,
                      "status": "Failed", "error": str(exc)}
        results.append(result)
        print(json.dumps(result), flush=True)
    report = {"model": args.model, "provider": provider, "runtimeVersion": ort.__version__,
              "engineScope": "candidate-direct-reference-not-product-pipeline",
              "fixtureManifestSha256": digest(manifest_path), "initializationSeconds": init,
              "artifacts": {p.name: digest(p) for p in artifact_paths}, "results": results}
    (args.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def acceptance(spec_path: Path, run_path: Path) -> dict:
    """Score committed workflow outputs against independently pinned case expectations."""
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    run_data = json.loads(run_path.read_text(encoding="utf-8"))
    if spec["schemaVersion"] != 1 or run_data["schemaVersion"] != 1:
        raise ValueError("Unsupported acceptance schema")
    if run_data["suiteSha256"] != digest(spec_path):
        raise ValueError("Run does not match the acceptance suite")
    scope = run_data["scope"]
    if scope not in {"workflow", "candidate-only"}:
        raise ValueError("Expected workflow or candidate-only evidence")
    thresholds = spec["thresholds"]
    for key in ("minTargetGainDb", "minTargetMarginDb", "minBackgroundSdrDb"):
        if not math.isfinite(thresholds[key]) or thresholds[key] <= 0:
            raise ValueError(f"{key} must be positive and finite")
    max_level_delta_db = thresholds.get("maxTargetLevelDeltaDb", 6.0)
    if not math.isfinite(max_level_delta_db) or max_level_delta_db <= 0:
        raise ValueError("maxTargetLevelDeltaDb must be positive and finite")

    def indexed(rows: list[dict]) -> dict[str, dict]:
        result = {row["id"]: row for row in rows}
        if len(result) != len(rows):
            raise ValueError("Duplicate case ID")
        return result

    expected = indexed(spec["cases"])
    actual = indexed(run_data["cases"])
    if actual.keys() - expected.keys():
        raise ValueError("Unexpected case IDs")

    def file(entry: dict, base: Path) -> Path:
        path = base / entry["path"]
        if digest(path) != entry["sha256"]:
            raise ValueError("Audio SHA-256 mismatch")
        return path

    def audio(path: Path, samples: int) -> np.ndarray:
        data = read(path)
        if len(data) != samples:
            raise ValueError("Unexpected audio length")
        return data.astype(np.float64)

    def snr(reference: np.ndarray, error: np.ndarray) -> float:
        energy = float(reference @ reference)
        if energy < 1e-10:
            raise ValueError("Silent background reference")
        return 10 * math.log10(energy / max(float(error @ error), 1e-12))

    kinds = {"confirmed", "absent", "ambiguous"}
    seen = set()
    results = []
    for case_id, case in expected.items():
        kind = case["kind"]
        if kind not in kinds:
            raise ValueError(f"Unknown case kind for {case_id}")
        seen.add(kind)
        row = {"id": case_id, "kind": kind, "status": "Unverified"}
        results.append(row)
        observed = actual.get(case_id)
        if observed is None or observed["decision"] == "not-run":
            row["reason"] = "Missing workflow result"
            continue
        decision = observed["decision"]
        valid = {"published", "review", "preserved", "failed"} if scope == "workflow" else {"candidate", "failed"}
        if decision not in valid:
            raise ValueError(f"Unknown decision for {case_id}")
        row["decision"] = decision
        if decision == "failed":
            row.update(status="Fail", reason="Workflow failed")
            continue

        original = file(case["original"], spec_path.parent)
        if kind != "confirmed":
            if scope == "candidate-only":
                row["reason"] = "Preservation requires workflow evidence"
                continue
            file(observed["delivered"], run_path.parent)
            preserved = observed["delivered"]["sha256"] == case["original"]["sha256"]
            row["originalBytesPreserved"] = preserved
            passed = preserved and decision in {"review", "preserved"}
            row.update(status="Pass" if passed else "Fail",
                       reason=None if passed else "Uncertain target must preserve original audio")
            continue

        if scope == "workflow" and decision != "published":
            row.update(status="Fail", reason="Expected a published rescue for the confirmed target")
            continue
        samples = case["samples"]
        if type(samples) is not int or samples <= 0:
            raise ValueError("Expected a positive sample count")
        mixture = audio(original, samples)
        target = audio(file(case["target"], spec_path.parent), samples)
        stem = audio(file(observed["targetStem"], run_path.parent), samples)
        if np.var(stem) < 1e-10:
            row.update(status="Fail", reason="Rescued target stem is silent")
            continue
        competing = case["competitors"]
        if not competing:
            raise ValueError("Confirmed case needs a competing speech reference")
        target_score = si_sdr(stem, target)
        competing_score = max(si_sdr(stem, audio(file(ref, spec_path.parent), samples)) for ref in competing)
        gain = target_score - si_sdr(mixture, target)
        margin = target_score - competing_score
        row.update(targetGainDb=gain, targetSiSdrDb=target_score,
                   strongestCompetitorSiSdrDb=competing_score, targetMarginDb=margin)
        target_passed = gain >= thresholds["minTargetGainDb"] and margin >= thresholds["minTargetMarginDb"]
        if scope == "candidate-only":
            row.update(status="Unverified" if target_passed else "Fail",
                       reason="Background and publication require workflow evidence")
            continue

        # The delivered mix must contain the time-aligned stem at its publication gain.
        # Verify target level against the reference and compare the remainder to the background.
        target_energy = float(target @ target)
        if target_energy < 1e-10:
            raise ValueError("Silent target reference")
        target_level_delta_db = 10 * math.log10(float(stem @ stem) / target_energy)
        row["targetLevelDeltaDb"] = target_level_delta_db
        level_passed = abs(target_level_delta_db) <= max_level_delta_db
        bed = audio(file(case["background"], spec_path.parent), samples)
        delivered = file(observed["delivered"], run_path.parent)
        residual = audio(delivered, samples) - stem
        bed_sdr = snr(bed, residual - bed)
        row["backgroundSdrDb"] = bed_sdr
        passed = target_passed and level_passed and bed_sdr >= thresholds["minBackgroundSdrDb"]
        row["status"] = "Pass" if passed else "Fail"
        if not passed:
            if not target_passed:
                row["reason"] = "Target gain or margin below threshold"
            elif not level_passed:
                row["reason"] = "Target level delta exceeds threshold"
            else:
                row["reason"] = "Background SDR below threshold"

    missing = sorted(kinds - seen)
    if any(row["status"] == "Fail" for row in results):
        status = "Fail"
    elif missing or scope != "workflow" or any(row["status"] != "Pass" for row in results):
        status = "Unverified"
    else:
        status = "Pass"
    return {"schemaVersion": 1, "status": status, "scope": scope,
            "suiteSha256": digest(spec_path), "runSha256": digest(run_path),
            "thresholds": thresholds, "missingCaseKinds": missing, "results": results}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--spec", type=Path, required=True)
    prep.add_argument("--output", type=Path, required=True)
    bench = commands.add_parser("run")
    bench.add_argument("--model", choices=["sepformer", "voxlock-int8", "voxlock-fp32"], required=True)
    bench.add_argument("--fixtures", type=Path, required=True)
    bench.add_argument("--weights", type=Path, required=True)
    bench.add_argument("--voxlock-source", type=Path)
    bench.add_argument("--output", type=Path, required=True)
    accept = commands.add_parser("accept", help="Score published workflow outputs against pinned references")
    accept.add_argument("--spec", type=Path, required=True)
    accept.add_argument("--run", type=Path, required=True)
    accept.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.spec, args.output)
    elif args.command == "run":
        if args.model.startswith("voxlock") and args.voxlock_source is None:
            parser.error("--voxlock-source required for VoxLock")
        run(args)
    else:
        report = acceptance(args.spec, args.run)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(report["status"])
        return 0 if report["status"] == "Pass" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
