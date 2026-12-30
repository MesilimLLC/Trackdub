#!/usr/bin/env python3
"""Protocol-level Chatterbox worker baseline for the cuda-python spike.

The clean run uses the real JSON-lines worker process. A separate instrumented
run wraps the same worker handlers to attribute time without changing the wire
protocol. Generated audio is validated but never written to the report.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import queue
import statistics
import subprocess
import sys
import threading
import time
import wave
from datetime import datetime, timezone


BENCHMARK_DIR = Path(__file__).resolve().parent
WORKER_DIR = BENCHMARK_DIR.parent
REPO_ROOT = WORKER_DIR.parent.parent
DEFAULT_FIXTURES = BENCHMARK_DIR / "fixtures.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(fraction * len(ordered)) - 1)
    return ordered[index]


def summarize(values: list[float]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "min": min(values) if values else None,
        "p50": percentile(values, 0.50),
        "p95": percentile(values, 0.95),
        "max": max(values) if values else None,
        "mean": statistics.fmean(values) if values else None,
    }


def write_json(path: Path, value: object) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def text_envelope(text: str) -> dict[str, object]:
    encoded = text.encode("utf-8")
    return {
        "dtype": "utf8",
        "shape": [len(encoded)],
        "data": base64.b64encode(encoded).decode("ascii"),
    }


def load_fixtures(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def materialize_prompt(spec: dict[str, object], output_dir: Path) -> Path | None:
    relative = spec.get("path")
    if relative is None:
        return None

    source = REPO_ROOT / str(relative)
    repeat = int(spec.get("repeat", 1))
    if repeat == 1:
        return source

    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"{spec['id']}.wav"
    with wave.open(str(source), "rb") as reader:
        params = reader.getparams()
        frames = reader.readframes(reader.getnframes())
    with wave.open(str(destination), "wb") as writer:
        writer.setparams(params)
        for _ in range(repeat):
            writer.writeframes(frames)
    return destination


def gpu_inventory() -> dict[str, str]:
    command = [
        "nvidia-smi",
        "--query-gpu=name,driver_version,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.check_output(command, text=True, timeout=15).strip()
        name, driver, memory_mib = [part.strip() for part in output.split(",", 2)]
        return {"name": name, "driver": driver, "memoryMiB": memory_mib}
    except Exception as error:
        return {"error": f"{type(error).__name__}: {error}"}


class WorkerClient:
    def __init__(self, command: list[str], log_path: Path, extra_env: dict[str, str] | None = None):
        self.log_path = log_path
        environment = os.environ.copy()
        if extra_env:
            environment.update(extra_env)
        self._log = log_path.open("wb")
        self._process = subprocess.Popen(
            command,
            cwd=WORKER_DIR,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
            env=environment,
            bufsize=0,
        )
        if self._process.stdin is None or self._process.stdout is None:
            raise RuntimeError("worker pipes were not created")
        self._responses: queue.Queue[bytes | None] = queue.Queue()
        self._timeout_seconds = float(os.environ.get("TRACKDUB_CHATTERBOX_REQUEST_TIMEOUT", "900"))
        self._reader = threading.Thread(
            target=self._read_responses,
            args=(self._process.stdout,),
            daemon=True,
        )
        self._reader.start()

    def _read_responses(self, stream) -> None:
        try:
            for line in stream:
                self._responses.put(line)
        finally:
            self._responses.put(None)

    def request(self, payload: dict[str, object]) -> tuple[dict[str, object], float]:
        assert self._process.stdin is not None
        wire = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        started = time.perf_counter()
        self._process.stdin.write(wire)
        self._process.stdin.flush()
        try:
            line = self._responses.get(timeout=self._timeout_seconds)
        except queue.Empty as error:
            raise TimeoutError(
                f"worker response exceeded {self._timeout_seconds:.0f}s: {payload.get('id')}; see {self.log_path}"
            ) from error
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        if not line:
            raise RuntimeError(f"worker exited without a response; see {self.log_path}")
        return json.loads(line), elapsed_ms

    def close(self) -> None:
        if self._process.poll() is None:
            if self._process.stdin is not None:
                self._process.stdin.close()
            try:
                self._process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait(timeout=20)
        self._log.close()

    def __enter__(self) -> "WorkerClient":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def require_status(response: dict[str, object], expected: str, context: str) -> None:
    if response.get("status") != expected:
        raise RuntimeError(f"{context}: expected {expected}, got {json.dumps(response)}")


def validate_audio(response: dict[str, object]) -> tuple[int, int]:
    require_status(response, "ok", "inference")
    sample_rate = int(response["sampleRate"])
    envelope = response["outputs"]["audio"]
    if envelope["dtype"] != "int16" or len(envelope["shape"]) != 1:
        raise RuntimeError(f"unexpected audio envelope: {envelope}")
    samples = int(envelope["shape"][0])
    raw = base64.b64decode(envelope["data"])
    if len(raw) != samples * 2:
        raise RuntimeError(f"audio byte count {len(raw)} does not match {samples} int16 samples")
    return samples, sample_rate


def load_request(request_id: str, model: str, prompt: Path | None) -> dict[str, object]:
    plan: dict[str, object] = {
        "model": model,
        "providers": ["CUDA"],
        "requirePreferred": True,
    }
    if prompt is not None:
        plan["voicePromptPath"] = str(prompt)
    return {"id": request_id, "op": "load", "plan": plan}


def infer_request(request_id: str, text: str, envelope: bool = True) -> dict[str, object]:
    value: object = text_envelope(text) if envelope else text
    return {"id": request_id, "op": "infer", "inputs": {"text": value}}


def run_cold(args: argparse.Namespace, model: str, output_dir: Path) -> list[dict[str, object]]:
    cold_results: list[dict[str, object]] = []
    typical = next(item for item in args.fixtures["textFixtures"] if item["id"] == "typical")
    for run in range(args.cold_runs):
        log_path = output_dir / "logs" / f"cold-{run:02d}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with WorkerClient([sys.executable, str(WORKER_DIR / "worker.py")], log_path) as client:
            health, startup_ms = client.request({"id": f"cold-{run}-health", "op": "health"})
            require_status(health, "alive", "cold health")
            loaded, load_ms = client.request(load_request(f"cold-{run}-load", model, None))
            require_status(loaded, "loaded", "cold load")
            if loaded.get("activeProvider") != "cuda":
                raise RuntimeError(f"cold load did not settle on CUDA: {loaded}")
            inferred, infer_ms = client.request(infer_request(f"cold-{run}-infer", typical["text"]))
            samples, sample_rate = validate_audio(inferred)
        cold_results.append(
            {
                "run": run,
                "startupHealthMs": startup_ms,
                "loadMs": load_ms,
                "firstInferMs": infer_ms,
                "audioSamples": samples,
                "sampleRate": sample_rate,
            }
        )
        write_json(output_dir / "cold-checkpoint.json", cold_results)
        print(f"cold {run + 1}/{args.cold_runs}: load={load_ms:.1f} ms first={infer_ms:.1f} ms", flush=True)
    return cold_results


def run_warm(args: argparse.Namespace, model: str, output_dir: Path) -> dict[str, object]:
    warm_results: dict[str, object] = {}
    prompts_dir = output_dir / "materialized-prompts"
    prompt_specs = [
        spec
        for spec in args.fixtures["voicePrompts"]
        if not args.prompt_ids or spec["id"] in args.prompt_ids
    ]
    for prompt_spec in prompt_specs:
        prompt_path = materialize_prompt(prompt_spec, prompts_dir)
        group: dict[str, object] = {
            "prompt": {
                "id": prompt_spec["id"],
                "sha256": sha256_file(prompt_path) if prompt_path else None,
                "source": prompt_spec.get("path"),
                "repeat": prompt_spec.get("repeat", 0),
            },
            "fixtures": {},
        }
        log_path = output_dir / "logs" / f"warm-{prompt_spec['id']}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with WorkerClient([sys.executable, str(WORKER_DIR / "worker.py")], log_path) as client:
            loaded, load_ms = client.request(load_request(f"warm-{prompt_spec['id']}-load", model, prompt_path))
            require_status(loaded, "loaded", f"warm load {prompt_spec['id']}")
            if loaded.get("activeProvider") != "cuda":
                raise RuntimeError(f"warm load did not settle on CUDA: {loaded}")
            group["loadMs"] = load_ms
            is_prompted = prompt_path is not None
            group["warmRunsPerFixture"] = args.prompt_warm_runs if is_prompted else args.warm_runs
            group["warmupsPerFixture"] = args.prompt_warmups if is_prompted else args.warmups
            group["fixtures"] = {item["id"]: [] for item in args.fixtures["textFixtures"]}

            for fixture in args.fixtures["textFixtures"]:
                for warmup in range(group["warmupsPerFixture"]):
                    response, _ = client.request(
                        infer_request(f"warmup-{prompt_spec['id']}-{fixture['id']}-{warmup}", fixture["text"])
                    )
                    validate_audio(response)

            for round_index in range(group["warmRunsPerFixture"]):
                fixtures = list(args.fixtures["textFixtures"])
                rotation = round_index % len(fixtures)
                fixtures = fixtures[rotation:] + fixtures[:rotation]
                for fixture in fixtures:
                    request_id = f"warm-{prompt_spec['id']}-{fixture['id']}-{round_index}"
                    response, elapsed_ms = client.request(infer_request(request_id, fixture["text"]))
                    samples, sample_rate = validate_audio(response)
                    group["fixtures"][fixture["id"]].append(
                        {
                            "round": round_index,
                            "latencyMs": elapsed_ms,
                            "audioSamples": samples,
                            "sampleRate": sample_rate,
                            "realTimeFactor": elapsed_ms / 1000.0 / (samples / sample_rate),
                        }
                    )
                print(
                    f"warm {prompt_spec['id']} {round_index + 1}/{group['warmRunsPerFixture']}",
                    flush=True,
                )
        warm_results[str(prompt_spec["id"])] = group
        write_json(output_dir / "warm-checkpoint.json", warm_results)
    return warm_results


def run_phase_profile(args: argparse.Namespace, model: str, output_dir: Path) -> list[dict[str, object]]:
    events_path = output_dir / "phase-events.jsonl"
    if events_path.exists():
        events_path.unlink()
    environment = {"TRACKDUB_CHATTERBOX_PROFILE_EVENTS": str(events_path)}
    command = [sys.executable, str(BENCHMARK_DIR / "profile_server.py")]
    records: list[dict[str, object]] = []
    with WorkerClient(command, output_dir / "logs" / "phase.log", environment) as client:
        loaded, _ = client.request(load_request("phase-load", model, None))
        require_status(loaded, "loaded", "phase load")
        for fixture in args.fixtures["textFixtures"]:
            for warmup in range(2):
                response, _ = client.request(infer_request(f"phase-warmup-{fixture['id']}-{warmup}", fixture["text"]))
                validate_audio(response)
            for run in range(args.phase_runs):
                request_id = f"phase-{fixture['id']}-{run}"
                response, elapsed_ms = client.request(infer_request(request_id, fixture["text"]))
                samples, sample_rate = validate_audio(response)
                records.append(
                    {
                        "requestId": request_id,
                        "fixture": fixture["id"],
                        "latencyMs": elapsed_ms,
                        "audioSamples": samples,
                        "sampleRate": sample_rate,
                    }
                )
                write_json(output_dir / "phase-checkpoint.json", records)

    events = {}
    if events_path.exists():
        with events_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                event = json.loads(line)
                if event.get("requestId"):
                    events[event["requestId"]] = event
    for record in records:
        record["phases"] = events.get(record["requestId"])
    return records


def build_summary(cold: list[dict[str, object]], warm: dict[str, object], phases: list[dict[str, object]]) -> dict[str, object]:
    warm_summary: dict[str, object] = {}
    all_latencies: list[float] = []
    for prompt_id, group in warm.items():
        fixture_summary: dict[str, object] = {}
        for fixture_id, samples in group["fixtures"].items():
            latencies = [sample["latencyMs"] for sample in samples]
            rtfs = [sample["realTimeFactor"] for sample in samples]
            all_latencies.extend(latencies)
            fixture_summary[fixture_id] = {
                "latencyMs": summarize(latencies),
                "realTimeFactor": summarize(rtfs),
                "audioSamples": summarize([sample["audioSamples"] for sample in samples]),
            }
        warm_summary[prompt_id] = {"loadMs": group["loadMs"], "fixtures": fixture_summary}

    phase_summary: dict[str, object] = {}
    phase_names = ["generateMs", "deviceToHostMs", "numpyMs", "envelopeMs", "otherMs"]
    for fixture_id in {record["fixture"] for record in phases}:
        selected = [record for record in phases if record["fixture"] == fixture_id and record.get("phases")]
        phase_summary[fixture_id] = {
            name: summarize([record["phases"][name] for record in selected if record["phases"].get(name) is not None])
            for name in phase_names
        }
        phase_summary[fixture_id]["peakAllocatedMiB"] = summarize(
            [record["phases"]["peakAllocatedMiB"] for record in selected if record["phases"].get("peakAllocatedMiB") is not None]
        )
        phase_summary[fixture_id]["peakReservedMiB"] = summarize(
            [record["phases"]["peakReservedMiB"] for record in selected if record["phases"].get("peakReservedMiB") is not None]
        )

    return {
        "cold": {
            "startupHealthMs": summarize([run["startupHealthMs"] for run in cold]),
            "loadMs": summarize([run["loadMs"] for run in cold]),
            "firstInferMs": summarize([run["firstInferMs"] for run in cold]),
        },
        "warm": warm_summary,
        "allWarmLatencyMs": summarize(all_latencies),
        "phases": phase_summary,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local Chatterbox PyTorch snapshot directory")
    parser.add_argument("--model-repo", default="ResembleAI/chatterbox")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fixtures", type=Path, default=DEFAULT_FIXTURES)
    parser.add_argument("--cold-runs", type=int, default=10)
    parser.add_argument("--warm-runs", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=5)
    parser.add_argument("--prompt-warm-runs", type=int, default=None)
    parser.add_argument("--prompt-warmups", type=int, default=None)
    parser.add_argument("--phase-runs", type=int, default=5)
    parser.add_argument("--prompt-ids", nargs="*", default=None)
    parser.add_argument("--request-timeout", type=float, default=900.0)
    parser.add_argument("--skip-cold", action="store_true")
    parser.add_argument("--skip-clean", action="store_true")
    parser.add_argument("--skip-phases", action="store_true")
    args = parser.parse_args()
    args.model = str(Path(args.model).resolve())
    args.output = args.output.resolve()
    if args.prompt_warm_runs is None:
        args.prompt_warm_runs = args.warm_runs
    if args.prompt_warmups is None:
        args.prompt_warmups = args.warmups
    with args.fixtures.open("r", encoding="utf-8") as stream:
        args.fixtures = json.load(stream)
    return args


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ["TRACKDUB_CHATTERBOX_REQUEST_TIMEOUT"] = str(args.request_timeout)
    started = utc_now()
    cold: list[dict[str, object]] = []
    warm: dict[str, object] = {}
    phases: list[dict[str, object]] = []

    if not args.skip_clean:
        if not args.skip_cold:
            cold = run_cold(args, args.model, args.output)
        warm = run_warm(args, args.model, args.output)
    if not args.skip_phases:
        phases = run_phase_profile(args, args.model, args.output)

    report = {
        "schemaVersion": 1,
        "kind": "chatterbox-worker-cuda-python-baseline",
        "startedAtUtc": started,
        "finishedAtUtc": utc_now(),
        "config": {
            "coldRuns": args.cold_runs,
            "warmRunsPerFixture": args.warm_runs,
            "warmupsPerFixture": args.warmups,
            "promptWarmRunsPerFixture": args.prompt_warm_runs,
            "promptWarmupsPerFixture": args.prompt_warmups,
            "phaseRunsPerFixture": args.phase_runs,
            "promptIds": args.prompt_ids,
            "skipCold": args.skip_cold,
            "requestTimeoutSeconds": args.request_timeout,
            "providerPlan": ["CUDA"],
            "requirePreferred": True,
            "percentile": "nearest-rank",
        },
        "environment": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "torch": importlib.metadata.version("torch"),
            "gpu": gpu_inventory(),
        },
        "model": {
            "repo": args.model_repo,
            "snapshot": args.model,
            "snapshotRevision": Path(args.model).name,
        },
        "fixtures": args.fixtures,
        "cold": cold,
        "warm": warm,
        "phaseRecords": phases,
        "summary": build_summary(cold, warm, phases),
    }
    raw_path = args.output / "baseline-raw.json"
    with raw_path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    summary_path = args.output / "baseline-summary.json"
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(report["summary"], stream, indent=2)
        stream.write("\n")
    print(f"wrote {raw_path}", flush=True)
    print(f"wrote {summary_path}", flush=True)


if __name__ == "__main__":
    main()