#!/usr/bin/env python3
"""Benchmark-only sidecar that adds phase timings to worker handler calls.

It deliberately uses the production worker module and JSON-lines responses.
Only the additional event file is benchmark-specific; no protocol field or
production worker behavior is changed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import worker


EVENTS_PATH = os.environ.get("TRACKDUB_CHATTERBOX_PROFILE_EVENTS")
_current: dict[str, float] = {}
_generate_wrapped = False


def sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def write_event(event: dict[str, object]) -> None:
    if not EVENTS_PATH:
        return
    with open(EVENTS_PATH, "a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, separators=(",", ":")) + "\n")


class TimedTensor:
    def __init__(self, tensor):
        self._tensor = tensor

    def cpu(self):
        sync_cuda()
        started = time.perf_counter()
        result = self._tensor.cpu()
        _current["deviceToHostMs"] = _current.get("deviceToHostMs", 0.0) + (time.perf_counter() - started) * 1000.0
        return TimedTensor(result)

    def numpy(self):
        started = time.perf_counter()
        result = self._tensor.numpy()
        _current["numpyMs"] = _current.get("numpyMs", 0.0) + (time.perf_counter() - started) * 1000.0
        return result

    def __getattr__(self, name):
        return getattr(self._tensor, name)


def install_generate_wrapper() -> None:
    global _generate_wrapped
    if _generate_wrapped or worker._model is None:
        return
    original_generate = worker._model.generate

    def timed_generate(*args, **kwargs):
        sync_cuda()
        started = time.perf_counter()
        result = original_generate(*args, **kwargs)
        sync_cuda()
        _current["generateMs"] = _current.get("generateMs", 0.0) + (time.perf_counter() - started) * 1000.0
        _current["outputDevice"] = str(result.device)
        return TimedTensor(result)

    worker._model.generate = timed_generate
    _generate_wrapped = True


_original_tensor_envelope = worker._tensor_envelope


def timed_tensor_envelope(dtype, shape, raw_bytes):
    started = time.perf_counter()
    result = _original_tensor_envelope(dtype, shape, raw_bytes)
    _current["envelopeMs"] = _current.get("envelopeMs", 0.0) + (time.perf_counter() - started) * 1000.0
    return result


worker._tensor_envelope = timed_tensor_envelope


def memory_event() -> dict[str, float]:
    if not torch.cuda.is_available():
        return {}
    mib = 1024.0 * 1024.0
    return {
        "allocatedMiB": torch.cuda.memory_allocated() / mib,
        "reservedMiB": torch.cuda.memory_reserved() / mib,
        "peakAllocatedMiB": torch.cuda.max_memory_allocated() / mib,
        "peakReservedMiB": torch.cuda.max_memory_reserved() / mib,
    }


def handle_load(request: dict[str, object]) -> None:
    sync_cuda()
    started = time.perf_counter()
    worker.handle_load(request.get("id"), request.get("plan"))
    sync_cuda()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    install_generate_wrapper()
    write_event(
        {
            "event": "load",
            "requestId": request.get("id"),
            "handlerMs": elapsed_ms,
            **memory_event(),
        }
    )


def handle_infer(request: dict[str, object]) -> None:
    _current.clear()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    sync_cuda()
    started = time.perf_counter()
    worker.handle_infer(request.get("id"), request.get("inputs"))
    sync_cuda()
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    accounted = sum(_current.get(name, 0.0) for name in ("generateMs", "deviceToHostMs", "numpyMs", "envelopeMs"))
    write_event(
        {
            "event": "infer",
            "requestId": request.get("id"),
            "handlerMs": elapsed_ms,
            "generateMs": _current.get("generateMs"),
            "deviceToHostMs": _current.get("deviceToHostMs"),
            "numpyMs": _current.get("numpyMs"),
            "envelopeMs": _current.get("envelopeMs"),
            "otherMs": elapsed_ms - accounted,
            "outputDevice": _current.get("outputDevice"),
            **memory_event(),
        }
    )


def main() -> None:
    for line in sys.stdin:
        try:
            request = json.loads(line)
        except Exception:
            worker.handle_line(line)
            continue
        if not isinstance(request, dict):
            worker.handle_line(line)
            continue
        operation = request.get("op")
        if operation == "load":
            handle_load(request)
        elif operation == "infer":
            handle_infer(request)
        else:
            worker.handle_line(line)


if __name__ == "__main__":
    main()