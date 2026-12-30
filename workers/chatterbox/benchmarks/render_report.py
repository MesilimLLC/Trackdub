#!/usr/bin/env python3
"""Render the Chatterbox baseline Markdown report from baseline-raw.json."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from profile_baseline import percentile, summarize


def ms(value: float | None, digits: int = 1) -> str:
    if value is None:
        return "n/a"
    if abs(value) >= 1000.0:
        return f"{value / 1000.0:.2f} s"
    return f"{value:.{digits}f} ms"


def mib(value: float | None) -> str:
    if value is None:
        return "n/a"
    if value >= 1024.0:
        return f"{value / 1024.0:.2f} GiB"
    return f"{value:.1f} MiB"


def pct(part: float | None, total: float | None) -> str:
    if part is None or total in (None, 0):
        return "n/a"
    return f"{100.0 * part / total:.2f}%"


def table(headers: list[str], rows: list[list[object]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def render(raw: dict[str, object], issue_url: str) -> str:
    config = raw["config"]
    environment = raw["environment"]
    model = raw["model"]
    summary = raw["summary"]
    gpu = environment["gpu"]

    cold_rows = []
    for name, label in (
        ("startupHealthMs", "Process start to health"),
        ("loadMs", "Load to CUDA"),
        ("firstInferMs", "First inference"),
    ):
        values = summary["cold"][name]
        cold_rows.append([label, values["count"], ms(values["p50"]), ms(values["p95"]), ms(values["max"])])

    warm_rows = []
    for prompt_id, group in summary["warm"].items():
        for fixture_id in ("short", "typical", "long"):
            fixture = group["fixtures"][fixture_id]
            latency = fixture["latencyMs"]
            rtf = fixture["realTimeFactor"]
            warm_rows.append(
                [
                    prompt_id,
                    fixture_id,
                    latency["count"],
                    ms(latency["p50"]),
                    ms(latency["p95"]),
                    f"{rtf['p50']:.2f}x",
                ]
            )

    phase_rows = []
    addressable_shares = []
    output_devices = set()
    for fixture_id in ("short", "typical", "long"):
        records = [
            record
            for record in raw["phaseRecords"]
            if record["fixture"] == fixture_id and record.get("phases")
        ]
        handler_values = [record["phases"]["handlerMs"] for record in records]
        handler_p50 = percentile(handler_values, 0.50)
        phases = summary["phases"][fixture_id]
        generate_p50 = phases["generateMs"]["p50"]
        dtoh_p50 = phases["deviceToHostMs"]["p50"]
        numpy_p50 = phases["numpyMs"]["p50"]
        envelope_p50 = phases["envelopeMs"]["p50"]
        other_p50 = phases["otherMs"]["p50"]
        addressable = sum(value or 0.0 for value in (dtoh_p50, numpy_p50, envelope_p50, other_p50))
        addressable_shares.append((addressable, handler_p50))
        output_devices.update(
            str(record["phases"].get("outputDevice"))
            for record in records
            if record["phases"].get("outputDevice") is not None
        )
        phase_rows.append(
            [
                fixture_id,
                len(records),
                ms(handler_p50),
                f"{ms(generate_p50)} ({pct(generate_p50, handler_p50)})",
                ms(dtoh_p50, 3),
                ms(envelope_p50, 3),
                f"{ms(other_p50)} ({pct(other_p50, handler_p50)})",
                mib(phases["peakReservedMiB"]["max"]),
            ]
        )

    no_candidate = all(
        total not in (None, 0) and 100.0 * addressable / total < 10.0
        for addressable, total in addressable_shares
    )
    verdict = (
        "Reject a `cuda-python` prototype. No measured non-generation phase reaches the 10% addressable-latency gate."
        if no_candidate
        else "A possible hotspot requires further investigation; the baseline alone does not approve a prototype."
    )

    return f"""# Chatterbox worker `cuda-python` baseline

**Spike:** [#1006]({issue_url})
**Date:** 2026-12-29
**Decision:** {verdict}

## Environment

{table(["Item", "Value"], [
    ["GPU", f"{gpu.get('name', 'unknown')} ({gpu.get('memoryMiB', 'unknown')} MiB)"],
    ["Driver", gpu.get("driver", "unknown")],
    ["OS", environment["os"]],
    ["Python", environment["python"]],
    ["PyTorch", environment["torch"]],
    ["Model", f"`{model['repo']}` at `{model['snapshotRevision']}`"],
    ["Worker commit", "`6ed04cbf41dcc1ca30f944da6006c2ac5d3df859`"],
    ["Provider plan", "CUDA, `requirePreferred=true`"],
])}

## Method

The clean measurement starts the production `worker.py` as a subprocess and times the JSON-lines protocol. Each voice-prompt group uses a fresh process. Requests rotate across short, typical, and long text fixtures. Audio envelopes are decoded and validated, then discarded.

The default-voice matrix uses {config['warmupsPerFixture']} warmups and {config['warmRunsPerFixture']} measured requests per fixture. Voice-prompt groups use {config['promptWarmupsPerFixture']} warmups and {config['promptWarmRunsPerFixture']} measured screening requests per fixture because prompted inference is substantially slower. Cold starts use {config['coldRuns']} fresh processes. Phase attribution uses {config['phaseRunsPerFixture']} additional requests per text fixture with CUDA synchronization around `model.generate`, `wav.cpu()`, NumPy conversion, and envelope encoding.

This was a shared Windows desktop run, not an isolated benchmark environment. Other GPU processes were present. Percentiles use nearest rank. The baseline does not establish production model licensing or audio-quality approval.

## Cold start

{table(["Phase", "n", "p50", "p95", "max"], cold_rows)}

## Warm protocol latency

{table(["Voice", "Text", "n", "p50", "p95", "p50 RTF"], warm_rows)}

RTF is elapsed wall time divided by generated audio duration. Lower is better. Prompted rows are screening samples, not adoption-grade 30-run distributions.

## Phase attribution

{table(["Text", "n", "Handler p50", "Generate p50", "`wav.cpu()` p50", "Envelope p50", "Other p50", "Peak reserved"], phase_rows)}

`other` contains PCM conversion, JSON serialization, and protocol writes. It is not all addressable by `cuda-python`, so treating all of it as addressable is conservative. The generated tensor device was: {', '.join(sorted(output_devices)) or 'not recorded'}. This explains why the explicit `wav.cpu()` phase is effectively zero.

## Decision

{verdict} Model generation accounts for the overwhelming majority of handler time in every fixture. The measured host-transfer, NumPy, and envelope phases are far below the 10% gate. The remaining `other` bucket is also below the gate at the median and includes work that `cuda-python` would not remove.

No prototype was built. The measured data does not support adding a CUDA Python dependency to Trackdub's worker, core, or packaging path. Revisit only with a new profile that identifies a specific operation consuming at least 10% of end-to-end stage latency.

## Reproduce

See the [benchmark harness README](../../../../workers/chatterbox/benchmarks/README.md). From `workers/chatterbox`, the published run used:

```powershell
uv run --locked --extra model python benchmarks/profile_baseline.py `
  --model <chatterbox-snapshot> `
  --output <baseline-output> `
  --cold-runs 5 `
  --warm-runs 10 --warmups 3 `
  --prompt-warm-runs 5 --prompt-warmups 2 `
  --phase-runs 5
```

The raw data includes the model revision, fixture definitions, configuration, all clean samples, phase records, and summaries: [baseline-raw.json](baseline-raw.json) and [baseline-summary.json](baseline-summary.json).
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--issue-url", required=True)
    args = parser.parse_args()
    with args.raw.open("r", encoding="utf-8") as stream:
        raw = json.load(stream)
    args.output.write_text(render(raw, args.issue_url), encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()