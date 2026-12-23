import collections
import csv
import json
import pathlib
import shutil

ROOT = pathlib.Path(r"D:\Temp\td-ep-placement-missing-60d24d7d")
REPO = pathlib.Path(r"D:\Dev\Trackdub_Workspace\Trackdub")
EVIDENCE = REPO / "docs/audits/evidence/windows-provider-smoke-missing-models-2026-12-22"
REPORT = REPO / "docs/audits/windows-provider-smoke-missing-models-2026-12-22.md"
SOURCE = pathlib.Path(r"D:\Trackdub\model-cache")
DOWNLOADS = pathlib.Path(r"D:\Temp\td-model-downloads-60d24d7d")
TARGETS = [
    ("translation-phi", "microsoft/Phi-4-mini-instruct-onnx", "gpu-int4"),
    ("asr-whisper-large-v3", "openai/whisper-large-v3", ""),
    ("asr-whisper-large-v3-onnx", "Xenova/whisper-large-v3", ""),
    ("tts-chatterbox-multilingual", "onnx-community/chatterbox-multilingual-ONNX", ""),
    ("tts-qwen-1.7b-custom", "tonythethompson/Qwen3-TTS-12Hz-1.7B-CustomVoice-ONNX", ""),
    ("tts-qwen-1.7b-base", "tonythethompson/Qwen3-TTS-12Hz-1.7B-Base-ONNX", ""),
]

EVIDENCE.mkdir(parents=True, exist_ok=True)
coverage = {}
rows = []
for result in sorted((ROOT / "trt-rtx").glob("*/*/result.json")):
    run = json.loads(result.read_text(encoding="utf-8"))
    case = result.parent.parent.name
    phase = run["phase"]
    dest = EVIDENCE / "runs" / case / phase
    dest.mkdir(parents=True, exist_ok=True)
    for filename in ("result.json", "stdout.log", "stderr.log"):
        shutil.copy2(result.parent / filename, dest / filename)
    if (result.parent / "ort").exists():
        shutil.copytree(result.parent / "ort", dest / "ort", dirs_exist_ok=True)
    for target in (run.get("report") or {}).get("targets", []):
        coverage[(target["label"], phase)] = (run, target, case)
    for graph in run.get("graphs", []):
        counts = collections.Counter()
        nodes = collections.defaultdict(set)
        for profile in graph.get("profiles", []):
            for provider, stats in profile.get("providers", {}).items():
                counts[provider] += stats["eventCount"]
                nodes[provider].update(stats.get("nodes", {}))
        rows.append(dict(
            case=case, phase=phase, graph=graph["ModelPath"],
            loaded_path=graph["LoadPath"], requested_provider=graph["RequestedSessionProvider"],
            ort_version=graph["OrtVersion"], pid=graph["ProcessId"],
            events=sum(counts.values()), providers=json.dumps(dict(counts), sort_keys=True),
            unique_node_counts=json.dumps({p: len(n) for p, n in nodes.items()}, sort_keys=True)))
for label, _, _ in TARGETS:
    for phase in ("cold", "warm"):
        assert (label, phase) in coverage, f"Missing verdict: {label}/{phase}"
with (EVIDENCE / "graph-placement.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

inventory = []
for label, reference, variant in TARGETS:
    files = [p for p in (SOURCE / reference).rglob("*") if p.is_file()]
    assert files and not any(p.name.endswith(".partial") for p in files)
    inventory.append(dict(label=label, reference=reference, variant=variant,
                          fileCount=len(files), sizeBytes=sum(p.stat().st_size for p in files)))
(EVIDENCE / "download-inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
shutil.copytree(DOWNLOADS, EVIDENCE / "downloads", dirs_exist_ok=True)
shutil.copy2(ROOT / "run-placement-audit.py", EVIDENCE / "run-placement-audit.py")
shutil.copy2(pathlib.Path(__file__), EVIDENCE / pathlib.Path(__file__).name)

def outcome(label, phase):
    run, target, _ = coverage[(label, phase)]
    return f"{target['status']} {run['elapsedSeconds']:.1f}s"

lines = [
    "# Previously missing models: Windows TensorRT-RTX smoke follow-up",
    "",
    "Run date: 2026-12-22 local time (2026-12-23 UTC). Follow-up to "
    "[the original placement audit](windows-provider-smoke-placement-2026-12-22.md).",
    "",
    "Installed both requested NVIDIA skills under `C:\\Users\\tonyt\\.agents\\skills`: "
    "`compute-sanitizer-diagnose-cuda-bugs` and `cudnn-install`. These are skill instructions; "
    "this does not claim that Compute Sanitizer or a separate cuDNN runtime was installed or run.",
    "",
    "Downloaded all six previously missing bundles into `D:\\Trackdub\\model-cache`. "
    "Each download log reports Installed; no `.partial` file remains in these bundles. "
    "The inventory below counts files on disk; the CLI performed download verification.",
    "",
    "| Target | Model / variant | Files | Bytes |",
    "|---|---|---:|---:|",
]
for item in inventory:
    variant = f" @ {item['variant']}" if item["variant"] else ""
    lines.append(f"| `{item['label']}` | `{item['reference']}{variant}` | {item['fileCount']} | {item['sizeBytes']:,} |")
lines += [
    "", "## Cold and warm results", "",
    "Same diagnostic build at `60d24d7d746fca7c3f7586066459e4270c59cfbc`, "
    "RTX 5070, manifest-pinned TensorRT-RTX plugin 0.5.1 cu13 and Windows ML ORT 1.30.1. "
    "Production routing, guards, admission and fallback policy were unchanged. "
    "Cold used fresh per-case contexts/cache; warm reused them in a new process. "
    "Models were hardlinked into short isolated workspaces under `D:\\Temp\\tdp-miss-60d24d7d`. "
    "Runs were serial. Times include process startup, compilation, smoke and teardown.",
    "",
    "| Target | Cold | Warm |",
    "|---|---|---|",
]
for label, _, _ in TARGETS:
    lines.append(f"| `{label}` | {outcome(label, 'cold')} | {outcome(label, 'warm')} |")
lines += [
    "", "The Whisper filter matched both GenAI and ONNX targets. Its process exits 2 even "
    "when the ONNX warm target passes, because the GenAI target fails its guard. "
    "Whisper timings describe that shared process.", "",
    "## Per-graph execution evidence", "",
    "Counts are executed ORT provider events. TensorRT-RTX events represent fused regions, "
    "not counts of original ONNX nodes. Zero events provides no evidence of execution. "
    "The CSV and raw profile JSON preserve node names and provider assignments.", "",
    "| Case | Phase | Graph | Requested session provider | Executed providers | Load |",
    "|---|---|---|---|---|---|",
]
for row in rows:
    providers = json.loads(row["providers"])
    placement = ", ".join(f"{p}: {n}" for p, n in providers.items()) or "0 events"
    load = "EP context" if row["loaded_path"].endswith(".epc.onnx") else "source"
    lines.append(f"| `{row['case']}` | {row['phase']} | `{pathlib.Path(row['graph']).name}` | "
                 f"{row['requested_provider']} | {placement} | {load} |")
lines += ["", "## Failure details", ""]
for label, _, _ in TARGETS:
    for phase in ("cold", "warm"):
        run, target, _ = coverage[(label, phase)]
        if target.get("detail"):
            detail = target["detail"].replace("\n", " ").strip()
            lines.append(f"- `{label}` {phase}: {detail}")
lines += [
    "", "## Limits and evidence", "",
    "- Phi and GenAI Whisper were blocked before graph construction by the existing approved-export guard.",
    "- ONNX Whisper cold ran an encoder TRT region before failing with CUDA out-of-memory. "
    "Warm loaded encoder and decoder EP contexts and executed one TRT region each. "
    "A warm pass does not establish reliable cold startup.",
    "- Chatterbox multilingual failed TensorRT engine construction in both phases: "
    "`IConditionalOutputLayer /If_2_OutputLayer` has unequal ranks `[80]` and `[batch_size,80]`. "
    "The smoke rejected effective DML; neither requested session recorded executed nodes.",
    "- Both Qwen 1.7B variants failed memory admission before any session or graph was created. "
    "Their warm attempts therefore had no generated cache to reuse.",
    "- These are standalone provider smokes, not complete synthesis/transcription quality checks.",
    "- No Compute Sanitizer verdict was collected. Profile evidence identifies execution placement "
    "and does not diagnose GPU memory correctness.",
    "",
    f"- [Per-graph CSV](evidence/{EVIDENCE.name}/graph-placement.csv)",
    f"- [Download inventory](evidence/{EVIDENCE.name}/download-inventory.json)",
    f"- [Runner](evidence/{EVIDENCE.name}/run-placement-audit.py)",
    f"- [Report generator](evidence/{EVIDENCE.name}/build-followup-report.py)",
    "",
    f"Raw verdicts, stdout/stderr and ORT profile JSON are preserved in `evidence/{EVIDENCE.name}/runs/`; "
    f"download logs are in `evidence/{EVIDENCE.name}/downloads/`. Original scratch evidence remains under `{ROOT}`.",
    "",
]
REPORT.write_text("\n".join(lines), encoding="utf-8")
print(f"Wrote {REPORT}; {len(rows)} graph sessions; {len(TARGETS) * 2} target-phase verdicts")
