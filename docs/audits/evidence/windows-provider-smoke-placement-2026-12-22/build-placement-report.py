from __future__ import annotations
import collections
import csv
import json
import pathlib
import re

ROOT = pathlib.Path(r"D:\Temp\td-ep-placement-results-60d24d7d")
TREE = pathlib.Path(r"D:\Dev\td-win-ep-placement-60d24d7d")

def catalog():
    text = (TREE / "src/Trackdub.Composition/StarterPacks/TrtRtxSmokeCatalog.cs").read_text(encoding="utf-8")
    text = text.split("public static IReadOnlyList<Target> TargetsForProvider", 1)[0]
    return [(ref, variant.strip('"'), label) for ref, variant, label in re.findall(r'new\("([^"]+)", (null|"[^"]+"), "([^"]+)"\)', text)]

CATALOG = catalog()

def load_runs():
    runs = []
    for provider in ("trt-rtx", "cuda"):
        base = ROOT / provider
        for path in sorted(base.glob("**/result.json")):
            run = json.loads(path.read_text(encoding="utf-8"))
            case = path.parent.parent.relative_to(base).as_posix()
            runs.append({"provider": provider, "case": case, "phase": path.parent.name, "path": path, "run": run})
    return runs

RUNS = load_runs()

def short_provider(name):
    return {"NvTensorRTRTXExecutionProvider": "TRT-RTX", "CUDAExecutionProvider": "CUDA", "CPUExecutionProvider": "CPU"}.get(name, name)

def graph_rows(run):
    rows = []
    for g in run.get("graphs", []):
        counts = collections.Counter()
        unique_nodes = collections.defaultdict(set)
        for profile in g.get("profiles", []):
            for provider, detail in profile.get("providers", {}).items():
                counts[provider] += detail.get("eventCount", 0)
                unique_nodes[provider].update(detail.get("nodes", {}))
        rows.append({
            "graph": pathlib.Path(g["ModelPath"]).name,
            "load": pathlib.Path(g["LoadPath"]).name,
            "ep_context": g["LoadPath"].lower().endswith(".epc.onnx"),
            "provider_counts": dict(counts),
            "unique_nodes": {k: len(v) for k, v in unique_nodes.items()},
            "process_id": g.get("ProcessId"),
            "ort": g.get("OrtVersion"),
            "profiles": len(g.get("profiles", [])),
            "events": sum(counts.values()),
        })
    return rows

def placement_text(run):
    rows = graph_rows(run)
    if not rows:
        return "no graph metadata"
    parts = []
    for row in rows:
        counts = row["provider_counts"]
        if counts:
            p = ", ".join(f"{short_provider(k)} {v}" for k, v in sorted(counts.items()))
        else:
            p = "0 events"
        name = row["graph"]
        if row["ep_context"]:
            name += " [EPC]"
        parts.append(f"{name}: {p}")
    return "; ".join(parts)

def status_of_target(label):
    candidates = []
    for item in RUNS:
        report = item["run"].get("report") or {}
        for target in report.get("targets", []):
            if target["label"] == label:
                candidates.append((item, target))
    return candidates

def canonical_case(label):
    if label == "vad-silero":
        return "vad-silero"
    if label == "tts-cosyvoice":
        for item in RUNS:
            if item["provider"] == "trt-rtx" and item["case"] == "tts-cosyvoice-long" and item["phase"] == "cold":
                return "tts-cosyvoice-long"
        return "tts-cosyvoice"
    if label in {"asr-nemotron-0.6b", "asr-parakeet-tdt-0.6b-v3", "translation-madlad-trt-fp16"}:
        short = next((item["case"] for item in RUNS if item["provider"] == "trt-rtx" and item["phase"] == "cold" and item["case"].startswith(label) and item["case"].endswith("-short-path")), None)
        if short:
            return short
    for item in RUNS:
        if item["provider"] != "trt-rtx":
            continue
        if any(t["label"] == label for t in (item["run"].get("report") or {}).get("targets", [])):
            return item["case"]
    return None

def result_for_case(case, phase, provider="trt-rtx"):
    for item in RUNS:
        if item["provider"] == provider and item["case"] == case and item["phase"] == phase:
            return item
    return None

def target_for_case(case, phase, label):
    item = result_for_case(case, phase)
    if item is None:
        return None
    for target in (item["run"].get("report") or {}).get("targets", []):
        if target["label"] == label:
            return item, target
    return item, None

def fmt_status(item, target):
    if item is None:
        return "missing"
    run = item["run"]
    if target is not None:
        status = target["status"]
        if status == "passed":
            return f"passed {run['elapsedSeconds']:.1f}s"
        if status == "skipped":
            return f"skipped {run['elapsedSeconds']:.1f}s"
        return f"failed {run['elapsedSeconds']:.1f}s"
    exit_code = run.get("exitCode")
    if exit_code == "timeout":
        return f"timeout {run['elapsedSeconds']:.1f}s"
    if isinstance(exit_code, int):
        return f"crash 0x{exit_code & 0xFFFFFFFF:08X} ({run['elapsedSeconds']:.1f}s)"
    return f"exit {exit_code} ({run['elapsedSeconds']:.1f}s)"

def run_for_case_phase(case, phase):
    return result_for_case(case, phase)

def all_target_status(label):
    case = canonical_case(label)
    if label == "vad-silero":
        return case, result_for_case(case, "cold"), result_for_case(case, "warm"), None, None
    cold_item, cold_target = target_for_case(case, "cold", label) if case else (None, None)
    warm_item, warm_target = target_for_case(case, "warm", label) if case else (None, None)
    return case, cold_item, warm_item, cold_target, warm_target

# Write graph CSV.
with (ROOT / "graph-placement.csv").open("w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["provider", "case", "phase", "target_labels", "graph", "loaded_path", "ep_context", "ort_version", "pid", "events", "providers", "unique_node_counts"])
    for item in RUNS:
        if item["provider"] == "cuda" and item["case"] != "tts-kokoro":
            continue
        report = item["run"].get("report") or {}
        labels = ",".join(t["label"] for t in report.get("targets", []) if t["status"] == "passed") or item["case"]
        for row in graph_rows(item["run"]):
            writer.writerow([item["provider"], item["case"], item["phase"], labels, row["graph"], row["load"], row["ep_context"], row["ort"], row["process_id"], row["events"], json.dumps(row["provider_counts"], sort_keys=True), json.dumps(row["unique_nodes"], sort_keys=True)])

lines = []
def add(s=""):
    lines.append(s)

add("# Windows TensorRT-RTX and CUDA smoke placement — 2026-12-22")
add()
add("Trackdub revision `60d24d7d746fca7c3f7586066459e4270c59cfbc` on Windows, NVIDIA GeForce RTX 5070, driver 621.47. TensorRT-RTX EP ABI **0.5.1 cu13**, runtime **1.8.1.40**, installed at `D:\\Trackdub\\Providers\\trt-rtx\\0.5.1\\cu13\\win-x64`. The application process used Windows ML ORT **1.30.1**; the CUDA worker traces identify ORT **1.32.0**.")
add()
add("**LinML NuGet status:** latest published `LinML.Catalog` on nuget.org was **0.7.5** when checked on 2026-12-22, matching the existing `Directory.Packages.props` pin. `LinML.Contracts` also had latest **0.7.5**; it has no direct pin in `Directory.Packages.props`. `LinML.Runtime.Onnx` is not a published NuGet package. The Windows TensorRT-RTX route uses the manifest-pinned NVIDIA plugin with Windows ML, so the latest LinML catalog package was not substituted into the Windows run. [NuGet LinML.Catalog 0.7.5](https://www.nuget.org/packages/LinML.Catalog/0.7.5)")
add()
add("## Method")
add()
add("- The manifest installer `tools/dev/Fetch-TrtRtxEp.ps1 -InstallRoot D:/Trackdub -RuntimeIdentifier win-x64 -CudaVariant cu13` verified the manifest archive size/SHA-256 and installed the 0.5.1 bundle. `providers trt-rtx status` then reported `ready=true`, provider id `tensorrt-rtx-plugin-ep-abi`, registered from the 0.5.1 path. The user-level `TRACKDUB_TRT_RTX_EP_DIR` initially pointed at 0.5.0; it was updated to 0.5.1 after installation. Every audit process explicitly set the 0.5.1 override.")
add("- Instrumentation was applied only in detached scratch worktree `D:\\Dev\\td-win-ep-placement-60d24d7d` at the audited revision. It sets ORT profiling on every session created by `OnnxExecutionSessionFactory`, flushes `EndProfiling()` before session eviction, and writes one metadata record per session with graph path, load path, requested provider, process id and ORT version. The temporary patch is [diagnostic-only.patch](diagnostic-only.patch). No routing, allow-list, admission or fallback policy was changed.")
add("- Each cold case used a fresh model workspace with no `.epc` files and an empty per-case `TRACKDUB_ENGINE_CACHE_ROOT`. Each warm case launched a new process and reused that same workspace and cache. Source model files were hardlinked; generated EP-context files remained per-case. Elapsed times include CLI startup, profiling, smoke execution and teardown. They are single observations, not latency benchmarks.")
add("- `Node` events were read from ORT JSON profiles. A TensorRT-RTX engine/region appears as a fused `NvTensorRTRTXExecutionProvider` event, so an event count proves actual provider execution for that graph/session; it is not a count of original ONNX nodes and does not prove every arithmetic op stayed off CPU. `0 events` means no executed node event was captured (init-only or failed before inference).")
add("- The first sweep was interrupted by the environment at 12:47 while Chatterbox ONNX was starting. Its partial traces were preserved under `ort-interrupted` and excluded from the final result; the affected cold/warm cases were rerun and filtered by start time. [run-placement-audit.py](run-placement-audit.py) and [graph-placement.csv](graph-placement.csv) are the reproducible harness and machine-readable summary.")
add()
add("## Per-target summary")
add()
add("| Target | Model / variant | Cold | Warm |")
add("|---|---|---|---|")
for ref, variant, label in CATALOG:
    case, cold_item, warm_item, cold_target, warm_target = all_target_status(label)
    if label == "vad-silero":
        cold_text = fmt_status(cold_item, None)
        warm_text = fmt_status(warm_item, None)
    else:
        cold_text = fmt_status(cold_item, cold_target) if cold_item else "missing"
        warm_text = fmt_status(warm_item, warm_target) if warm_item else "missing"
    if label == "translation-madlad-trt-fp16":
        cold_text += " (short-path retry; original failed)"
        warm_text += " (short-path retry; original failed)"
    if label == "asr-nemotron-0.6b":
        cold_text += " (short-path retry; original failed)"
        warm_text += " (short-path retry; original failed)"
    if label == "asr-parakeet-tdt-0.6b-v3":
        cold_text += " (short-path retry; original failed)"
        warm_text += " (short-path retry; original failed)"
    if label == "tts-cosyvoice":
        cold_text += " (long-timeout retry; original timed out)" if case == "tts-cosyvoice-long" else " (original run)"
        warm_text += " (long-timeout retry; original timed out)" if case == "tts-cosyvoice-long" else " (original run)"
    model = ref + (f" @ {variant}" if variant and variant != "null" else "")
    add(f"| `{label}` | `{model}` | {cold_text} | {warm_text} |")
add()
add("## Actual per-graph node events")
add()
add("Only passed primary runs are listed. `EPC` in the warm graph column means the warm process loaded a generated `.epc.onnx` artifact; a source filename means it loaded the original graph. The CUDA Kokoro graph includes both CUDA and CPU events.")
add()
add("| Target | Graph | Cold provider events | Warm provider events | Warm loaded artifact |")
add("|---|---|---|---|---|")
for ref, variant, label in CATALOG:
    if label == "vad-silero":
        continue
    case, cold_item, warm_item, cold_target, warm_target = all_target_status(label)
    if cold_target is None or cold_target.get("status") != "passed" or warm_target is None or warm_target.get("status") != "passed":
        continue
    cold_rows = {r["graph"]: r for r in graph_rows(cold_item["run"])}
    warm_rows = {r["graph"]: r for r in graph_rows(warm_item["run"])}
    names = sorted(set(cold_rows) | set(warm_rows))
    for name in names:
        cr = cold_rows.get(name)
        wr = warm_rows.get(name)
        def event_text(row):
            if not row:
                return "missing"
            if not row["provider_counts"]:
                return "0 (no executed node event)"
            return ", ".join(f"{short_provider(k)} {v}" for k, v in sorted(row["provider_counts"].items()))
        load = wr["load"] if wr else "missing"
        if wr and wr["ep_context"]:
            load += " [EPC]"
        add(f"| `{label}` | `{name}` | {event_text(cr)} | {event_text(wr)} | `{load}` |")
# CUDA row (not part of RTX catalog).
for phase in ("cold", "warm"):
    pass
cold_item = result_for_case("tts-kokoro", "cold", "cuda")
warm_item = result_for_case("tts-kokoro", "warm", "cuda")
if cold_item and warm_item:
    cr = graph_rows(cold_item["run"])[0]
    wr = graph_rows(warm_item["run"])[0]
    add(f"| `tts-kokoro` (CUDA) | `{cr['graph']}` | " + ", ".join(f"{short_provider(k)} {v}" for k, v in sorted(cr["provider_counts"].items())) + " | " + ", ".join(f"{short_provider(k)} {v}" for k, v in sorted(wr["provider_counts"].items())) + f" | `{wr['load']}` |")
add()
# Add partial events from failed runs.
add("Failed run with partial execution:")
add()
add("| Target | Result | Cold | Warm |")
add("|---|---|---|---|")
cos_long = result_for_case("tts-cosyvoice-long", "cold")
cos_long_warm = result_for_case("tts-cosyvoice-long", "warm")
if cos_long and cos_long_warm:
    def partial_text(item):
        rows = graph_rows(item["run"])
        active = [r for r in rows if r["events"]]
        inactive = [r["graph"] for r in rows if not r["events"]]
        bits = []
        for r in active:
            bits.append(r["graph"] + ": " + ", ".join(f"{short_provider(k)} {v}" for k, v in sorted(r["provider_counts"].items())))
        if inactive:
            bits.append(f"{len(inactive)} side graphs initialized with 0 executed node events")
        return "; ".join(bits)
    add(f"| `tts-cosyvoice` | failed: effective provider CPU | {partial_text(cos_long)} | {partial_text(cos_long_warm)} |")
add()
add("## Artifact reuse and cache observations")
add()
add("The table below distinguishes actual EP-context reuse from mere cache-file presence. `EPC files before warm` counts all files under the per-case model tree matching `*.epc.*`; Trackdub writes three files per graph (`.epc.onnx`, `.publish.lock`, `.stamp.json`), so three files means one graph artifact set. Runtime cache files are counted under the per-case `TRACKDUB_ENGINE_CACHE_ROOT`. A warm run with files present does not by itself prove a kernel-cache hit; the loaded graph path is the direct EP-context evidence.")
add()
add("| Target | Cold runtime cache files | Warm runtime cache files before | Warm EPC file count | Warm EPC-loaded graphs |")
add("|---|---:|---:|---:|---|")
for ref, variant, label in CATALOG:
    case, cold_item, warm_item, cold_target, warm_target = all_target_status(label)
    if cold_item is None or warm_item is None:
        continue
    cold_run = cold_item["run"]
    warm_run = warm_item["run"]
    epc_graphs = [r["load"] for r in graph_rows(warm_run) if r["ep_context"]]
    add(f"| `{label}` | {len(cold_run.get('cacheAfter', {}))} | {len(warm_run.get('cacheBefore', {}))} | {len(warm_run.get('epContextsBefore', {}))} | {', '.join(epc_graphs) if epc_graphs else 'none'} |")
add()
add("## Failed, skipped, and blocked cases")
add()
add("| Targets | Cold / warm result | Reason |")
add("|---|---|---|")
# Group failures by detail for canonical labels.
groups = collections.defaultdict(list)
for ref, variant, label in CATALOG:
    case, cold_item, warm_item, cold_target, warm_target = all_target_status(label)
    if label == "vad-silero":
        groups[("crash", "native access violation 0xC0000005; no report and no node trace")].append(label)
        continue
    if cold_target is None or cold_target.get("status") == "passed":
        continue
    statuses = "/".join(fmt_status(i, t) for i, t in ((cold_item, cold_target), (warm_item, warm_target)) if i)
    detail = (cold_target.get("detail") or "").strip()
    if not detail:
        detail = "no detail returned"
    groups[(statuses, detail)].append(label)
for (statuses, detail), labels in groups.items():
    add(f"| {', '.join(f'`{x}`' for x in labels)} | {statuses} | {detail.replace('|', r'\\|')} |")
add()
# Add special process failures / retry notes.
add("Additional process-level observations:")
add()
add("- `vad-silero` crashed in both phases with exit code `3221225477` (`0xC0000005`). The stderr begins with TensorRT-RTX rejecting `Squeeze` inside the `If` branches (`squeeze index (1) must be less than length (0)`), then the process exits without a managed report. No node trace exists.")
add("- `tts-chatterbox-onnx` returned an effective DML provider after TRT engine construction failed with `IConditionalOutputLayer /If_2_OutputLayer: Must have inputs with equal ranks ... [80] and [batch_size,80]`. The smoke reported `failed` rather than a GPU pass; cold and warm had no executed node events.")
add("- `tts-cosyvoice` first ran under a long model path and timed out at 240 s in both phases. It wrote EP-context artifacts for the text encoder, speech tokenizer and token generator before timing out, but no executed node events were flushed. The 1,200 s short-workspace retry completed cold in 276.7 s and warm in 121.4 s. Both reports rejected the bundle as effective CPU, while the text encoder alone executed a TensorRT-RTX event; the other eight graphs initialized with zero executed node events. Warm loaded EP-context artifacts for four graphs: text encoder, speech tokenizer, token generator and flow decoder estimator.")
add()
add("## Long-path retry evidence")
add()
add("Three targets failed with `Serialized engine stream was empty or could not be read` when their model workspaces were under the long results path. Identical cold/warm runs under the short `D:\\Temp\\tdp-60d24d7d\\<hash>\\models` workspace passed and produced node events. This is strong evidence that the long workspace path was the trigger; the exact path-length threshold was not isolated.")
add()
add("| Target | Long-path cold | Long-path warm | Short-path cold | Short-path warm |")
add("|---|---|---|---|---|")
for label, original, short in [
    ("asr-nemotron-0.6b", "asr-nemotron-0.6b", "asr-nemotron-0.6b-short-path"),
    ("asr-parakeet-tdt-0.6b-v3", "asr-parakeet-tdt-0.6b-v3", "asr-parakeet-tdt-0.6b-v3-short-path"),
    ("translation-madlad-trt-fp16", "translation-madlad-trt-fp16", "translation-madlad-trt-fp16-short-path"),
]:
    vals = []
    for case in (original, short):
        for phase in ("cold", "warm"):
            item = result_for_case(case, phase)
            target = next((t for t in (item["run"].get("report") or {}).get("targets", []) if t["label"] == label), None) if item else None
            vals.append(fmt_status(item, target) if item else "missing")
    add(f"| `{label}` | {vals[0]} | {vals[1]} | {vals[2]} | {vals[3]} |")
add()
add("## Findings")
add()
add("1. **Actual TensorRT-RTX execution is now recorded for the passing graphs.** Successful profiles show `NvTensorRTRTXExecutionProvider` node events for Whisper ONNX tiny/base/small/medium, Sortformer, DeepFilterNet `enc.onnx`, SCRFD, 2D106, Spleeter `vocals.onnx`, MADLAD `trt-fp16`, Nemotron encoder/decoder-joint, Parakeet encoder/decoder-joint, and Qwen3-TTS 0.6B `talker_prefill.onnx` when run through the standalone smoke. CosyVoice also shows one TensorRT-RTX event on `text_encoder.onnx`, but its overall smoke failed because the eight side graphs left the bundle on effective CPU. These are execution-provider events for the graph/session, not proof of complete production quality or every original node.")
add("2. **The CUDA label hides real CPU execution.** Kokoro CUDA smoke recorded 1,895 `CUDAExecutionProvider` events and 182 `CPUExecutionProvider` events in both cold and warm profiles. CPU ops include `STFT`, `Atan`, `Cast`, `Concat`, `Div`, `Equal`, `Gather`, `Slice`, `Sqrt`, `Squeeze`, `Unsqueeze` and `Where`. A provenance label of `cuda` therefore does not mean every op ran on CUDA.")
add("3. **Smoke passes remain narrower than production.** Qwen3-TTS 0.6B Base and CustomVoice passed only `talker_prefill.onnx`; decode, code predictor and vocoder were not in these profiles. DeepFilterNet profiles contain only `enc.onnx`; Spleeter contains only `vocals.onnx`; Parakeet's `nemo128.onnx` is initialized but has no executed node event. CosyVoice's text encoder is the only graph the smoke runs, while the other graphs are session-init probes.")
add("4. **Standalone smoke can bypass production routing.** SCRFD and 2D106 pass the TRT-RTX smoke while the production face paths are CPU or unspecified. Chatterbox ONNX and Turbo, SepFormer, Wav2Vec2 alignment and Qwen forced alignment fail the TRT provider check because their effective provider is DML or CPU. Qwen3-ASR 0.6B initializes three graphs but is rejected as effective CPU; 1.7B and LatentSync fail admission. These are not allow-list flips and no routing was changed.")
add("5. **Workspace path length is a real qualification confounder.** The long-path/short-path retry table shows three models flipping from a serialized-engine-stream error to a passing TRT-RTX run with actual events. Qualification commands should use short workspaces and record the model path, plugin path, ORT version and cache root.")
add("6. **Kokoro cold/warm timing:** 14.0 s cold and 9.4 s warm in the profiled CUDA worker run. The other elapsed values are in the summary table; they are single observations and the warm Chatterbox run overlapped an unrelated Trackdub pipeline for part of its duration.")
add()
add("## Evidence index")
add()
add("- [Installed plugin status](installed-plugin-status.json) and [installed DLL versions/SHA-256](installed-dlls.json)")
add("- [GPU inventory](gpu.csv), [observed process modules](observed-process-modules.json), [per-graph CSV](graph-placement.csv)")
add("- [Diagnostic patch](diagnostic-only.patch) and [runner](run-placement-audit.py)")
add("- Raw per-run verdicts, logs, ORT profile JSON and cache snapshots remain under `D:\\Temp\\td-ep-placement-results-60d24d7d`; this Markdown report is copied into `docs/audits` as the readable summary.")
add()

(ROOT / "windows-smoke-placement.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"Wrote report: {len(CATALOG)} catalog targets, {len(RUNS)} run records")
