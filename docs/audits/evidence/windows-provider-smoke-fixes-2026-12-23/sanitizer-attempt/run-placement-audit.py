import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import time
import re

TREE = pathlib.Path(r"D:\Dev\td-win-ep-placement-60d24d7d")
EXE = TREE / "src/Trackdub.Cli/bin/Release/net11.0-windows10.0.19041.0/Trackdub.Cli.exe"
PLUGIN = pathlib.Path(r"D:\Trackdub\Providers\trt-rtx\0.5.1\cu13\win-x64")
SOURCE = pathlib.Path(r"D:\Trackdub\model-cache")
ROOT = pathlib.Path(r"D:\Temp\td-failures-memcheck-60d24d7d")
MODELS = ROOT / "model-cache"

def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    count = 0
    for folder in SOURCE.iterdir():
        if not folder.is_dir() or folder.name == "benchmark-reports":
            continue
        for path in folder.rglob("*"):
            if path.is_file() and not any(part.startswith(".epc-") or ".epc." in part for part in path.relative_to(folder).parts):
                dest = MODELS / path.relative_to(SOURCE)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    os.link(path, dest)
                    count += 1
    print(f"Prepared isolated model tree: {count} new hardlinked source files", flush=True)

def inventory(path):
    if not path.exists():
        return {}
    return {str(file.relative_to(path)): [file.stat().st_size, file.stat().st_mtime_ns]
            for file in path.rglob("*") if file.is_file()}

def model_contexts(models):
    return {str(file.relative_to(models)): [file.stat().st_size, file.stat().st_mtime_ns]
            for file in models.rglob("*.epc.*") if file.is_file()}

def match_refs(target):
    text = (TREE / "src/Trackdub.Composition/StarterPacks/TrtRtxSmokeCatalog.cs").read_text(encoding="utf-8")
    rows = re.findall(r'new(?: Target)?\("([^"]+)", (?:null|"[^"]+"), "([^"]+)"\)', text)
    return {ref for ref, label in rows if target.lower() in ref.lower() or target.lower() in label.lower()}

def isolated_models(folder, filters):
    models = folder / "models"
    models.mkdir(parents=True, exist_ok=True)
    for ref in {ref for target in filters for ref in match_refs(target)}:
        base = MODELS / pathlib.Path(ref)
        for path in base.rglob("*"):
            if "translation-madlad" in filters and "trt_rtx_mixed_fp16_fp32" in path.parts:
                continue
            if path.is_file() and not any(part.startswith(".epc-") or ".epc." in part for part in path.relative_to(base).parts):
                dest = models / path.relative_to(MODELS)
                dest.parent.mkdir(parents=True, exist_ok=True)
                if not dest.exists():
                    os.link(path, dest)
    return models

def aggregate(directory, min_mtime_ns=0):
    graphs = []
    for meta in sorted(directory.glob("*.graph.json")):
        if meta.stat().st_mtime_ns < min_mtime_ns:
            continue
        row = json.loads(meta.read_text(encoding="utf-8"))
        ident = meta.name.removesuffix(".graph.json")
        row["profiles"] = []
        for trace in directory.glob(ident + "*.json"):
            if trace == meta:
                continue
            try:
                events = json.loads(trace.read_text(encoding="utf-8-sig"))
            except (OSError, ValueError) as exc:
                row["profiles"].append({"file": trace.name, "error": str(exc)})
                continue
            providers = {}
            shapes = {}
            for event in events:
                args = event.get("args", {})
                if event.get("cat") != "Node" or not event.get("name", "").endswith("_kernel_time") or not args.get("provider"):
                    continue
                name = event["name"].removesuffix("_kernel_time")
                provider = args["provider"]
                stats = providers.setdefault(provider, {"eventCount": 0, "ortDurationUs": 0, "nodes": {}})
                stats["eventCount"] += 1
                stats["ortDurationUs"] += event.get("dur", 0)
                stats["nodes"][name] = args.get("op_name")
                for key in ("input_type_shape", "output_type_shape"):
                    if key in args:
                        bucket = shapes.setdefault(name, {})
                        bucket.setdefault(key, args[key])
            row["profiles"].append({"file": trace.name, "providers": providers, "exampleShapes": shapes})
        graphs.append(row)
    return graphs

def run(provider, target, phase, filters=None, retry_tag="", timeout=240):
    case = target + (("-" + retry_tag) if retry_tag else "")
    folder = ROOT / provider / case
    directory = folder / phase
    if (directory / "result.json").exists():
        return
    directory.mkdir(parents=True, exist_ok=True)
    trace = directory / "ort"
    trace.mkdir(exist_ok=True)
    workspace = pathlib.Path(r"D:\Temp\tdp-mem-60d24d7d") / hashlib.sha256(f"{provider}/{case}".encode()).hexdigest()[:8]
    cache = workspace / "c"
    filters = filters or [target]
    models = isolated_models(workspace, filters)
    env = dict(os.environ, TRACKDUB_TRT_RTX_EP_DIR=str(PLUGIN), TRACKDUB_CACHE_ROOT=str(ROOT), TRACKDUB_DATA_ROOT=str(ROOT), TRACKDUB_ENGINE_CACHE_ROOT=str(cache), TRACKDUB_AUDIT_ORT_TRACE=str(trace))
    args = [str(EXE), "providers", provider, "smoke", "--model-directory", str(models)]
    for match in filters:
        args.extend(("--model", match))
    args = [r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\compute-sanitizer\compute-sanitizer.exe", "--tool", "memcheck", "--target-processes", "all", "--error-exitcode", "86", "--log-file", str(directory / "memcheck.log")] + args
    before = inventory(cache)
    ep_before = model_contexts(models)
    started_ns = time.time_ns()
    start = time.monotonic()
    try:
        with (directory / "stdout.log").open("w", encoding="utf-8") as stdout, (directory / "stderr.log").open("w", encoding="utf-8") as stderr:
            result = subprocess.run(args, stdout=stdout, stderr=stderr, timeout=timeout, env=env, cwd=directory)
        exit_code = result.returncode
    except subprocess.TimeoutExpired:
        exit_code = "timeout"
    elapsed = round(time.monotonic() - start, 3)
    report = None
    for line in (directory / "stdout.log").read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("{"):
            try:
                report = json.loads(line)
            except ValueError:
                pass
    graphs = aggregate(trace, started_ns)
    data = dict(arguments=args, phase=phase, startedAtUnixNs=started_ns, elapsedSeconds=elapsed, exitCode=exit_code, report=report,
                cacheBefore=before, cacheAfter=inventory(cache), epContextsBefore=ep_before, epContextsAfter=model_contexts(models),
                graphs=graphs)
    (directory/"result.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    outcomes = " ".join(f"{t['label']}={t['status']}" for t in (report or {}).get("targets", []))
    placement = " ".join(f"{pathlib.Path(g['ModelPath']).name}:{','.join(p for f in g['profiles'] for p in f.get('providers', {})) or 'no-events'}" for g in graphs)
    print(f"{provider} {target} {phase} {elapsed}s exit={exit_code} {outcomes} | {placement}", flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--provider", default="trt-rtx")
    p.add_argument("targets", nargs="*")
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--retry-tag", default="")
    p.add_argument("--timeout", type=int, default=240)
    args=p.parse_args()
    if args.prepare:
        prepare()
    guarded = [target for target in args.targets if args.provider == "trt-rtx"
               and (target.startswith("openai/") or "opus-mt" in target
                    or target in ("text-refinement-qwen", "translation-phi"))]
    if args.provider == "trt-rtx" and args.targets[:1] == ["asr-qwen-0.6b"]:
        guarded.append("translation-madlad")
        for target in ("asr-nemotron-0.6b", "asr-parakeet-tdt-0.6b-v3", "tts-cosyvoice", "translation-madlad-trt-fp16"):
            failures = [ROOT / "trt-rtx" / target / phase / "result.json" for phase in ("cold", "warm")]
            if any(path.exists() and "Serialized engine stream was empty" in path.read_text(encoding="utf-8") for path in failures):
                for phase in ("cold", "warm"):
                    run("trt-rtx", target, phase, retry_tag="short-path")
    for target in args.targets:
        if target in guarded:
            continue
        for phase in ("cold", "warm"):
            run(args.provider, target, phase, retry_tag=args.retry_tag, timeout=args.timeout)
    if guarded:
        for phase in ("cold", "warm"):
            run(args.provider, "existing-genai-and-opus-guards", phase, guarded, timeout=args.timeout)

if __name__ == "__main__":
    main()

