import collections
import hashlib
import json
import math
import pathlib
import re
import shutil
import sqlite3
import struct
import wave

TEMP = pathlib.Path(r"D:\Temp")
OUT = pathlib.Path(__file__).parent


def load(path):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8-sig"))


def stage_runs(project):
    connection = sqlite3.connect(pathlib.Path(project) / "trackdub.db")
    try:
        rows = connection.execute(
            "select StageName, Status, RequestedProvider, SelectedProvider, "
            "RuntimeModelAlias, RuntimeModelVariant from StageRuns order by StartedAtUtc"
        ).fetchall()
    finally:
        connection.close()
    names = ("stage", "status", "requestedProvider", "selectedProvider", "modelAlias", "modelVariant")
    return [dict(zip(names, row)) for row in rows]


def transcript_texts(project):
    root = pathlib.Path(project) / "artifacts" / "transcript"
    path = next(root.glob("transcript-revision-*.json"))
    return [segment["text"] for segment in load(path)["segments"]]


def translation(project):
    root = pathlib.Path(project) / "artifacts" / "translation" / "fr"
    path = next(root.glob("translation-revision-*.json"))
    data = load(path)
    return data, [segment["text"] for segment in data["segments"]]


def trace_events(directory):
    directory = pathlib.Path(directory)
    rows = []
    for meta in sorted(directory.glob("*.graph.json")):
        ident = meta.name.removesuffix(".graph.json")
        graph = load(meta)
        counts = collections.Counter()
        for trace in directory.glob(ident + "*.json"):
            if trace == meta or trace.stat().st_size == 0:
                continue
            for event in load(trace):
                args = event.get("args", {})
                if event.get("cat") == "Node" and event.get("name", "").endswith("_kernel_time") and args.get("provider"):
                    counts[args["provider"]] += 1
        rows.append({
            "graph": pathlib.Path(graph["ModelPath"]).name,
            "requestedProvider": graph["RequestedSessionProvider"],
            "loadPath": graph["LoadPath"],
            "ortVersion": graph["OrtVersion"],
            "events": dict(counts),
        })
    return rows


def copy_log(source, relative):
    source = pathlib.Path(source)
    if source.exists():
        target = OUT / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def normalized_words(texts):
    return re.findall(r"[\w']+|[^\w\s]", " ".join(texts))


def speaker_turns(project):
    db = sqlite3.connect(pathlib.Path(project) / "trackdub.db")
    try:
        rows = db.execute(
            "select s.display_name, t.start_seconds, t.end_seconds, t.has_overlap "
            "from speaker_turns t join speakers s on s.id=t.speaker_id order by t.start_seconds"
        ).fetchall()
    finally:
        db.close()
    return [{"speaker": r[0], "start": r[1], "end": r[2], "overlap": bool(r[3])} for r in rows]


def wav_samples(path):
    with wave.open(str(path), "rb") as stream:
        assert stream.getsampwidth() == 2
        raw = stream.readframes(stream.getnframes())
    samples = struct.unpack("<" + "h" * (len(raw) // 2), raw)
    return samples, hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def stem_comparison(project_a, project_b):
    def stems(project):
        base = next((pathlib.Path(project) / "artifacts" / "stems").iterdir()) / "spleeter"
        return {path.stem: path for path in base.glob("*.wav")}
    a, b = stems(project_a), stems(project_b)
    result = {}
    for name in sorted(a):
        left, left_hash = wav_samples(a[name])
        right, right_hash = wav_samples(b[name])
        assert len(left) == len(right)
        delta = [x - y for x, y in zip(left, right)]
        result[name] = {
            "leftSha256": left_hash,
            "rightSha256": right_hash,
            "bitIdentical": left_hash == right_hash,
            "samples": len(left),
            "maxAbsLsb": max((abs(x) for x in delta), default=0),
            "rmsLsb": math.sqrt(sum(x * x for x in delta) / max(1, len(delta))),
        }
    return result


def case(name, projects, traces, logs, extra):
    record = {
        "name": name,
        "projects": {key: str(value) for key, value in projects.items()},
        "stageRuns": {key: stage_runs(value) for key, value in projects.items()},
        "traceEvents": {key: trace_events(value) for key, value in traces.items()},
    }
    record.update(extra)
    for key, source in logs.items():
        copy_log(source, pathlib.Path("logs") / name / (key + ".log"))
    return record


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cases = []

    parakeet_cpu = TEMP / "td-qualified-stage-parakeet-cpu"
    parakeet_cold = TEMP / "td-qualified-stage-parakeet-trt-cold3"
    parakeet_warm = TEMP / "td-qualified-stage-parakeet-trt-warm"
    parakeet_mem = TEMP / "td-qualified-stage-parakeet-trt-memcheck"
    cases.append(case(
        "parakeet-asr",
        {"cpu": parakeet_cpu, "rtxCold": parakeet_cold, "rtxWarm": parakeet_warm, "rtxMemcheck": parakeet_mem},
        {
            "rtxCold": TEMP / "td-qualified-parakeet-cold3" / "trace",
            "rtxWarm": TEMP / "td-qualified-parakeet-trt3" / "trace-warm",
            "rtxMemcheck": TEMP / "td-qualified-parakeet-trt3" / "trace-memcheck",
        },
        {
            "coldStdout": TEMP / "td-qualified-parakeet-cold3" / "stdout.json",
            "warmStdout": TEMP / "td-qualified-parakeet-trt3" / "warm-stdout.json",
            "memcheckStdout": TEMP / "td-qualified-parakeet-trt3" / "memcheck-stdout.json",
            "memcheck": TEMP / "td-qualified-parakeet-trt3" / "memcheck.log",
        },
        {
            "outputs": {
                "cpuSegments": transcript_texts(parakeet_cpu),
                "rtxColdSegments": transcript_texts(parakeet_cold),
                "rtxWarmSegments": transcript_texts(parakeet_warm),
                "rtxMemcheckSegments": transcript_texts(parakeet_mem),
            },
            "rtxOutputsIdentical": transcript_texts(parakeet_cold) == transcript_texts(parakeet_warm) == transcript_texts(parakeet_mem),
            "cpuNormalizedWords": len(normalized_words(transcript_texts(parakeet_cpu))),
            "rtxNormalizedWords": len(normalized_words(transcript_texts(parakeet_warm))),
            "memcheckSummary": "0 errors",
        },
    ))

    sortformer_cpu = TEMP / "td-qualified-stage-sortformer-cpu"
    sortformer_cold = TEMP / "td-qualified-stage-sortformer-trt-cold"
    sortformer_warm = TEMP / "td-qualified-stage-sortformer-trt-warm"
    sortformer_mem = TEMP / "td-qualified-stage-sortformer-trt-memcheck2"
    cases.append(case(
        "sortformer-diarization",
        {"cpu": sortformer_cpu, "rtxCold": sortformer_cold, "rtxWarm": sortformer_warm, "rtxMemcheckAttempt": sortformer_mem},
        {
            "rtxCold": TEMP / "td-qualified-sortformer-trt" / "trace-cold",
            "rtxWarm": TEMP / "td-qualified-sortformer-trt" / "trace-warm",
            "rtxMemcheckAttempt": TEMP / "td-qualified-sortformer-trt" / "trace-memcheck2",
        },
        {
            "coldStdout": TEMP / "td-qualified-sortformer-trt" / "cold-stdout.json",
            "warmStdout": TEMP / "td-qualified-sortformer-trt" / "warm-stdout.json",
            "memcheckAttempt": TEMP / "td-qualified-sortformer-trt" / "memcheck2.log",
        },
        {
            "speakerTurns": {
                "cpu": speaker_turns(sortformer_cpu),
                "rtxCold": speaker_turns(sortformer_cold),
                "rtxWarm": speaker_turns(sortformer_warm),
                "rtxMemcheckAttempt": speaker_turns(sortformer_mem),
            },
            "rtxColdWarmIdentical": speaker_turns(sortformer_cold) == speaker_turns(sortformer_warm),
            "qualification": "execution established; output differs materially from CPU and memcheck has no final summary",
        },
    ))

    spleeter_cpu = TEMP / "td-qualified-stage-spleeter-cpu"
    spleeter_cold = TEMP / "td-qualified-stage-spleeter-trt-cold"
    spleeter_warm = TEMP / "td-qualified-stage-spleeter-trt-warm"
    spleeter_mem = TEMP / "td-qualified-stage-spleeter-trt-memcheck"
    spleeter_mem2 = TEMP / "td-qualified-stage-spleeter-trt-memcheck2"
    cases.append(case(
        "spleeter-separation",
        {"cpu": spleeter_cpu, "rtxCold": spleeter_cold, "rtxWarm": spleeter_warm, "rtxMemcheckDefaultReporting": spleeter_mem, "rtxMemcheckMemoryOnly": spleeter_mem2},
        {
            "rtxCold": TEMP / "td-qualified-spleeter-trt" / "trace-cold",
            "rtxWarm": TEMP / "td-qualified-spleeter-trt" / "trace-warm",
            "rtxMemcheckDefaultReporting": TEMP / "td-qualified-spleeter-trt" / "trace-memcheck",
            "rtxMemcheckMemoryOnly": TEMP / "td-qualified-spleeter-trt" / "trace-memcheck2",
        },
        {
            "coldStdout": TEMP / "td-qualified-spleeter-trt" / "cold-stdout.json",
            "warmStdout": TEMP / "td-qualified-spleeter-trt" / "warm-stdout.json",
            "memcheckDefaultReporting": TEMP / "td-qualified-spleeter-trt" / "memcheck.log",
            "memcheckMemoryOnly": TEMP / "td-qualified-spleeter-trt" / "memcheck-memory.log",
        },
        {
            "cpuVsRtxCold": stem_comparison(spleeter_cpu, spleeter_cold),
            "rtxColdVsWarm": stem_comparison(spleeter_cold, spleeter_warm),
            "memcheckDefaultReporting": "1 CUDA API warning, no memory-access fault; exit 86 due warning",
            "memcheckMemoryOnly": "ERROR SUMMARY: 0 errors with --report-api-errors no",
        },
    ))

    madlad_cpu = TEMP / "td-qualified-stage-madlad-cpu"
    madlad_cold = TEMP / "td-qualified-stage-madlad-trt-cold"
    madlad_warm = TEMP / "td-qualified-stage-madlad-trt-warm"
    madlad_mem = TEMP / "td-qualified-stage-madlad-trt-memcheck"
    cpu_data, cpu_text = translation(madlad_cpu)
    cold_data, cold_text = translation(madlad_cold)
    warm_data, warm_text = translation(madlad_warm)
    mem_data, mem_text = translation(madlad_mem)
    cases.append(case(
        "madlad-translation",
        {"cpuQuantized": madlad_cpu, "rtxColdTrtFp16": madlad_cold, "rtxWarmTrtFp16": madlad_warm, "rtxMemcheckTrtFp16": madlad_mem},
        {
            "rtxCold": TEMP / "td-qualified-madlad-trt" / "trace-cold",
            "rtxWarm": TEMP / "td-qualified-madlad-trt" / "trace-warm",
            "rtxMemcheck": TEMP / "td-qualified-madlad-trt" / "trace-memcheck",
        },
        {
            "cpuStdout": TEMP / "td-qualified-madlad-cpu" / "stdout.json",
            "coldStdout": TEMP / "td-qualified-madlad-trt" / "cold-stdout.json",
            "warmStdout": TEMP / "td-qualified-madlad-trt" / "warm-stdout.json",
            "memcheckStdout": TEMP / "td-qualified-madlad-trt" / "memcheck-stdout.json",
            "memcheck": TEMP / "td-qualified-madlad-trt" / "memcheck.log",
        },
        {
            "cpuExecutionProvider": cpu_data.get("executionProvider"),
            "rtxColdExecutionProvider": cold_data.get("executionProvider"),
            "rtxWarmExecutionProvider": warm_data.get("executionProvider"),
            "rtxMemcheckExecutionProvider": mem_data.get("executionProvider"),
            "cpuSegments": cpu_text,
            "rtxSegments": cold_text,
            "rtxColdWarmIdentical": cold_text == warm_text,
            "rtxMemcheckIdentical": cold_text == mem_text,
            "cpuExactMatches": sum(a == b for a, b in zip(cpu_text, cold_text)),
            "segmentCount": len(cpu_text),
            "differentSegmentIndexes": [i for i, (a, b) in enumerate(zip(cpu_text, cold_text)) if a != b],
            "memcheckSummary": "0 errors",
            "memcheckElapsedSeconds": 1922.37,
        },
    ))

    whisper_cpu = TEMP / "td-qualified-stage-whisper-small-cpu"
    whisper_cold = TEMP / "td-qualified-stage-whisper-small-trt-cold"
    whisper_warm = TEMP / "td-qualified-stage-whisper-small-trt-warm"
    whisper_cpu_text = transcript_texts(whisper_cpu)
    whisper_cold_text = transcript_texts(whisper_cold)
    whisper_warm_text = transcript_texts(whisper_warm)
    cases.append(case(
        "whisper-small-asr",
        {"cpu": whisper_cpu, "rtxCold": whisper_cold, "rtxWarm": whisper_warm},
        {
            "rtxCold": TEMP / "td-qualified-whisper-small-trt" / "trace-cold",
            "rtxWarm": TEMP / "td-qualified-whisper-small-trt" / "trace-warm",
        },
        {
            "cpuStdout": TEMP / "td-qualified-whisper-small-cpu" / "stdout.json",
            "coldStdout": TEMP / "td-qualified-whisper-small-trt" / "cold-stdout.json",
            "warmStdout": TEMP / "td-qualified-whisper-small-trt" / "warm-stdout.json",
        },
        {
            "cpuSegments": whisper_cpu_text,
            "rtxColdSegments": whisper_cold_text,
            "rtxWarmSegments": whisper_warm_text,
            "rtxColdWarmIdentical": whisper_cold_text == whisper_warm_text,
            "cpuNormalizedWords": len(normalized_words(whisper_cpu_text)),
            "rtxNormalizedWords": len(normalized_words(whisper_warm_text)),
            "normalizedWordSequenceIdentical": normalized_words(whisper_cpu_text) == normalized_words(whisper_warm_text),
        },
    ))

    summary = {
        "date": "2026-12-23",
        "platform": "Windows",
        "gpu": "NVIDIA GeForce RTX 5070",
        "driver": "621.47",
        "provider": "TensorRT RTX EP ABI 0.5.1 cu13, runtime 1.8.1",
        "fixture": r"D:\Temp\td-qualified-smoke-en-speech-30s.wav",
        "fixtureSource": "six loops of tests/Fixtures/cloud-poc/en-speech.mp4 audio, truncated to 30 s, 16 kHz mono PCM16",
        "allocator": "default; no TRACKDUB_AUDIT_SYNC_ALLOCATOR override",
        "cases": cases,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({case["name"]: case.get("qualification", "see summary") for case in cases}, indent=2))


if __name__ == "__main__":
    main()
