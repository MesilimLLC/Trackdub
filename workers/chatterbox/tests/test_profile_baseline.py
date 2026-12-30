"""Stdlib-only tests for the Chatterbox baseline harness."""

import base64
import json
from pathlib import Path
import sys
import wave


BENCHMARKS = Path(__file__).resolve().parent.parent / "benchmarks"
sys.path.insert(0, str(BENCHMARKS))

import profile_baseline
import render_report


def test_percentile_uses_nearest_rank():
    values = [float(value) for value in range(1, 101)]
    assert profile_baseline.percentile(values, 0.50) == 50.0
    assert profile_baseline.percentile(values, 0.95) == 95.0
    assert profile_baseline.percentile([], 0.95) is None


def test_text_envelope_uses_utf8_byte_count():
    envelope = profile_baseline.text_envelope("h\u00e9llo")
    raw = base64.b64decode(envelope["data"])
    assert envelope["dtype"] == "utf8"
    assert envelope["shape"] == [len(raw)] == [6]
    assert raw.decode("utf-8") == "h\u00e9llo"


def test_validate_audio_checks_int16_payload():
    pcm = b"\x01\x00\x02\x00"
    response = {
        "status": "ok",
        "sampleRate": 24000,
        "outputs": {
            "audio": {
                "dtype": "int16",
                "shape": [2],
                "data": base64.b64encode(pcm).decode("ascii"),
            }
        },
    }
    assert profile_baseline.validate_audio(response) == (2, 24000)


def test_materialize_prompt_repeats_pcm_frames(tmp_path):
    source = tmp_path / "source.wav"
    with wave.open(str(source), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(24000)
        writer.writeframes(b"\x01\x00\x02\x00")

    spec = {"id": "twice", "path": str(source), "repeat": 2}
    original_root = profile_baseline.REPO_ROOT
    profile_baseline.REPO_ROOT = tmp_path
    try:
        destination = profile_baseline.materialize_prompt(spec, tmp_path / "out")
    finally:
        profile_baseline.REPO_ROOT = original_root

    assert destination == tmp_path / "out" / "twice.wav"
    with wave.open(str(destination), "rb") as reader:
        assert reader.getnframes() == 4
        assert reader.readframes(4) == b"\x01\x00\x02\x00\x01\x00\x02\x00"


def test_checked_in_fixtures_have_three_text_lengths_and_prompt_variants():
    fixtures = json.loads((BENCHMARKS / "fixtures.json").read_text(encoding="utf-8"))
    assert [item["id"] for item in fixtures["textFixtures"]] == ["short", "typical", "long"]
    assert [item["id"] for item in fixtures["voicePrompts"]] == [
        "default",
        "espeak-short",
        "espeak-long",
    ]


def test_report_formatters_keep_units_explicit():
    assert render_report.ms(12.5) == "12.5 ms"
    assert render_report.ms(1500) == "1.50 s"
    assert render_report.mib(512) == "512.0 MiB"
    assert render_report.mib(2048) == "2.00 GiB"
    assert render_report.pct(25, 200) == "12.50%"