"""Generate an isolated-word timing control; no candidate alignment is used."""
import argparse
import array
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import wave

WORDS = "the train leaves at noon please bring the blue bag".split()
RATE = 16000
COMMAND_TIMEOUT_SECONDS = 30
GAPS = [3200, 2400, 4000, 2400, 5600, 3200, 2400, 3200, 2400, 4800]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--espeak", default="espeak-ng")
    p.add_argument("--ffmpeg", default="ffmpeg")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        generate(args)
    except BaseException:
        shutil.rmtree(args.output)
        raise


def generate(args):
    speech = array.array("h", [0] * 4800)
    labels = []
    for i, (word, gap) in enumerate(zip(WORDS, GAPS)):
        raw = args.output / f"word-{i:02d}.wav"
        subprocess.run([args.espeak, "-v", "en-us", "-s", "150", "-w", str(raw), word], check=True, timeout=COMMAND_TIMEOUT_SECONDS)
        pcm = subprocess.run([args.ffmpeg, "-nostdin", "-v", "error", "-i", str(raw), "-ar", str(RATE), "-ac", "1", "-f", "s16le", "-"], check=True, capture_output=True, timeout=COMMAND_TIMEOUT_SECONDS).stdout
        samples = array.array("h")
        samples.frombytes(pcm)
        if sys.byteorder != "little":
            samples.byteswap()
        peak = max((abs(x) for x in samples), default=0)
        if not peak:
            raise RuntimeError(f"Empty or silent synthesis for word {word!r}")
        # Define reproducible active-word interval using a -40 dB peak-relative
        # sample threshold. This is an acoustic control, not a human phoneme label.
        indices = [i for i, v in enumerate(samples) if abs(v) >= peak * .01]
        begin, end = indices[0], indices[-1] + 1
        word_samples = samples[begin:end]
        start = len(speech)
        speech.extend(word_samples)
        labels.append({"text": word, "startSample": start, "endSample": len(speech),
                       "sourcePcmSha256": hashlib.sha256(pcm).hexdigest(),
                       "trimStartSample": begin, "trimEndSample": end})
        speech.extend([0] * gap)
    if sys.byteorder != "little":
        speech.byteswap()
    wav = args.output / "controlled-en-words.wav"
    with wave.open(str(wav), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        out.writeframes(speech.tobytes())
    ref = {"schemaVersion": 1, "referenceKind": "controlled-synthetic-known-placement",
           "notNaturalHumanGold": True, "language": "en", "sampleRate": RATE,
           "fixtureSha256": hashlib.sha256(wav.read_bytes()).hexdigest(),
           "durationSamples": len(speech), "referenceText": " ".join(WORDS),
           "referencePolicy": "Separate words synthesized, converted to 16 kHz PCM16, trimmed at first and last sample >= 1% absolute peak; placed at known sample offsets with exact digital silence. End exclusive.",
           "espeakVersion": subprocess.run([args.espeak, "--version"], capture_output=True, text=True, check=True, timeout=COMMAND_TIMEOUT_SECONDS).stdout.strip().splitlines()[0].split("Data at:", 1)[0].rstrip(),
           "ffmpegVersion": subprocess.run([args.ffmpeg, "-version"], capture_output=True, text=True, check=True, timeout=COMMAND_TIMEOUT_SECONDS).stdout.splitlines()[0],
           "words": labels}
    (args.output / "reference.json").write_text(json.dumps(ref, indent=2) + "\n", encoding="utf-8")
    (args.output / "transcript.txt").write_text(ref["referenceText"], encoding="utf-8")
    print(json.dumps({"fixtureSha256": ref["fixtureSha256"], "durationSeconds": len(speech)/RATE, "words":len(labels)}))


if __name__ == "__main__":
    main()