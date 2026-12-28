"""Developer-only CPU API smoke for candidates that do not use WhisperPipeline."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import wave

import numpy as np
import openvino as ov
import openvino_genai as genai


def source_audio(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
            raise ValueError("Expected mono 16-bit 16 kHz PCM")
        data = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32)
    if not data.size:
        raise ValueError("Empty input")
    return (data / 32768).tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--mode", choices=["qwen-asr", "qwen-translation", "kokoro"], required=True)
    p.add_argument("--fixture", type=Path)
    args = p.parse_args()
    result = {
        "runtimeVersion": ov.__version__, "genaiVersion": genai.__version__,
        "device": "CPU", "deviceName": ov.Core().get_property("CPU", "FULL_DEVICE_NAME"),
        "executionVerificationLevel": "SelectedDeviceOnly", "mode": args.mode,
    }
    start = time.perf_counter()
    if args.mode == "qwen-asr":
        if args.fixture is None:
            p.error("qwen-asr requires --fixture")
        audio = source_audio(args.fixture)
        result["fixtureSha256"] = hashlib.sha256(args.fixture.read_bytes()).hexdigest()
        pipe = genai.ASRPipeline(args.model_dir, "CPU")
        ready = time.perf_counter()
        decoded = pipe.generate(audio, max_new_tokens=256, language="English")
        text = decoded.texts[0].strip()
        if not text:
            raise ValueError("Empty transcription")
        result.update(text=text, timestamps=None, reference="The train leaves at noon. Please bring the blue bag. We will meet near the station.")
    elif args.mode == "qwen-translation":
        pipe = genai.LLMPipeline(args.model_dir, "CPU")
        ready = time.perf_counter()
        prompt = "Translate the English sentence into Spanish. Output only the translation: The train leaves at noon."
        formatted = pipe.get_tokenizer().apply_chat_template(
            [{"role": "user", "content": prompt}], True, extra_context={"enable_thinking": False}
        )
        if not formatted.endswith("<think>\n\n</think>\n\n"):
            raise ValueError("Pinned tokenizer did not render the non-thinking prompt")
        decoded = pipe.generate(formatted, max_new_tokens=32, do_sample=False, apply_chat_template=False)
        text = decoded.texts[0].strip() if hasattr(decoded, "texts") else str(decoded).strip()
        if not text:
            raise ValueError("Empty translation")
        result.update(text=text, input=prompt, reference="El tren sale al mediodía.",
                      translationExact=text.casefold().rstrip(".") == "el tren sale al mediodía",
                      nonThinkingTemplate=True, applyChatTemplate=False)
    else:
        pipe = genai.Text2SpeechPipeline(args.model_dir, "CPU")
        shape = tuple(pipe.get_speaker_embedding_shape())
        embedding = np.fromfile(args.model_dir / "voices/af_heart.bin", dtype="<f4").reshape(shape)
        ready = time.perf_counter()
        speech = pipe.generate("The train leaves at noon.", ov.Tensor(embedding), language="en-us")
        waveform = np.asarray(speech.speeches[0].data)
        if not waveform.size or not np.isfinite(waveform).all() or not np.any(waveform):
            raise ValueError("Empty or invalid generated waveform")
        result.update(samples=int(waveform.size), sampleRate=int(speech.output_sample_rate),
                      peak=float(np.max(np.abs(waveform))), voice="af_heart")
    result.update(initMs=(ready-start)*1000, inferenceMs=(time.perf_counter()-ready)*1000)
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
