"""Listen to every line: the audio-capable local model tags how each line is delivered (emotion, intensity,
naturalness). Measured numbers say how fast/loud/flat a line is; this says what it sounds like, so the editorial
critic can compare the delivery with what the scene needs ("she should sound more angry")."""
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import soundfile as sf

from . import llm
from .config import LLM_WORKERS, MODEL_FAST

EMOTIONS = ["neutral", "calm", "warm", "happy", "playful", "sad", "scared", "anxious", "pleading", "tense", "angry",
            "threatening", "cold", "sarcastic", "excited", "whispering"]
SCHEMA = {"type": "object", "properties": {
    "emotion": {"type": "string", "enum": EMOTIONS},
    "intensity": {"type": "integer", "minimum": 1, "maximum": 5},
    "naturalness": {"type": "string", "enum": ["natural", "slightly_synthetic", "robotic"]},
    "accent": {"type": "string"},
    "delivery": {"type": "string"}},
    "required": ["emotion", "intensity", "naturalness", "accent", "delivery"]}

PROMPT = """Listen to this line of dialogue from a drama episode. The words are: "{text}"
How is it delivered? emotion and intensity (1 = flat, 5 = very strong); naturalness (does it sound like a natural human actor, slightly synthetic, or robotic text-to-speech with even rhythm and no breaths); accent (e.g. American, British, other); delivery: a few words on tone and timing."""


def listen_all(perc, run_dir, min_words=3):
    aud = perc.get("audio") or {}
    wav = Path(run_dir) / "audio16k.wav"
    if not aud or not wav.exists():
        return {}
    samples, sr = sf.read(str(wav), dtype="float32")
    jobs = []
    for i, ln in enumerate(aud["lines"]):
        if ln["n_words"] < min_words or ln["end"] - ln["start"] < 0.6:
            continue
        a, b = max(0, int((ln["start"] - 0.15) * sr)), min(len(samples), int((ln["end"] + 0.2) * sr))
        buf = io.BytesIO()
        sf.write(buf, samples[a:b], sr, format="WAV", subtype="PCM_16")
        jobs.append((i, ln["text"], buf.getvalue()))

    def call(job):
        i, text, data = job
        res = llm.chat(MODEL_FAST, PROMPT.format(text=text), media=[data], schema=SCHEMA, temperature=0.0,
                       num_ctx=4096, num_predict=200)
        return i, res or {}

    call_safe = llm.safe(call, default=lambda job: (job[0], {}), label="line listening")
    out = {}
    with ThreadPoolExecutor(LLM_WORKERS) as ex:
        for i, res in ex.map(call_safe, jobs):
            out[i] = res
    return out
