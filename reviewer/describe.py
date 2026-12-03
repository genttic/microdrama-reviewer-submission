"""Per-shot visual description with a local vision model: the 'eyes' of the editorial review.

Each shot is shown as its own keyframes (start / middle / end, more for long shots) with the dialogue heard over
it, and the model fills a fixed schema. A small model answers narrow questions about a few frames far better
than it watches a whole episode.
"""
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from . import llm
from .config import LLM_WORKERS, MODEL_FAST

SHOT_SIZES = ["extreme_close_up", "close_up", "medium_close_up", "medium", "medium_wide", "wide", "extreme_wide", "insert"]
SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "shot_size": {"type": "string", "enum": SHOT_SIZES},
        "angle": {"type": "string", "enum": ["front", "three_quarter", "profile", "back", "over_shoulder", "pov",
                                              "top_down", "low_angle", "high_angle"]},
        "camera_source": {"type": "string", "enum": ["cinematic", "handheld_in_scene", "fixed_camera",
                                                      "screen_or_monitor", "phone_screen"]},
        "people": {"type": "array", "items": {"type": "object", "properties": {
            "who": {"type": "string"}, "facing": {"type": "string", "enum": ["camera", "side", "away", "not_visible"]},
            "expression": {"type": "string"}}, "required": ["who", "facing", "expression"]}},
        "location": {"type": "string"},
        "lighting": {"type": "string"},
        "objects": {"type": "array", "items": {"type": "string"}},
        "on_screen_text": {"type": "string"},
        "text_readable": {"type": "boolean"},
        "action": {"type": "string"},
        "clarity": {"type": "string", "enum": ["clear", "somewhat_clear", "unclear"]},
        "clarity_reason": {"type": "string"},
    },
    "required": ["summary", "shot_size", "angle", "camera_source", "people", "location", "lighting",
                 "objects", "on_screen_text", "text_readable", "action", "clarity", "clarity_reason"],
}

SYSTEM = ("You are a precise assistant to a film editor reviewing vertical (9:16) AI-generated drama episodes for "
          "the phone. You describe only what is actually visible in the frames. You never invent story context.")

PROMPT = """These {n} frames are from ONE shot (shot {sid}) of the episode, in time order: {roles}.
The shot lasts {dur:.1f}s ({start:.1f}s to {end:.1f}s).
Dialogue heard during this shot (speaker may be off-screen or voice-over): {dialogue}
Previous shot: {prev}

Fill the JSON fields:
- summary: one sentence - who does what, where (describe people by look, e.g. "blonde woman in glasses").
- shot_size: how much of the person/subject fills the frame ("insert" = close detail of an object or body part).
- angle: camera angle on the main subject ("back" = we see the back of the person / back of the head).
- camera_source: cinematic film camera, a handheld camera operated by someone in the scene, a fixed/surveillance camera, footage shown on a screen/monitor, or a phone screen.
- people: everyone visible; facing = toward camera, side/profile, away from camera, or face not visible.
- location, lighting (time of day / light quality), objects (props that matter).
- on_screen_text: any captions, titles or readable text in the image ("" if none); text_readable: could a viewer read it on a phone?
- action: what visibly happens or changes during the shot ("nothing" if static).
- clarity: would a first-time viewer instantly understand what this shot shows and why? clarity_reason: short reason."""


def img_bytes(path, long_side=768):
    im = Image.open(path).convert("RGB")
    s = long_side / max(im.size)
    if s < 1:
        im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return buf.getvalue()


def shot_dialogue(perc, shot):
    aud = perc.get("audio")
    if not aud:
        return []
    out = []
    for w in aud["words"]:
        mid = (w["s"] + w["e"]) / 2
        if shot["start"] <= mid < shot["end"]:
            out.append(w["w"])
    return " ".join(out)


def describe_shot(perc, run_dir, shot, prev_summary, model=MODEL_FAST):
    kfs = shot["keyframes"]
    if len(kfs) > 5:
        step = (len(kfs) - 1) / 4
        kfs = [kfs[round(i * step)] for i in range(5)]
    roles = ", ".join(f"{kf['role']} @{kf['t']:.1f}s" for kf in kfs)
    dialogue = shot_dialogue(perc, shot)
    prompt = PROMPT.format(n=len(kfs), sid=shot["id"], roles=roles, dur=shot["dur"], start=shot["start"], end=shot["end"],
                           dialogue=f'"{dialogue}"' if dialogue else "none", prev=prev_summary or "none (first shot)")
    media = [img_bytes(Path(run_dir) / kf["path"]) for kf in kfs]
    res = llm.chat(model, prompt, media=media, system=SYSTEM, schema=SCHEMA, temperature=0.1, num_ctx=8192, num_predict=900)
    return res or {}


def describe_all(perc, run_dir, progress=lambda f: None, model=MODEL_FAST):
    """Two passes: first without previous-shot context (parallel), then nothing else - the previous shot's
    summary comes from the first pass, so every call can run in parallel."""
    shots = perc["shots"]
    # pass 1: summaries without context, used as 'previous shot' context for pass 2 (cached, cheap to redo)
    results = [None] * len(shots)

    describe_safe = llm.safe(describe_shot, default={}, label="shot description")

    def run(i, prev):
        results[i] = describe_safe(perc, run_dir, shots[i], prev, model) or {}
        return i

    with ThreadPoolExecutor(LLM_WORKERS) as ex:
        done = 0
        for _ in ex.map(lambda i: run(i, None), range(len(shots))):
            done += 1
            progress(done / len(shots))
    return results
