"""Second look before a note is kept: the vision model sees the frames of the shot the note is about plus the
screenplay around it, and judges whether the note is accurate and worth an editor's time."""
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from . import llm
from .config import LLM_WORKERS, MODEL_STRONG
from .screenplay import fmt_t, shot_text

SCHEMA = {"type": "object", "properties": {
    "accurate": {"type": "boolean"}, "worth_fixing": {"type": "integer", "minimum": 1, "maximum": 5},
    "reason": {"type": "string"}}, "required": ["accurate", "worth_fixing", "reason"]}

PROMPT = """You check draft notes before they go to the editor of a vertical AI-generated drama episode.

Screenplay around the moment (reconstructed by tools):
{context}

The images are frames from shot {sid} ({roles}).
Draft note at {tc} [{category}]: "{note}"

accurate: is the note consistent with what the frames and the screenplay actually show and say? false if it describes something that is not there, misreads the shot, or blames the wrong shot.
worth_fixing: 1-5, how strongly an experienced content strategist would ask the editor to change this (5 = clearly hurts the episode for viewers; 1 = nitpick, matter of taste or generic advice)."""


def _img(path, long_side=768):
    im = Image.open(path).convert("RGB")
    s = long_side / max(im.size)
    im = im.resize((int(im.width * s), int(im.height * s)), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return buf.getvalue()


def verify(cands, shots, run_dir, sources=("critic:",)):
    """Re-score candidates from the given sources; others pass through unchanged."""
    by_id = {s["id"]: s for s in shots}
    idx = {s["id"]: i for i, s in enumerate(shots)}
    todo = [c for c in cands if c["source"].startswith(sources) and c.get("shot") in by_id]

    def call(c):
        s = by_id[c["shot"]]
        i = idx[c["shot"]]
        ctx = "\n".join(shot_text(x) for x in shots[max(0, i - 2):i + 3])
        kfs = s["keyframes"]
        pick = kfs if len(kfs) <= 3 else [kfs[0], kfs[len(kfs) // 2], kfs[-1]]
        res = llm.chat(MODEL_STRONG, PROMPT.format(context=ctx, sid=s["id"], roles=", ".join(f"@{k['t']:.1f}s" for k in pick),
                                                   tc=fmt_t(c["t"]), category=c["category"], note=c["description"]),
                       media=[_img(Path(run_dir) / k["path"]) for k in pick], schema=SCHEMA, temperature=0.0,
                       num_ctx=8192, num_predict=300)
        return c, res or {}

    with ThreadPoolExecutor(max(1, LLM_WORKERS - 1)) as ex:
        for c, res in ex.map(call, todo):
            c["verify"] = res
            if not res:
                continue
            if not res.get("accurate", True):
                c["confidence"] = round(c["confidence"] * 0.3, 2)
            else:
                w = int(res.get("worth_fixing", 3))
                c["confidence"] = round(0.5 * c["confidence"] + 0.5 * (w / 5), 2)
    return cands
