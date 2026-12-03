"""Chief-strategist pass: pick the notes worth sending from all draft notes of an episode.

Pointwise confidence from a small model does not separate useful notes from noise (it rates almost everything
4-5/5). Comparing all drafts side by side does better: one call sees every de-duplicated draft in time order and
keeps the ones a senior strategist would actually send, most important first."""
from . import llm
from .config import MODEL_STRONG
from .screenplay import fmt_t

SCHEMA = {"type": "object", "properties": {"keep": {"type": "array", "items": {"type": "integer"}}},
          "required": ["keep"]}

PROMPT = """{bible}EPISODE SYNOPSIS: {synopsis}

Below are draft notes on one cut of this vertical microdrama episode ({duration}), produced by several automatic checks. Many are noise: generic advice, nitpicks, matters of taste, or things the checks misread. Your job as the senior content strategist: choose the notes you would actually send to the editor.

Keep notes that point at concrete, visible or audible problems a viewer would notice on a phone: something unclear or confusing (what is this? who is this? where are we? what does the line refer to?), a shot that does nothing or drags, a shot or reaction too short to register, an abrupt transition, a performance or delivery that does not fit the moment, a character who looks different, a continuity break, an obvious AI artifact, unreadable text, an inaudible line, a weak hook or ending.
Drop generic notes that could apply to any shot, duplicates of a kept note, and notes about minor polish.
Keep at most {k} notes. Return their numbers, most important first.

DRAFT NOTES:
{notes}"""


def select(cands, shots, synopsis, duration, k=None, bible=None):
    if not cands:
        return []
    k = k or max(10, round(8 * duration / 60))
    by_id = {s["id"]: s for s in shots}
    order = sorted(range(len(cands)), key=lambda i: cands[i]["t"])
    lines = []
    for n, i in enumerate(order, 1):
        c = cands[i]
        s = by_id.get(c.get("shot"))
        ctx = f" [shot: {s['summary'][:90]}]" if s else ""
        lines.append(f"{n}. {fmt_t(c['t'])} ({c['category']}) {c['description']}{ctx}")
    btxt = f"SERIES BIBLE:\n{bible}\n\n" if bible else ""
    res = llm.chat(MODEL_STRONG, PROMPT.format(bible=btxt, synopsis=synopsis or "(none)",
                                               duration=fmt_t(duration), k=k, notes="\n".join(lines)),
                   schema=SCHEMA, temperature=0.0, num_ctx=32768, num_predict=600)
    keep = []
    for n in (res or {}).get("keep", []):
        if isinstance(n, int) and 1 <= n <= len(order) and order[n - 1] not in keep:
            keep.append(order[n - 1])
    return [cands[i] for i in keep[:k]]
