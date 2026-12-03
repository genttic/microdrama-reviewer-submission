"""Local LLM judge: does an AI issue identify the same problem as a strategist note?

For each strategist note, the AI issues within +-WINDOW seconds are shown to the judge, which picks the ones that
point at the same underlying problem (wording and proposed fix may differ). Results are cached on disk.
"""
from reviewer import llm
from reviewer.config import MODEL_STRONG

WINDOW = 5.0

SYSTEM = ("You grade an AI video reviewer against a human content strategist's notes on a short vertical drama "
          "episode. Strategist notes are informal, sometimes a single word, and often phrased as a fix. Judge "
          "whether an AI note identifies the SAME underlying problem at the same moment, not whether the wording "
          "or the suggested fix matches.")

PROMPT = """Strategist note at {tg}: "{note}"{replies}

AI notes near that moment:
{cands}

Which AI notes identify the same problem as the strategist note? Rules:
- Same problem = same concern about the same thing. Examples that MATCH: "what box?" vs "the dialogue mentions a box that is never shown"; "make her sound more angry" vs "her delivery is too flat for a confrontation"; "this frame is too long" vs "the shot lingers with nothing happening"; "this frame does not communicate anything" vs "the shot adds no new information; cut it".
- Do NOT match when only the category is similar but the specific concern differs (e.g. strategist says the hand is distorted, AI says the lighting changed), or when the AI note is so generic it would fit any shot.
Return JSON: {{"matches": [list of AI note numbers], "reason": "short"}}"""

SCHEMA = {"type": "object", "properties": {"matches": {"type": "array", "items": {"type": "integer"}},
                                           "reason": {"type": "string"}}, "required": ["matches", "reason"]}


def fmt_t(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def judge_note(note, candidates):
    """candidates: list of (pred_index, pred). Returns list of pred_index judged to match."""
    if not candidates:
        return []
    lines = []
    for k, (_, p) in enumerate(candidates, 1):
        lines.append(f"[{k}] at {fmt_t(p['t'])} ({p['category']}): {p['description']}")
    replies = ""
    if note.get("replies"):
        replies = "\n(Thread reply: " + " / ".join(note["replies"]) + ")"
    prompt = PROMPT.format(tg=fmt_t(note["time"]), note=note["text"].strip(), replies=replies, cands="\n".join(lines))
    res = llm.chat(MODEL_STRONG, prompt, system=SYSTEM, schema=SCHEMA, temperature=0.0, num_ctx=4096, num_predict=300)
    picks = (res or {}).get("matches", []) if isinstance(res, dict) else []
    return [candidates[k - 1][0] for k in picks if isinstance(k, int) and 1 <= k <= len(candidates)]


def match(notes, preds, window=WINDOW, max_cands=8):
    """Returns (pairs, judged) where pairs is a one-to-one assignment [(note_i, pred_i)] (closest time first)
    and judged maps note_i -> list of all judged-matching pred indices (many-to-one, lenient)."""
    judged = {}
    for i, n in enumerate(notes):
        cands = [(j, p) for j, p in enumerate(preds) if abs(p["t"] - n["time"]) <= window]
        cands.sort(key=lambda jp: abs(jp[1]["t"] - n["time"]))
        judged[i] = judge_note(n, cands[:max_cands])
    edges = sorted(((abs(preds[j]["t"] - notes[i]["time"]), i, j) for i, js in judged.items() for j in js))
    used_n, used_p, pairs = set(), set(), []
    for _, i, j in edges:
        if i in used_n or j in used_p:
            continue
        used_n.add(i); used_p.add(j)
        pairs.append((i, j))
    return pairs, judged
