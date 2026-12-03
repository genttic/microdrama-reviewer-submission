"""Editorial critic: a local LLM reads the screenplay window by window, with focused passes that mirror what
strategists actually flag (clarity, editing/pacing, performance), plus one pass for the opening hook and ending.
"""
import re
from concurrent.futures import ThreadPoolExecutor

from . import llm
from .config import LLM_WORKERS, MODEL_STRONG
from .screenplay import fmt_t, shot_text

CATEGORIES = ["Story & clarity", "Pacing & editing", "Performance", "Framing & composition", "Continuity",
              "Character consistency", "Visual defect", "Audio", "On-screen text"]

ISSUE_SCHEMA = {"type": "object", "properties": {"issues": {"type": "array", "items": {"type": "object", "properties": {
    "shot": {"type": "integer"}, "category": {"type": "string", "enum": CATEGORIES},
    "problem": {"type": "string"}, "fix": {"type": "string"},
    "severity": {"type": "string", "enum": ["critical", "minor"]},
    "confidence": {"type": "integer", "minimum": 1, "maximum": 5}},
    "required": ["shot", "category", "problem", "fix", "severity", "confidence"]}}}, "required": ["issues"]}

SYSTEM = """You are a senior content strategist for vertical microdramas (1-3 minute episodes for the phone, built from AI-generated shots). You review the editor's cut shot by shot and write the notes the editor must act on before release. Every shot must do a job: move the story, show an emotion, or make the situation clear. Viewers watch on a phone, once, fast.

You receive a SCREENPLAY of the cut reconstructed by tools: per shot its timecode, duration, framing, camera angle, what is visible, the dialogue heard over it, and measured delivery. Trust these facts; do not invent things that are not in them.

How strategists write notes (examples of the kind of problems that matter):
- "this frame is too long, gets boring to watch" / "this whole scene is slow, needs to move faster"
- "this frame does not communicate anything, unnecessary"
- "what box? they are just walking in the hallway" (dialogue refers to something the picture never shows)
- "when she says this line, show what she means - make her point at the door"
- "not clear what is happening here" / "what's this???" (a shot or insert nobody can read)
- "whose camera is filming here? it was never established"
- "two wide shots in a row, not clear who we follow" / "many back-of-head shots, they don't add to the story"
- "moving from the reaction too fast" / "frame does not land well, too fast"
- "not sure about this emotion, she should be more annoyed" / "no emotion" / "she should sound more angry"
- "choppy transition from the previous frame"
- "ending is too weak, it needs a stronger cliffhanger"
Write each note like these examples: short and concrete. "problem" is at most 15 words naming what is wrong in this shot; "fix" is at most 12 words saying what to change. Only flag real problems a strategist would ask the editor to change; skip shots that work."""

PASSES = {
    "clarity": """Review shots {first}-{last} for STORY CLARITY. For each shot ask: would a first-time viewer understand what is happening, where, and why? Flag:
- dialogue that mentions an object, place, person or event the picture does not show (or shows only later);
- shots or inserts whose subject cannot be read (unclear objects, hands of unknown people, odd angles);
- unclear geography: which room, which door, where characters are relative to each other, sudden entrances;
- point-of-view or camera footage whose source is never established (whose camera/monitor is this?);
- story logic breaks: actions with no visible cause, characters doing something that contradicts the situation;
- character introductions where we do not see who is introduced.""",
    "editing": """Review shots {first}-{last} for EDITING AND PACING. Flag:
- shots that add nothing (no new information, emotion or action) and should be cut;
- shots that hold too long for what they show, and stretches that feel slow;
- shots too short to register, and cuts away from a reaction too fast;
- abrupt or confusing transitions and scene changes;
- missing coverage: a beat that needs a close-up, a reaction shot, or an establishing shot;
- repetitive framing (wide after wide, back-of-head shots, nothing in the centre of the frame), dialogue scenes shot only from the side.""",
    "performance": """Review shots {first}-{last} for PERFORMANCE. Using the visible expressions and actions, the measured delivery of each line and how it sounds (the "sounds <emotion> <intensity>/5" tag from listening to the audio), flag:
- expressions or body language that do not fit the moment (too casual, too calm, no emotion, wrong emotion);
- actions that do not match the words (a line about leaving while the body language says otherwise);
- lines whose delivery does not fit the moment: e.g. a threat or confrontation that sounds calm or pleading, fear that sounds neutral, an emotional peak at intensity 1-2; too fast to follow, flat or robotic, no pauses, too quiet;
- characters standing neutrally waiting to speak instead of reacting.""",
    # one holistic pass instead of three category passes: the category passes must find a problem of their kind
    # in every window, which produces filler ("make the expression more intense")
    "all": """Review shots {first}-{last} as the senior strategist deciding what to send the editor for this stretch. Consider everything a viewer on a phone would notice: a moment that is unclear (what is this, who is this, where are we, what does the line refer to), a shot that drags or does nothing, a shot or reaction too short to register, a confusing cut or transition, an expression or line delivery (see the "sounds <emotion>" tags) that does not fit the moment, a visible AI error. Do not look for one problem of each kind: send only the notes that matter most here, and none if this stretch works.""",
}

WINDOW_PROMPT = """{bible}EPISODE SYNOPSIS (from the tools): {synopsis}

{context}SCREENPLAY, shots {first}-{last}:
{screenplay}

{task}

Return JSON {{"issues": [...]}} with AT MOST {max_notes} notes for this pass, the most important first; a strategist writes only a few notes per half minute, so keep only problems that clearly hurt the episode. shot = the shot number the note belongs to; problem + fix = one note in the strategist's style (problem first, then the change); confidence 1-5 (5 = obvious to any viewer). Return an empty list if nothing in this window needs changing for this pass."""

SYNOPSIS_PROMPT = """Here is a reconstructed screenplay of a short vertical drama episode (shot list with what is visible and the dialogue).
{screenplay}

In 4-6 sentences: what happens in this episode, who the main characters are (by look), what the core conflict or question is, and how the episode ends. Plain prose."""

HOOK_END_PROMPT = """{bible}EPISODE SYNOPSIS: {synopsis}

OPENING of the cut:
{opening}

ENDING of the cut:
{ending}

Judge two things a strategist always checks:
1) The hook: do the first ~3 seconds grab attention with a clear, intriguing image or line? If not, write a note starting "Weak opening hook:" saying what is weak and what should open the episode.
2) The ending: does the episode end on a moment that makes the viewer need the next episode (a cliffhanger or strong final beat)? If it fizzles out, write a note starting "Weak ending:" saying why.
Only report a problem if there is one. Return JSON {{"issues": [...]}} with shot = {first_id} for the hook and shot = {last_id} for the ending."""


def synopsis(shots):
    sp = "\n".join(shot_text(s, with_measures=False) for s in shots)
    return llm.chat(MODEL_STRONG, SYNOPSIS_PROMPT.format(screenplay=sp), temperature=0.2, num_ctx=16384,
                    num_predict=600).strip()


def _windows(shots, seconds=24.0, min_shots=6, overlap=1):
    """Windows of about `seconds` of screen time (at least `min_shots` shots), overlapping by one shot."""
    out, i, n = [], 0, len(shots)
    while i < n:
        j = i
        while j < n and (shots[j]["end"] - shots[i]["start"] <= seconds or j - i < min_shots):
            j += 1
        out.append((i, j))
        if j >= n:
            break
        i = max(i + 1, j - overlap)
    return out


def _to_issue(it, by_id, source, rank=0):
    sid = it.get("shot")
    s = by_id.get(sid)
    if s is None:
        return None
    problem = (it.get("problem") or "").strip().rstrip(".")
    fix = (it.get("fix") or "").strip().rstrip(".")
    if not problem:
        return None
    desc = f"{problem}; {fix[0].lower() + fix[1:]}." if fix else f"{problem}."
    # internal shot numbers mean nothing to a reader: "shot 11" -> "the shot at 0:27.0"
    desc = re.sub(r"\b[Ss]hots? (\d+)\b", lambda m: (f"the shot at {fmt_t(by_id[int(m.group(1))]['start'])}"
                                                    if int(m.group(1)) in by_id else m.group(0)), desc)
    desc = re.sub(r"\(the shot at ([0-9:.]+)\)", r"(at \1)", desc)
    desc = desc[0].upper() + desc[1:]
    if len(desc) > 220:  # keep notes to one readable sentence
        desc = desc[:220].rsplit(" ", 1)[0].rstrip(",;") + "."
    t = s["start"] + min(1.0, s["dur"] * 0.6)  # strategists mark ~60% into a shot, median 1.5 s
    if source == "hook_end" and sid == max(by_id):
        t = max(s["start"], s["end"] - 0.6)    # ending notes sit on the final frames
    category = it.get("category", "Story & clarity")
    if source == "hook_end":
        category = "Story & clarity"  # hook and cliffhanger are story notes in the brief's terms
    return {"t": round(t, 2), "shot": sid, "category": category, "description": desc,
            "severity": it.get("severity", "minor"),
            # the model's own 1-5 rating barely separates good from bad notes; its ranking within the window helps
            "confidence": round(0.5 * int(it.get("confidence", 3)) / 5 + 0.5 * max(0.2, 1.0 - 0.3 * rank), 2),
            "rank": rank, "model_conf": int(it.get("confidence", 3)),
            "source": f"critic:{source}"}


def run(shots, think=False, passes=("clarity", "editing", "performance"), bible=None, max_notes=3, sample=0):
    """sample=0 is the main, low-temperature run; sample=k>0 re-runs the same prompts at a higher temperature with
    seed k, used to measure which notes the critic raises consistently."""
    temperature, seed = (0.3, None) if sample == 0 else (0.8, sample)
    by_id = {s["id"]: s for s in shots}
    syn = llm.safe(synopsis, default="", label="synopsis")(shots)
    bible = (f"SERIES BIBLE (house rules for this show; flag scenes that break them, e.g. a character acting against "
             f"their established persona):\n{bible}\n\n") if bible else ""
    jobs = []
    for a, b in _windows(shots):
        win = shots[a:b]
        ctx = ""
        if a > 0:
            prev = shots[max(0, a - 3):a]
            ctx = "PREVIOUS SHOTS (context only, do not review):\n" + "\n".join(
                f"SHOT {s['id']} [{fmt_t(s['start'])}] {s['summary']}" for s in prev) + "\n\n"
        sp = "\n".join(shot_text(s) for s in win)
        for p in passes:
            task = PASSES[p].format(first=win[0]["id"], last=win[-1]["id"])
            jobs.append((p, WINDOW_PROMPT.format(bible=bible, synopsis=syn, context=ctx, first=win[0]["id"],
                                                 last=win[-1]["id"], screenplay=sp, task=task, max_notes=max_notes)))
    opening = "\n".join(shot_text(s) for s in shots if s["start"] < 6.0)
    ending = "\n".join(shot_text(s) for s in shots if s["end"] > shots[-1]["end"] - 12.0)
    jobs.append(("hook_end", HOOK_END_PROMPT.format(bible=bible, synopsis=syn, opening=opening, ending=ending,
                                                    first_id=shots[0]["id"], last_id=shots[-1]["id"])))

    def call(job):
        name, prompt = job
        res = llm.chat(MODEL_STRONG, prompt, system=SYSTEM, schema=ISSUE_SCHEMA, think=think, temperature=temperature,
                       num_ctx=12288, num_predict=2500, seed=seed)
        items = (res or {}).get("issues", [])[:max_notes if name != "hook_end" else 2]
        return [_to_issue(it, by_id, name, rank) for rank, it in enumerate(items)]

    out = []
    with ThreadPoolExecutor(max(1, LLM_WORKERS - 1)) as ex:
        for res in ex.map(llm.safe(call, default=[], label="critic window"), jobs):
            out += [r for r in res if r]
    return out, syn
