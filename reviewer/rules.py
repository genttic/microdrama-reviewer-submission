"""Deterministic detectors over the measured timeline. Each returns candidate issues with a confidence.

These encode recurring strategist notes that are really measurements: shot length, framing sequences, who faces
the camera, title cards, and how lines are delivered (level, speed, pauses).
"""
import re

from .screenplay import fmt_t

WIDE = {"wide", "extreme_wide", "medium_wide"}
# "ELIAS VALE - FIELD LEAD / HOST": a capitalised name, a dash or bar, then a role (not scene signage)
TITLE_RE = re.compile(r"^\s*[A-Z][A-Za-z'\.]+(?:\s+[A-Z][A-Za-z'\.]+){1,2}\s*[-–—|]\s*\S")


def _issue(t, shot, category, description, confidence, source, severity="minor"):
    return {"t": round(float(t), 2), "shot": shot, "category": category, "description": description,
            "severity": severity, "confidence": round(confidence, 2), "source": f"rule:{source}"}


def _is_back(s):
    if s["angle"] == "back":
        return True
    ppl = s["people"]
    return bool(ppl) and s["frontal_faces"] == 0 and all(p.get("facing") in ("away", "not_visible") for p in ppl)


def wide_runs(shots):
    out, i = [], 0
    while i < len(shots) - 1:
        a, b = shots[i], shots[i + 1]
        if a["scale"] in WIDE and b["scale"] in WIDE and not (a["black"] or b["black"]):
            out.append(_issue(b["start"] + min(0.8, b["dur"] / 2), b["id"], "Framing & composition",
                              f"Two wide shots in a row ({fmt_t(a['start'])} and {fmt_t(b['start'])}): faces are too "
                              "small to read and there is no clear subject; make one of them a closer shot.", 0.55, "wide_run"))
            i += 2
        else:
            i += 1
    return out


def short_shots(shots):
    out = []
    for i, s in enumerate(shots):
        if s["black"] or s["dur"] >= 0.7 or i == 0:
            continue
        prev_short = i > 0 and shots[i - 1]["dur"] < 0.8
        next_short = i + 1 < len(shots) and shots[i + 1]["dur"] < 0.8
        if prev_short and next_short:
            continue  # part of a rapid run, handled by rapid_runs
        if s["scale"] in ("close_up", "extreme_close_up", "medium_close_up") and s["n_faces"]:
            d = f"Reaction shot lasts only {s['dur']:.1f}s, too short for the emotion to land; hold it longer."
        else:
            d = f"Shot is on screen for only {s['dur']:.1f}s, too short to register what it shows."
        out.append(_issue(s["end"] - 0.05, s["id"], "Pacing & editing", d, 0.5, "short_shot"))
    return out


def rapid_runs(shots):
    out, i = [], 0
    while i < len(shots):
        j = i
        while j < len(shots) and shots[j]["dur"] < 1.0 and not shots[j]["black"]:
            j += 1
        if j - i >= 3:
            total = shots[j - 1]["end"] - shots[i]["start"]
            out.append(_issue(shots[j - 1]["end"], shots[j - 1]["id"], "Pacing & editing",
                              f"{j - i} very short shots in a row ({total:.1f}s) flash past; nothing registers. Use fewer, "
                              "longer and clearer shots.", 0.5, "rapid_run"))
            i = j
        else:
            i += 1
    return out


def long_static(shots, min_dur=5.5):
    out = []
    for s in shots:
        if s["black"] or s["dur"] < min_dur:
            continue
        static = s["motion"] < 0.007 or s["still_frac"] > 0.5
        if static:
            out.append(_issue(s["start"] + min(4.0, s["dur"] * 0.5), s["id"], "Pacing & editing",
                              f"Shot holds for {s['dur']:.0f}s with little movement or change; it drags. Trim it or "
                              "cut in a closer angle.", 0.45 + min(0.3, (s["dur"] - min_dur) / 20), "long_static"))
    return out


def back_runs(shots):
    out, i = [], 0
    while i < len(shots):
        window = shots[i:i + 5]
        backs = [s for s in window if _is_back(s) and not s["black"]]
        if len(backs) >= 3:
            s = backs[2]
            out.append(_issue(s["start"] + min(1.0, s["dur"] / 2), s["id"], "Framing & composition",
                              "Several shots close together show the characters from behind; we lose their faces and "
                              "reactions and the shots add little. Favour frontal angles.", 0.5, "back_run"))
            i += 5
        else:
            i += 1
    return out


def front_back_flip(shots):
    out = []
    for a, b in zip(shots, shots[1:]):
        if a["dur"] < 1.0 and a["angle"] in ("front", "three_quarter") and _is_back(b):
            out.append(_issue(b["start"], b["id"], "Pacing & editing",
                              f"The camera jumps from a {a['dur']:.1f}s front angle straight to a back angle; the front "
                              "shot is too short to register. Hold it longer or drop it.", 0.55, "angle_flip"))
    return out


def titles(shots):
    out = []
    titled = [s for s in shots if s["text"] and TITLE_RE.search(s["text"])]
    for s in titled:
        facing_away = bool(s["people"]) and all(p.get("facing") in ("away", "not_visible") for p in s["people"])
        if len(s["people"]) >= 2 or s["n_faces"] >= 2:
            out.append(_issue(s["start"] + min(1.2, s["dur"] / 2), s["id"], "Story & clarity",
                              f"The title \"{s['text'][:40]}\" appears while two people are on screen; it is not clear "
                              "which one is being introduced.", 0.55, "title_two_people"))
        elif s["max_face_h"] is None or s["max_face_h"] < 0.08 or facing_away:
            out.append(_issue(s["start"] + min(1.2, s["dur"] / 2), s["id"], "Story & clarity",
                              f"The title \"{s['text'][:40]}\" introduces a character we cannot see properly (face too "
                              "small or turned away); introduce them in a closer shot.", 0.55, "title_no_face"))
    longest = max(titled, key=lambda s: len(s["text"]), default=None)
    if longest is not None and len(longest["text"]) > 24:
        out.append(_issue(longest["start"] + 0.3, longest["id"], "On-screen text",
                          "Name and role are set as one long line at the same size; it reads poorly on a phone. Make the "
                          "name larger than the role and split them onto two lines.", 0.45, "title_design"))
    return out


def unclear_shots(shots, max_issues=4):
    out = []
    for s in shots:
        if s["black"] or len(out) >= max_issues:
            continue
        if s["clarity"] == "unclear" and s["frontal_faces"] == 0:
            what = "close-up insert" if s["scale"] == "insert" else "shot"
            reason = re.split(r"[.;,]| and | which | making ", s["clarity_reason"].strip())[0].strip()
            reason = reason[0].lower() + reason[1:] if reason else "no context for what it shows"
            out.append(_issue(s["start"] + min(0.6, s["dur"] / 2), s["id"], "Story & clarity",
                              f"Unclear {what} ({reason[:90]}); establish what we are looking at or cut it.",
                              0.55, "unclear_shot"))
        elif s["scale"] == "insert" and s["dur"] < 1.5 and s["clarity"] == "somewhat_clear":
            out.append(_issue(s["start"] + min(0.6, s["dur"] / 2), s["id"], "Story & clarity",
                              "Brief close-up insert without context; it is not clear what this shows or whose hands "
                              "these are.", 0.4, "unclear_insert"))
    return out


def illegible_text(shots):
    """Diegetic text (phone screens, letters, signs) the viewer is meant to read but cannot."""
    out = []
    for s in shots:
        if s["black"] or not s["text"] or TITLE_RE.search(s["text"]) or s["text_readable"] is not False:
            continue
        out.append(_issue(s["start"] + min(1.0, s["dur"] * 0.6), s["id"], "On-screen text",
                          f"We can't properly read the on-screen text (\"{s['text'][:40]}\"); use a closer, steadier "
                          "insert so it is legible on a phone.", 0.5, "illegible_text"))
    return out


def vo_over_black(shots):
    out = []
    for i, s in enumerate(shots):
        if not s["black"] or i == len(shots) - 1 or s["dur"] < 1.2:
            continue
        words = sum(ln["n_words"] for ln in s["lines"])
        if words >= 4:
            out.append(_issue(s["start"] + min(1.0, s["dur"] * 0.6), s["id"], "Story & clarity",
                              f"Voice-over plays over {s['dur']:.1f}s of black screen; the line doesn't land without "
                              "an image. Show the moment it refers to or tighten it.", 0.45, "vo_over_black"))
    return out


def quiet_lines(shots):
    out, seen = [], set()
    for s in shots:
        for ln in s["lines"]:
            if ln["idx"] in seen:
                continue
            seen.add(ln["idx"])
            if ln.get("rel_lufs") is not None and ln["rel_lufs"] <= -9.0 and ln["n_words"] >= 3:
                out.append(_issue(ln["start"], s["id"], "Audio",
                                  f"\"{ln['text'][:50]}\" is {abs(ln['rel_lufs']):.0f} dB quieter than the rest of the "
                                  "dialogue and hard to hear; raise it.", 0.5 + min(0.25, (-ln['rel_lufs'] - 9.0) / 20),
                                  "quiet_line"))
    return out


def fast_lines(shots):
    out, seen = [], set()
    for s in shots:
        for ln in s["lines"]:
            if ln["idx"] in seen:
                continue
            seen.add(ln["idx"])
            if ln["n_words"] >= 8 and ln["words_per_s"] >= 4.8:
                out.append(_issue(ln["start"], s["id"], "Performance",
                                  f"\"{ln['text'][:50]}\" is delivered very fast ({ln['words_per_s']:.1f} words/s); "
                                  "hard to follow without captions. Slow the delivery.", 0.45, "fast_line"))
    return out


def breathless(perc, shots):
    """Stretches of speech >= 15 words with no gap over 0.25 s: reads like text-to-speech with no beats."""
    words = (perc.get("audio") or {}).get("words", [])
    out, i = [], 0
    while i < len(words):
        j = i
        while j + 1 < len(words) and words[j + 1]["s"] - words[j]["e"] <= 0.25:
            j += 1
        n, dur = j - i + 1, words[j]["e"] - words[i]["s"]
        if n >= 24 and dur >= 6.0:
            t = words[i]["s"]
            sid = next((s["id"] for s in shots if s["start"] <= t < s["end"]), None)
            text = " ".join(w["w"] for w in words[i:i + 8])
            out.append(_issue(t, sid, "Performance",
                              f"\"{text}...\" runs {n} words without a pause; it sounds machine-read. Add beats and "
                              "breaths.", 0.45, "no_pauses"))
        i = j + 1
    return out


def level_jumps(perc, shots):
    aud = perc.get("audio")
    if not aud:
        return []
    lv, hop = aud["level_db"], aud["level_hop"]
    out = []
    for a, b in zip(shots, shots[1:]):
        k = int(b["start"] / hop)
        before = lv[max(0, k - 5):k]
        after = lv[k + 1:k + 6]
        if len(before) < 3 or len(after) < 3:
            continue
        mb, ma = sorted(before)[len(before) // 2], sorted(after)[len(after) // 2]
        if mb > -35 and ma < -65:
            out.append(_issue(b["start"], b["id"], "Audio", "Sound drops out abruptly at the cut; smooth the audio "
                              "transition.", 0.45, "audio_dropout"))
        elif abs(ma - mb) >= 26 and min(ma, mb) > -45:
            out.append(_issue(b["start"], b["id"], "Audio", f"Volume jumps by {abs(ma - mb):.0f} dB at the cut; "
                              "balance the levels across the edit.", 0.45, "level_jump"))
    return out


def run_all(perc, shots):
    out = []
    for fn in (wide_runs, short_shots, rapid_runs, long_static, back_runs, front_back_flip, titles, unclear_shots,
               illegible_text, vo_over_black, quiet_lines, fast_lines):
        out += fn(shots)
    out += breathless(perc, shots)
    out += level_jumps(perc, shots)
    out += voice_flags(shots)
    return out


def voice_flags(shots):
    """Lines the listening pass hears as robotic, and lines whose accent differs from the episode's usual one."""
    lines, seen = [], set()
    for s in shots:
        for ln in s["lines"]:
            if ln["idx"] not in seen and ln.get("heard"):
                seen.add(ln["idx"])
                lines.append((s, ln))
    accents = [ln["heard"].get("accent", "").strip().lower() for _, ln in lines if ln["heard"].get("accent")]
    common = max(set(accents), key=accents.count) if accents else ""
    out = []
    for s, ln in lines:
        h = ln["heard"]
        if h.get("naturalness") == "robotic" and ln["n_words"] >= 4:
            out.append(_issue(ln["start"], s["id"], "Audio",
                              f"\"{ln['text'][:45]}\" sounds robotic, like text-to-speech with an even rhythm and no "
                              "breaths; re-record or regenerate it with a more natural read.", 0.5, "robotic_voice"))
        acc = h.get("accent", "").strip().lower()
        if common and acc and acc != common and accents.count(common) >= 4 and ln["n_words"] >= 4 \
                and not any(x in acc for x in ("unknown", "neutral", "unclear", common)):
            out.append(_issue(ln["start"], s["id"], "Audio",
                              f"\"{ln['text'][:45]}\" is voiced with a {h['accent']} accent while the rest of the "
                              f"episode sounds {common}; keep the character's voice consistent.", 0.45, "accent_change"))
    return out
