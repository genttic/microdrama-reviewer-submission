"""Features of candidate notes, for learning which ones are worth keeping (eval/rerank.py, reviewer/rerank.py).

Everything here is available at review time from the candidate itself and the episode's screenplay, plus one
external signal: how close the note's meaning is to real strategist notes (embedding similarity to a bank of
notes from other episodes), i.e. "is this the kind of thing a strategist writes?".
"""
import math

import numpy as np

SOURCES = ["critic:clarity", "critic:editing", "critic:performance", "critic:hook_end", "rule:title", "rule:rapid_run",
           "rule:unclear", "rule:short_shot", "rule:angle_flip", "rule:wide_run", "rule:long_static", "rule:",
           "visual:"]
CATEGORIES = ["Story & clarity", "Pacing & editing", "Performance", "Framing & composition", "Continuity",
              "Visual defect", "Audio", "On-screen text"]
SCALES = ["extreme_close_up", "close_up", "medium_close_up", "medium", "medium_wide", "wide", "extreme_wide", "insert"]


def source_group(src):
    for g in SOURCES:
        if src.startswith(g):
            return g
    return "other"


def build(cands, shots, duration, note_bank_emb=None, cand_emb=None):
    """Return (names, X) for a list of candidate dicts of one episode."""
    by_id = {s["id"]: s for s in shots}
    per_shot, per_shot_src = {}, {}
    for c in cands:
        per_shot[c.get("shot")] = per_shot.get(c.get("shot"), 0) + 1
        per_shot_src.setdefault(c.get("shot"), set()).add(source_group(c["source"]))
    sims = None
    if note_bank_emb is not None and cand_emb is not None and len(note_bank_emb):
        S = np.asarray(cand_emb) @ np.asarray(note_bank_emb).T
        top = np.sort(S, axis=1)[:, ::-1]
        sims = np.stack([top[:, 0], top[:, :5].mean(1)], 1)
    names, rows = None, []
    for k, c in enumerate(cands):
        s = by_id.get(c.get("shot"), {})
        f = {}
        g = source_group(c["source"])
        for src in SOURCES:
            f[f"src={src}"] = float(g == src)
        for cat in CATEGORIES:
            f[f"cat={cat}"] = float(c["category"] == cat)
        is_critic = c["source"].startswith("critic:")
        f["rank"] = float(c.get("rank", 0)) if is_critic else 0.0
        f["model_conf"] = float(c.get("model_conf", 3)) / 5 if is_critic else 0.0
        f["critical"] = float(c.get("severity") == "critical")
        dur = float(s.get("dur", 1.0) or 1.0)
        f["log_dur"] = math.log(max(0.2, dur))
        sc = s.get("scale")
        f["scale"] = SCALES.index(sc) / 7 if sc in SCALES else 0.5
        f["insert"] = float(sc == "insert")
        f["motion"] = min(1.0, float(s.get("motion", 0.0) or 0.0) * 30)
        f["faces"] = min(3.0, float(s.get("n_faces", 0) or 0)) / 3
        f["has_text"] = float(bool(s.get("text")))
        f["black"] = float(bool(s.get("black")))
        words = sum(ln.get("n_words", 0) for ln in s.get("lines", []))
        f["log_words"] = math.log1p(words)
        f["vlm_unclear"] = float(s.get("clarity") in ("unclear", "somewhat_clear"))
        f["not_cinematic"] = float(s.get("camera_source") not in (None, "cinematic"))
        f["log_same_shot"] = math.log1p(per_shot.get(c.get("shot"), 1) - 1)
        f["n_sources_shot"] = len(per_shot_src.get(c.get("shot"), ())) / 4
        tf = c["t"] / max(1.0, duration)
        f["t_frac"] = tf
        f["opening"] = float(c["t"] < 5.0)
        f["ending"] = float(c["t"] > duration - 6.0)
        f["n_words_note"] = min(40, len(c["description"].split())) / 40
        if sims is not None:
            f["strat_sim_max"] = float(sims[k, 0])
            f["strat_sim_top5"] = float(sims[k, 1])
        if names is None:
            names = list(f)
        rows.append([f[n] for n in names])
    return names or [], np.array(rows, dtype=float)
