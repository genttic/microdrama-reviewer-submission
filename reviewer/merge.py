"""Combine candidates from all reviewers into the final note list: confidence gates per source (calibrated on
the example episodes with eval/calibrate.py), removal of duplicate notes, and a density cap.

Strategists often write two different notes about the same moment, so only notes that say the same thing
(sentence-embedding similarity) about the same shot are merged, never notes that are merely close in time."""
import numpy as np

from . import llm

# Calibrated on the dev episodes (eval/calibrate.py): the critic's own confidence did not separate useful notes
# from noise (precision ~10% at every threshold), so nothing is gated by confidence; when the density cap binds,
# notes are kept in order of their source's measured precision (PRIORITY), not their self-reported confidence.
MIN_CONF = {"rule:": 0.0, "critic:": 0.0, "visual:": 0.0,
            # rules that matched no strategist note on dev (0/25) or held-out: kept in code, never shown
            "rule:fast_line": 9, "rule:no_pauses": 9, "rule:quiet_line": 9, "rule:back_run": 9,
            "rule:illegible_text": 9, "rule:robotic_voice": 9, "rule:vo_over_black": 9, "rule:audio_dropout": 9,
            "rule:level_jump": 9, "rule:accent_change": 9}
MAX_PER_MINUTE = 20.0
# Notes in the first FOCUS_PER_MINUTE x minutes of the priority order are tier 1 (the "Top notes" view); the rest
# are tier 2. The page opens on "All notes" (both tiers). On dev: tier 1 alone ~21% precision vs ~15% for all.
FOCUS_PER_MINUTE = 8.0
DUP_SIM = 0.83  # short notes: true duplicates score >= 0.835, distinct concerns <= 0.83
MAX_PER_SHOT = 3
MAX_PER_TEMPLATE = 0  # 0 = off
PRIORITY = {"rule:title": 1.0, "rule:rapid_run": 0.5, "rule:short_shot": 0.38, "rule:long_static": 0.33,
            "rule:unclear": 0.31, "rule:robotic_voice": 0.25, "critic:hook_end": 0.2, "rule:angle_flip": 0.17,
            "critic:performance": 0.17, "visual:continuity": 0.12, "rule:wide_run": 0.11, "critic:clarity": 0.09,
            "critic:editing": 0.09, "visual:": 0.06, "rule:": 0.05, "critic:": 0.05}


def _min_conf(source, table):
    best, best_len = 0.0, -1
    for prefix, v in table.items():
        if source.startswith(prefix) and len(prefix) > best_len:
            best, best_len = v, len(prefix)
    return best


def priority(source):
    return _min_conf(source, PRIORITY)


def merge(cands, duration, min_conf=None, max_per_minute=None, dup_sim=None, max_per_shot=None,
          max_per_template=None, template_sim=0.8):
    """max_per_template: keep at most this many notes that say nearly the same thing anywhere in the episode
    (the critic tends to repeat one template, e.g. "looks neutral; make the expression more intense")."""
    table = MIN_CONF if min_conf is None else min_conf
    cap = int((max_per_minute or MAX_PER_MINUTE) * max(duration, 30) / 60)
    dup_sim = DUP_SIM if dup_sim is None else dup_sim
    per_shot = max_per_shot or MAX_PER_SHOT
    per_template = MAX_PER_TEMPLATE if max_per_template is None else max_per_template
    pool = [c for c in cands if c["confidence"] >= _min_conf(c["source"], table)]
    if not pool:
        return []
    emb = np.array(llm.embed([c["description"] for c in pool]))
    order = sorted(range(len(pool)), key=lambda i: (-priority(pool[i]["source"]), -pool[i]["confidence"]))
    kept = []
    for i in order:
        c = pool[i]
        dup = False
        for k in kept:
            o = pool[k]
            near = (c.get("shot") is not None and c.get("shot") == o.get("shot")) or abs(c["t"] - o["t"]) <= 1.0
            if near and float(emb[i] @ emb[k]) >= dup_sim:
                dup = True
                break
        if dup:
            continue
        if c.get("shot") is not None and sum(1 for k in kept if pool[k].get("shot") == c["shot"]) >= per_shot:
            continue
        if per_template and sum(1 for k in kept if float(emb[i] @ emb[k]) >= template_sim) >= per_template:
            continue
        kept.append(i)
        if len(kept) >= cap:
            break
    focus = int(FOCUS_PER_MINUTE * max(duration, 30) / 60)
    out = []
    for rank_idx, i in enumerate(kept):  # kept is in priority order
        pool[i]["tier"] = 1 if rank_idx < focus else 2
        out.append(pool[i])
    out.sort(key=lambda c: c["t"])
    return out
