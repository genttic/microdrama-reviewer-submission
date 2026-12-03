"""Full review: describe shots -> build screenplay -> rules + visual comparisons + editorial critic -> verify -> merge."""
import json
import os
from pathlib import Path

from . import critic, describe, listen, llm, merge, rules, screenplay, series, verify, visual_checks
from .config import MODEL_FAST

# Re-checking every critic note against its frames did not separate right from wrong notes on the dev
# episodes (the critic's own confidence did better) and doubled the critic cost, so it is off by default.
VERIFY = os.environ.get("REVIEW_VERIFY", "0") == "1"
# Critic passes per window and notes per pass ("clarity,editing,performance" x3, or one holistic "all" pass).
CRITIC_PASSES = tuple(os.environ.get("CRITIC_PASSES", "clarity,editing,performance").split(","))
CRITIC_MAX_NOTES = int(os.environ.get("CRITIC_MAX_NOTES", "3"))


def candidates(video_path, perc, run_dir, progress=lambda stage, frac: None):
    run_dir = Path(run_dir)
    progress("Describing every shot", 0.32)
    desc = describe.describe_all(perc, run_dir, progress=lambda f: progress("Describing every shot", 0.32 + 0.2 * f))
    progress("Listening to every line", 0.52)
    heard = listen.listen_all(perc, run_dir)
    ser = series.identify(perc, run_dir)
    shots = screenplay.build(perc, desc, heard, names=(ser or {}).get("names"))
    llm.write_json(run_dir / "screenplay.json", shots, indent=1)
    cands = rules.run_all(perc, shots)
    progress("Checking continuity between shots", 0.53)
    cands += visual_checks.continuity(shots, run_dir)
    progress("Looking for visual defects", 0.6)
    cands += visual_checks.defects(shots, run_dir)
    llm.unload(MODEL_FAST)
    progress("Editorial review: story, pacing, performance", 0.66)
    crit, syn = critic.run(shots, bible=(ser or {}).get("bible"), passes=CRITIC_PASSES, max_notes=CRITIC_MAX_NOTES)
    cands += crit
    progress("Checking character consistency", 0.82)
    cands += visual_checks.consistency(perc, run_dir, {s["id"]: s for s in shots}, ser)
    if VERIFY:
        progress("Double-checking notes against the frames", 0.88)
        for c in cands:
            c.setdefault("raw_confidence", c["confidence"])
        cands = verify.verify(cands, shots, run_dir)
    meta = {"series": (ser or {}).get("series"), "characters": (ser or {}).get("names")}
    llm.write_json(run_dir / "candidates.json", {"synopsis": syn, "series": meta, "candidates": cands}, indent=1)
    return cands, shots


def run_full(video_path, perc, run_dir, progress=lambda stage, frac: None):
    cands, shots = candidates(video_path, perc, run_dir, progress)
    return merge.merge(cands, perc["info"]["duration"])
