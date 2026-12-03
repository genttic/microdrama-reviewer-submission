"""End-to-end review: perception -> per-shot description -> specialist reviewers -> verification -> issues."""
import json
import time
from pathlib import Path

from . import baseline, llm, media
from .config import RUNS_DIR
from .perceive import perceive_isolated

PIPELINE_VERSION = 4


def run_dir_for(video_path):
    return RUNS_DIR / media.file_hash(video_path)


def review(video_path, mode="full", fresh=False, progress=lambda stage, frac: None):
    run_dir = run_dir_for(video_path)
    run_dir.mkdir(parents=True, exist_ok=True)
    from . import series
    suffix = "" if (mode == "baseline" or series.ENABLED) else "_nomem"
    out = run_dir / f"issues_{mode}{suffix}.json"
    if out.exists() and not fresh:
        data = llm.read_json(out)
        if data and data.get("version") == PIPELINE_VERSION:
            return data
    t0 = time.time()
    stats0 = dict(llm.STATS)
    perc = perceive_isolated(video_path, run_dir, progress=progress)
    if mode == "baseline":
        issues = baseline.run(video_path, perc, run_dir)
    elif mode == "raw":  # every candidate before merging (for calibration)
        from .review import candidates
        issues, _ = candidates(video_path, perc, run_dir, progress=progress)
    else:
        from .review import run_full
        issues = run_full(video_path, perc, run_dir, progress=progress)
    issues.sort(key=lambda x: x["t"])
    meta = {}
    cpath = run_dir / "candidates.json"
    if mode != "baseline" and cpath.exists():
        meta = (llm.read_json(cpath) or {}).get("series") or {}
    data = {"version": PIPELINE_VERSION, "mode": mode, "video": str(video_path), "info": perc["info"],
            "issues": issues, "seconds": round(time.time() - t0, 1), "series": meta.get("series"),
            "llm_calls": llm.STATS["calls"] - stats0["calls"]}
    llm.write_json(out, data, indent=1)
    progress("Done", 1.0)
    return data
