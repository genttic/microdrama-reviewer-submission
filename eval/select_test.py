"""Offline: does the chief-strategist selection beat confidence ranking at the same budget?"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval import gt  # noqa: E402
from eval.calibrate import assign  # noqa: E402
from reviewer import media, merge, select  # noqa: E402
from reviewer.config import RUNS_DIR  # noqa: E402

per_min = float(sys.argv[2]) if len(sys.argv) > 2 else 8
data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
cuts = {c["key"]: c for c in gt.annotated_cuts()}
tot = {"sel": [0, 0], "conf": [0, 0]}
N = 0
for c in data["cuts"]:
    rd = RUNS_DIR / media.file_hash(cuts[c["key"]]["video"])
    shots = json.loads((rd / "screenplay.json").read_text(encoding="utf-8"))
    syn = json.loads((rd / "candidates.json").read_text(encoding="utf-8")).get("synopsis", "")
    issues = [dict(it, confidence=it.get("raw_confidence", it["confidence"]), _k=k) for k, it in enumerate(c["all_issues"])]
    pool = [it for it in issues if not it["source"].startswith("visual:continuity")]
    pool = merge.merge(pool, c["duration"], min_conf={"": 0.0}, max_per_minute=1000)
    k = max(10, round(per_min * c["duration"] / 60))
    chosen = select.select(pool, shots, syn, c["duration"], k=k)
    byconf = sorted(pool, key=lambda x: -x["confidence"])[:k]
    N += len(c["note_times"])
    for name, sub in (("sel", chosen), ("conf", byconf)):
        m = assign(c["judged"], {x["_k"] for x in sub}, issues, c["note_times"])
        tot[name][0] += m; tot[name][1] += len(sub)
        print(f"{c['key']:9s} {name:5s} kept={len(sub):3d} matched={m:2d}/{len(c['note_times'])}  (pool {len(pool)})")
for name, (m, p) in tot.items():
    print(f"TOTAL {name}: recall={m / N:.1%} precision={m / max(1, p):.1%} notes={p} score={0.4 * m / N + 0.25 * m / max(1, p):.3f}")
