"""Developer tool: print a cut's review candidates next to the strategist notes around the same time.

  python tools/inspect_cut.py hc01_v2 [--source critic] [--final]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval import gt  # noqa: E402
from reviewer import media  # noqa: E402
from reviewer.config import RUNS_DIR  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("key")
ap.add_argument("--source", default="")
ap.add_argument("--final", action="store_true", help="show the merged issues instead of raw candidates")
ap.add_argument("--window", type=float, default=2.5)
args = ap.parse_args()

cut = [c for c in gt.annotated_cuts() if c["key"] == args.key][0]
rd = RUNS_DIR / media.file_hash(cut["video"])
if args.final:
    items = json.loads((rd / "issues_full.json").read_text(encoding="utf-8"))["issues"]
else:
    data = json.loads((rd / "candidates.json").read_text(encoding="utf-8"))
    items = data["candidates"]
    print("SYNOPSIS:", data.get("synopsis", "")[:600], "\n")
items = [c for c in items if args.source in c.get("source", "")]
notes = cut["notes"]
used = set()
for c in sorted(items, key=lambda c: c["t"]):
    near = [i for i, n in enumerate(notes) if abs(n["time"] - c["t"]) <= args.window]
    used.update(near)
    gtxt = " || ".join(f"{notes[i]['timecode']} {notes[i]['text'][:55]}" for i in near)
    print(f"{c['t']:6.1f} {c.get('confidence', 0):.2f} {c['source'][:24]:24s} {c['description'][:110]}")
    if gtxt:
        print(f"{'':37s}GT: {gtxt}")
print("\nNOTES WITH NO CANDIDATE NEARBY:")
for i, n in enumerate(notes):
    if i not in used:
        print(f"  {n['timecode']:7s} {n['text'][:120]}")
