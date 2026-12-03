"""Review a cut from the command line:  python -m reviewer path/to/episode.mp4 [--json out.json]"""
import argparse
import json
import sys
import time

from .pipeline import review
from .screenplay import fmt_t


def main():
    ap = argparse.ArgumentParser(description="AI first-pass strategist notes for a microdrama cut")
    ap.add_argument("video")
    ap.add_argument("--json", help="also write the notes to this JSON file")
    ap.add_argument("--fresh", action="store_true", help="ignore cached results")
    args = ap.parse_args()
    t0 = time.time()
    last = [None]

    def progress(stage, frac):
        if stage != last[0]:
            print(f"[{time.time() - t0:5.0f}s] {stage}", file=sys.stderr, flush=True)
            last[0] = stage

    res = review(args.video, mode="full", fresh=args.fresh, progress=progress)
    for it in res["issues"]:
        print(f"{fmt_t(it['t']):>7}  {it['severity']:8s} {it['category']:22s} {it['description']}")
    print(f"\n{len(res['issues'])} notes in {res['seconds']:.0f}s", file=sys.stderr)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
