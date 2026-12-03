"""Score the reviewer against the strategist notes.

  python -m eval.run_eval --split dev --mode full --tag v1
  python -m eval.run_eval --split all --mode baseline

Recall      = share of strategist notes matched by an AI issue (one-to-one, judged by a local LLM, +-5 s window)
Precision   = share of AI issues that match a strategist note (a lower bound: notes are not exhaustive)
Recall@2s   = matched with the AI timecode within 2 s of the strategist's
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval import gt, judge  # noqa: E402
from reviewer import llm, pipeline  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results"


def evaluate_cut(cut, mode, fresh=False, verbose=True, tier=None):
    t0 = time.time()
    reviewed = pipeline.review(cut["video"], mode=mode, fresh=fresh)
    issues = reviewed["issues"]
    if tier:  # score only the notes shown in that view (tier 1 = "Top notes")
        issues = [it for it in issues if it.get("tier", 1) <= tier]
    gen_time = time.time() - t0
    notes = cut["notes"]
    pairs, judged = judge.match(notes, issues, max_cands=12 if mode == "raw" else 8)
    lenient = sum(1 for js in judged.values() if js)
    dts = [abs(issues[j]["t"] - notes[i]["time"]) for i, j in pairs]
    res = {"key": cut["key"], "notes": len(notes), "issues": len(issues), "matched": len(pairs), "lenient": lenient,
           "matched_2s": sum(1 for d in dts if d <= 2.0), "median_dt": round(statistics.median(dts), 2) if dts else None,
           "gen_seconds": round(gen_time, 1), "duration": reviewed["info"]["duration"],
           "review_seconds": reviewed.get("seconds"),
           "judged": {str(i): js for i, js in judged.items()},
           "all_issues": [{k: v for k, v in it.items() if k in ("t", "category", "description", "source", "confidence",
                                                                 "raw_confidence", "shot", "severity", "rank",
                                                                 "model_conf")} for it in issues],
           "note_times": [n["time"] for n in notes],
           "pairs": [{"note": notes[i]["text"][:140], "note_t": notes[i]["time"], "issue": issues[j]["description"],
                      "issue_t": issues[j]["t"], "category": issues[j]["category"], "source": issues[j].get("source")}
                     for i, j in pairs],
           "missed": [{"t": notes[i]["time"], "note": notes[i]["text"][:140]} for i in range(len(notes))
                      if i not in {p[0] for p in pairs}],
           "unmatched_issues": [{"t": issues[j]["t"], "category": issues[j]["category"], "issue": issues[j]["description"],
                                 "source": issues[j].get("source")} for j in range(len(issues))
                                if j not in {p[1] for p in pairs}]}
    if verbose:
        print(f"  {cut['key']:10s} notes={res['notes']:3d} issues={res['issues']:3d} matched={res['matched']:3d} "
              f"recall={res['matched'] / max(1, res['notes']):.0%} precision={res['matched'] / max(1, res['issues']):.0%} "
              f"({gen_time:.0f}s)", flush=True)
    return res


def summarize(rows):
    n = sum(r["notes"] for r in rows)
    p = sum(r["issues"] for r in rows)
    m = sum(r["matched"] for r in rows)
    m2 = sum(r["matched_2s"] for r in rows)
    le = sum(r["lenient"] for r in rows)
    return {"notes": n, "issues": p, "matched": m, "recall": round(m / max(1, n), 3), "precision": round(m / max(1, p), 3),
            "recall_2s": round(m2 / max(1, n), 3), "recall_lenient": round(le / max(1, n), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--mode", default="full")
    ap.add_argument("--cuts", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--tier", type=int, default=None, help="1 = score only the 'Top notes' view (default: all notes)")
    args = ap.parse_args()
    cuts = gt.annotated_cuts(gt.split(args.split))
    if args.cuts:
        keep = set(args.cuts.split(","))
        cuts = [c for c in cuts if c["key"] in keep]
    print(f"{args.mode} on {len(cuts)} cuts: {[c['key'] for c in cuts]}", flush=True)
    rows = [evaluate_cut(c, args.mode, args.fresh, tier=args.tier) for c in cuts]
    summ = summarize(rows)
    print(f"\nTOTAL notes={summ['notes']} issues={summ['issues']} matched={summ['matched']} recall={summ['recall']:.1%} "
          f"precision={summ['precision']:.1%} recall@2s={summ['recall_2s']:.1%} lenient={summ['recall_lenient']:.1%}")
    print("llm", {k: round(v, 1) if isinstance(v, float) else v for k, v in llm.STATS.items()})
    RESULTS.mkdir(exist_ok=True)
    tag = args.tag or args.mode
    out = RESULTS / f"{tag}_{args.split}.json"
    out.write_text(json.dumps({"summary": summ, "cuts": rows, "args": vars(args)}, indent=1), encoding="utf-8")
    print("saved", out)


if __name__ == "__main__":
    main()
