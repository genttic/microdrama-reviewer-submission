"""Tune the merge step (confidence gate per source, density cap) on raw judged candidates, offline.

  python -m eval.run_eval --split dev --mode raw --tag raw     # judge every candidate once (cached)
  python -m eval.calibrate eval/results/raw_dev.json

Score proxy follows the brief's weights for the two accuracy terms: 0.40 * recall + 0.25 * precision.
"""
import itertools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from reviewer import merge  # noqa: E402


def assign(judged, kept_ids, issues, note_times):
    edges = sorted((abs(issues[j]["t"] - note_times[int(i)]), int(i), j)
                   for i, js in judged.items() for j in js if j in kept_ids)
    un, up, n = set(), set(), 0
    for _, i, j in edges:
        if i in un or j in up:
            continue
        un.add(i); up.add(j); n += 1
    return n


def evaluate(cuts, min_conf, cap, dup_sim):
    N = P = M = 0
    for c in cuts:
        issues = [dict(it, confidence=it.get("raw_confidence", it["confidence"])) for it in c["all_issues"]]
        for k, it in enumerate(issues):
            it["_k"] = k
        kept = merge.merge(list(issues), c["duration"], min_conf=min_conf, max_per_minute=cap, dup_sim=dup_sim)
        kept_ids = {it["_k"] for it in kept}
        M += assign(c["judged"], kept_ids, issues, c["note_times"])
        N += len(c["note_times"])
        P += len(kept)
    rec, prec = M / max(1, N), M / max(1, P)
    return 0.4 * rec + 0.25 * prec, rec, prec, P


def main():
    data = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    cuts = data["cuts"]
    sources = sorted({it["source"].split(":")[0] + ":" + it["source"].split(":")[1] for c in cuts for it in c["all_issues"]})
    print("sources:", sources)
    # per-source precision at each confidence level (lenient: matched to any note)
    for src in sources:
        rows = []
        for c in cuts:
            hit = {j for js in c["judged"].values() for j in js}
            for k, it in enumerate(c["all_issues"]):
                if it["source"].startswith(src):
                    rows.append((it["confidence"], k in hit))
        rows.sort(reverse=True)
        n, h = len(rows), sum(x[1] for x in rows)
        print(f"  {src:24s} n={n:3d} hit={h:3d} ({h / max(1, n):.0%})", end="")
        for th in (0.3, 0.4, 0.5, 0.6, 0.7):
            sub = [x for x in rows if x[0] >= th]
            if sub:
                print(f"  >={th}: {sum(x[1] for x in sub)}/{len(sub)}", end="")
        print()
    grid = {"rule:": [0.0, 0.45, 0.5], "critic:": [0.4, 0.5, 0.6, 0.7], "visual:": [0.0, 0.45, 0.55]}
    best = []
    for vals in itertools.product(*grid.values()):
        mc = dict(zip(grid.keys(), vals))
        for cap in (8, 11, 14, 18, 24, 40):
            for dd in (0.85, 0.9, 1.01):
                sc, rec, prec, n = evaluate(cuts, mc, cap, dd)
                best.append((sc, rec, prec, n, mc, cap, dd))
    best.sort(key=lambda x: -x[0])
    print("\nTOP CONFIGS (score = 0.4 recall + 0.25 precision)")
    for sc, rec, prec, n, mc, cap, dd in best[:12]:
        print(f"  score={sc:.3f} recall={rec:.1%} precision={prec:.1%} notes={n} gates={mc} cap/min={cap} dup_sim={dd}")


if __name__ == "__main__":
    main()
