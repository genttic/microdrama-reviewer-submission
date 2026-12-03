"""Honest (leave-one-episode-out) check of simple precision signals on the judged dev candidate pool.

  python -m eval.signals eval/results/raw4_dev.json
"""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.features import source_group  # noqa: E402
from eval.rerank import load, note_bank  # noqa: E402
from reviewer import llm  # noqa: E402


def genericness(emb, shots_of, thr=0.80):
    """For each note: how many notes about OTHER shots say nearly the same thing (template reuse)."""
    S = emb @ emb.T
    out = []
    for i in range(len(emb)):
        out.append(sum(1 for j in range(len(emb)) if j != i and shots_of[j] != shots_of[i] and S[i, j] >= thr))
    return np.array(out, dtype=float)


def main():
    rows = load(sys.argv[1])
    eps = sorted({r["ep"] for r in rows})
    sim_all, gen_all, y_all, src_all, crit_all = [], [], [], [], []
    for r in rows:
        cands = r["cut"]["all_issues"]
        emb = np.array(llm.embed([c["description"] for c in cands]))
        bank = note_bank([e for e in eps if e != r["ep"]])          # other episodes only
        sim_all.append((emb @ bank.T).max(1))
        gen_all.append(genericness(emb, [c.get("shot") for c in cands]))
        y_all.append(r["y"])
        src_all += [source_group(c["source"]) for c in cands]
        crit_all += [c["source"].startswith("critic:") for c in cands]
    sim, gen, y = np.concatenate(sim_all), np.concatenate(gen_all), np.concatenate(y_all)
    crit = np.array(crit_all)
    print(f"strategist-likeness (other-episode bank) AUC: all {roc_auc_score(y, sim):.2f}, "
          f"critic notes {roc_auc_score(y[crit], sim[crit]):.2f}")
    print(f"genericness (template reuse) AUC: all {roc_auc_score(y, -gen):.2f} (higher = less generic is better), "
          f"critic {roc_auc_score(y[crit], -gen[crit]):.2f}")
    for lo, hi in ((0, 0), (1, 2), (3, 5), (6, 99)):
        m = (gen >= lo) & (gen <= hi)
        print(f"   notes with {lo}-{hi} near-identical notes on other shots: n={m.sum():3d} matched={y[m].mean():.0%}")
    qs = np.quantile(sim, [0.25, 0.5, 0.75])
    for name, m in (("lowest quarter", sim < qs[0]), ("2nd", (sim >= qs[0]) & (sim < qs[1])),
                    ("3rd", (sim >= qs[1]) & (sim < qs[2])), ("highest quarter", sim >= qs[2])):
        print(f"   strategist-likeness {name:15s}: n={m.sum():3d} matched={y[m].mean():.0%}")
    print("\nPER-SOURCE PRECISION (final critic prompt, lenient):")
    tab = defaultdict(lambda: [0, 0])
    for s, v in zip(src_all, y):
        tab[s][0] += 1
        tab[s][1] += v
    for s, (n, h) in sorted(tab.items(), key=lambda kv: -kv[1][1] / kv[1][0]):
        print(f"   {s:20s} {h:3d}/{n:3d} = {h / n:.0%}")


if __name__ == "__main__":
    main()
