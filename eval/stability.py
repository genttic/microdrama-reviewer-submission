"""Self-consistency test: does a critic note that re-appears when the critic is re-run with other seeds match
strategist notes more often?

  python -m eval.stability eval/results/raw4_dev.json [--samples 2]
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.rerank import load  # noqa: E402
from reviewer import critic, llm, media  # noqa: E402
from reviewer.config import RUNS_DIR  # noqa: E402
from eval import gt  # noqa: E402

SIM = 0.75


def stability(main, samples, shot_ids):
    """For each main note: in how many sample runs a note about the same or a neighbouring shot says the same."""
    if not main:
        return np.zeros(0)
    em = np.array(llm.embed([c["description"] for c in main]))
    out = np.zeros(len(main))
    for smp in samples:
        if not smp:
            continue
        es = np.array(llm.embed([c["description"] for c in smp]))
        S = em @ es.T
        for i, c in enumerate(main):
            near = [j for j, d in enumerate(smp) if abs(shot_ids.get(d.get("shot"), -9) - shot_ids.get(c.get("shot"), 9)) <= 1]
            if near and S[i, near].max() >= SIM:
                out[i] += 1
    return out


def main():
    n_samples = int(sys.argv[sys.argv.index("--samples") + 1]) if "--samples" in sys.argv else 2
    rows = load(sys.argv[1])
    cuts = {c["key"]: c for c in gt.annotated_cuts()}
    stab_all, y_all, src_all = [], [], []
    for r in rows:
        shots = r["shots"]
        order = {s["id"]: k for k, s in enumerate(shots)}
        samples = []
        for k in range(1, n_samples + 1):
            iss, _ = critic.run(shots, sample=k)
            samples.append(iss)
        rd = RUNS_DIR / media.file_hash(cuts[r["key"]]["video"])
        llm.write_json(rd / "critic_samples.json", samples)
        cands = r["cut"]["all_issues"]
        idx = [k for k, c in enumerate(cands) if c["source"].startswith("critic:")]
        st = stability([cands[k] for k in idx], samples, order)
        stab_all.append(st)
        y_all.append(r["y"][idx])
        src_all += [cands[k]["source"] for k in idx]
        print(f"{r['key']}: {len(idx)} critic notes, samples {[len(s) for s in samples]}, "
              f"stable in all samples: {(st == n_samples).mean():.0%}", flush=True)
    st, y = np.concatenate(stab_all), np.concatenate(y_all)
    print(f"\nSTABILITY AUC (critic notes): {roc_auc_score(y, st):.2f}")
    for v in range(n_samples + 1):
        m = st == v
        print(f"  re-raised in {v}/{n_samples} reruns: n={m.sum():3d} matched={y[m].mean() if m.any() else 0:.0%}")
    tab = defaultdict(lambda: [0, 0, 0, 0])
    for s, v, yy in zip(src_all, st, y):
        t = tab[s.split(":")[1]]
        stable = v >= n_samples
        t[0 if stable else 2] += 1
        t[1 if stable else 3] += yy
    for p, (ns, hs, nu, hu) in tab.items():
        print(f"  {p:12s} stable {hs}/{ns} = {hs / max(1, ns):.0%}   unstable {hu}/{nu} = {hu / max(1, nu):.0%}")


if __name__ == "__main__":
    main()
