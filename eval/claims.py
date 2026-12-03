"""Offline checks on the judged dev pool: (1) self-consistency at stricter thresholds, (2) critic claims that
contradict the measurements (e.g. 'too long' about a 1-second shot) and whether filtering them helps.

  python -m eval.claims eval/results/raw4_dev.json
"""
import re
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval import gt  # noqa: E402
from eval.rerank import load  # noqa: E402
from reviewer import llm, media  # noqa: E402
from reviewer.config import RUNS_DIR  # noqa: E402

LONG = re.compile(r"too long|drags|lingers|holds? (?:for )?too|too static|static (?:shot|frame)|too slow|overstay", re.I)
SHORT = re.compile(r"too short|too fast|too quick|too brief|flashes past|too abrupt", re.I)
BLACK = re.compile(r"black (?:frame|screen)", re.I)


def contradiction(c, s, prev, nxt):
    """True if the note's claim is contradicted by what was measured for its shot."""
    d = c["description"]
    dur = s.get("dur", 0)
    if LONG.search(d) and not SHORT.search(d) and dur < 1.8:
        return "long-claim on a short shot"
    if SHORT.search(d) and not LONG.search(d) and dur > 3.5:
        return "short-claim on a long shot"
    if BLACK.search(d) and not (s.get("black") or (prev or {}).get("black") or (nxt or {}).get("black")):
        return "black-frame claim with no black frame"
    return None


def main():
    rows = load(sys.argv[1])
    cuts = {c["key"]: c for c in gt.annotated_cuts()}
    # (1) stricter self-consistency
    for sim_thr, same_shot in ((0.85, False), (0.85, True), (0.9, True)):
        st_all, y_all = [], []
        for r in rows:
            rd = RUNS_DIR / media.file_hash(cuts[r["key"]]["video"])
            samples = llm.read_json(rd / "critic_samples.json") or []
            cands = r["cut"]["all_issues"]
            idx = [k for k, c in enumerate(cands) if c["source"].startswith("critic:")]
            main_n = [cands[k] for k in idx]
            em = np.array(llm.embed([c["description"] for c in main_n]))
            order = {s["id"]: k for k, s in enumerate(r["shots"])}
            st = np.zeros(len(main_n))
            for smp in samples:
                if not smp:
                    continue
                es = np.array(llm.embed([c["description"] for c in smp]))
                S = em @ es.T
                for i, c in enumerate(main_n):
                    gap = 0 if same_shot else 1
                    near = [j for j, d in enumerate(smp)
                            if abs(order.get(d.get("shot"), -9) - order.get(c.get("shot"), 9)) <= gap]
                    if near and S[i, near].max() >= sim_thr:
                        st[i] += 1
            st_all.append(st)
            y_all.append(r["y"][idx])
        st, y = np.concatenate(st_all), np.concatenate(y_all)
        print(f"self-consistency sim>={sim_thr} same_shot={same_shot}: AUC {roc_auc_score(y, st):.2f}; "
              + ", ".join(f"{v}/2 reruns n={int((st == v).sum())} matched={y[st == v].mean() if (st == v).any() else 0:.0%}"
                          for v in range(3)))
    # (2) contradicted claims
    n_c = h_c = n_all = h_all = 0
    kinds = {}
    for r in rows:
        by = {s["id"]: k for k, s in enumerate(r["shots"])}
        for k, c in enumerate(r["cut"]["all_issues"]):
            if not c["source"].startswith("critic:"):
                continue
            i = by.get(c.get("shot"))
            if i is None:
                continue
            s = r["shots"][i]
            why = contradiction(c, s, r["shots"][i - 1] if i > 0 else None,
                                r["shots"][i + 1] if i + 1 < len(r["shots"]) else None)
            n_all += 1
            h_all += r["y"][k]
            if why:
                n_c += 1
                h_c += r["y"][k]
                kinds[why] = kinds.get(why, 0) + 1
    print(f"\ncritic notes contradicted by measurements: {n_c}/{n_all} ({n_c / n_all:.0%}), "
          f"matched {h_c}/{n_c} ({h_c / max(1, n_c):.0%}) vs all critic {h_all}/{n_all} ({h_all / n_all:.0%})")
    print("   by kind:", kinds)


if __name__ == "__main__":
    main()
