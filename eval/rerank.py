"""Learn which candidate notes are worth keeping, from the judged dev candidate pool.

  python -m eval.rerank eval/results/raw4_dev.json            # analysis + leave-one-episode-out test
  python -m eval.rerank eval/results/raw4_dev.json --save     # also fit on all dev and save the model

Labels: a candidate is positive when the judge matched it to a strategist note. The model is a small logistic
regression; it is tested leave-one-episode-out (train on two dev episodes, score the third, with the strategist
note bank also restricted to the training episodes) and compared with the hand-set source-precision ordering.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval import gt  # noqa: E402
from eval.calibrate import assign  # noqa: E402
from eval.features import build  # noqa: E402
from reviewer import llm, media, merge  # noqa: E402
from reviewer.config import MODELS_DIR, RUNS_DIR  # noqa: E402

EP = lambda key: key.split("_")[0]  # noqa: E731


def note_bank(episodes):
    texts = [n["text"].strip() for c in gt.annotated_cuts(episodes) for n in c["notes"]]
    return np.array(llm.embed(texts)) if texts else np.zeros((0, 768))


def load(result_path):
    data = json.loads(Path(result_path).read_text(encoding="utf-8"))
    cuts = {c["key"]: c for c in gt.annotated_cuts()}
    out = []
    for c in data["cuts"]:
        rd = RUNS_DIR / media.file_hash(cuts[c["key"]]["video"])
        shots = json.loads((rd / "screenplay.json").read_text(encoding="utf-8"))
        hit = {j for js in c["judged"].values() for j in js}
        out.append({"key": c["key"], "ep": cuts[c["key"]]["episode"], "cut": c, "shots": shots,
                    "y": np.array([1 if k in hit else 0 for k in range(len(c["all_issues"]))])})
    return out


def featurize(rows, bank_eps):
    bank = note_bank(bank_eps)
    names, Xs = None, []
    for r in rows:
        cands = r["cut"]["all_issues"]
        emb = np.array(llm.embed([c["description"] for c in cands]))
        names, X = build(cands, r["shots"], r["cut"]["duration"], bank, emb)
        Xs.append(X)
    return names, Xs


def curve(rows, scores, budgets=(6, 8, 10, 12, 16, 20)):
    """Recall/precision of the merged list when candidates are ordered by `scores` (None = current priority)."""
    out = {}
    saved = dict(merge.PRIORITY)
    for cap in budgets:
        N = P = M = 0
        for r, sc in zip(rows, scores if scores is not None else [None] * len(rows)):
            issues = [dict(it, _k=k) for k, it in enumerate(r["cut"]["all_issues"])]
            if sc is not None:
                for it, s in zip(issues, sc):
                    it["confidence"] = float(s)
                merge.PRIORITY = {}
            else:
                merge.PRIORITY = saved
            kept = merge.merge(issues, r["cut"]["duration"], min_conf={"": 0.0}, max_per_minute=cap)
            M += assign(r["cut"]["judged"], {it["_k"] for it in kept}, issues, r["cut"]["note_times"])
            N += len(r["cut"]["note_times"])
            P += len(kept)
        out[cap] = (M / N, M / max(1, P), P)
    merge.PRIORITY = saved
    return out


def main():
    rows = load(sys.argv[1])
    eps = sorted({r["ep"] for r in rows})
    # univariate signal check on all dev (bank = all dev episodes; optimistic for the similarity feature)
    names, Xs = featurize(rows, eps)
    X, y = np.vstack(Xs), np.concatenate([r["y"] for r in rows])
    print(f"{len(y)} candidates, {y.sum()} matched ({y.mean():.0%})\nUNIVARIATE AUC (0.5 = no signal):")
    aucs = []
    for j, n in enumerate(names):
        if X[:, j].std() > 0:
            a = roc_auc_score(y, X[:, j])
            aucs.append((abs(a - 0.5), n, a))
    for _, n, a in sorted(aucs, reverse=True)[:14]:
        print(f"  {n:24s} {a:.2f}")

    # leave-one-episode-out
    preds = [None] * len(rows)
    for ep in eps:
        tr = [i for i, r in enumerate(rows) if r["ep"] != ep]
        te = [i for i, r in enumerate(rows) if r["ep"] == ep]
        _, Xtr = featurize([rows[i] for i in tr], [e for e in eps if e != ep])
        _, Xte = featurize([rows[i] for i in te], [e for e in eps if e != ep])
        Xa, ya = np.vstack(Xtr), np.concatenate([rows[i]["y"] for i in tr])
        mu, sd = Xa.mean(0), Xa.std(0) + 1e-6
        clf = LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000).fit((Xa - mu) / sd, ya)
        for i, Xi in zip(te, Xte):
            preds[i] = clf.predict_proba((Xi - mu) / sd)[:, 1]
    yt = np.concatenate([r["y"] for r in rows])
    print(f"\nLEAVE-ONE-EPISODE-OUT AUC: {roc_auc_score(yt, np.concatenate(preds)):.2f}")
    base, learned = curve(rows, None), curve(rows, preds)
    print("\nnotes/min   current ordering (recall / precision / notes)   learned ordering")
    for cap in base:
        (r0, p0, n0), (r1, p1, n1) = base[cap], learned[cap]
        print(f"  {cap:3d}       {r0:5.1%} / {p0:5.1%} / {n0:3d}                        {r1:5.1%} / {p1:5.1%} / {n1:3d}")

    if "--save" in sys.argv:
        Xa, ya = X, y
        mu, sd = Xa.mean(0), Xa.std(0) + 1e-6
        clf = LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000).fit((Xa - mu) / sd, ya)
        model = {"features": names, "mu": mu.tolist(), "sd": sd.tolist(), "coef": clf.coef_[0].tolist(),
                 "intercept": float(clf.intercept_[0]), "trained_on": eps}
        out = Path(__file__).resolve().parent.parent / "reviewer" / "rerank_model.json"
        out.write_text(json.dumps(model, indent=1), encoding="utf-8")
        print("\nsaved", out)
        for w, n in sorted(zip(clf.coef_[0], names), key=lambda x: -abs(x[0]))[:12]:
            print(f"  {n:24s} {w:+.2f}")


if __name__ == "__main__":
    main()
