"""Summary table for the write-up from eval result files.

  python -m eval.report baseline_all final_nomem_dev final_nomem_holdout final_mem_holdout
"""
import json
import sys
from pathlib import Path

RES = Path(__file__).resolve().parent / "results"
HOLDOUT = ("ebh12", "dk06")


def load(tag):
    p = RES / f"{tag}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def row(name, cuts):
    n = sum(c["notes"] for c in cuts)
    i = sum(c["issues"] for c in cuts)
    m = sum(c["matched"] for c in cuts)
    m2 = sum(c["matched_2s"] for c in cuts)
    mins = sum(c.get("duration", 0) for c in cuts) / 60
    secs = [c["review_seconds"] for c in cuts if c.get("review_seconds")]
    t = f"{sum(secs) / len(secs) / 60:.1f} min" if secs else "-"
    return (f"| {name} | {len(cuts)} | {n} | {m} ({m / max(1, n):.0%}) | {m / max(1, i):.0%} | "
            f"{m2 / max(1, m):.0%} | {i / max(1e-9, mins):.1f} | {t} |")


def main():
    print("| Run | Cuts | Notes | Found (recall) | Precision | Of found, timecode within 2 s | AI notes / min | Review time |")
    print("|---|---|---|---|---|---|---|---|")
    for tag in sys.argv[1:]:
        d = load(tag)
        if not d:
            continue
        cuts = d["cuts"]
        if tag.startswith("baseline"):
            dev = [c for c in cuts if not c["key"].startswith(HOLDOUT)]
            hold = [c for c in cuts if c["key"].startswith(HOLDOUT)]
            print(row("Standard approach (dev)", dev))
            print(row("Standard approach (held-out)", hold))
        else:
            print(row(tag, cuts))


if __name__ == "__main__":
    main()
