"""Break an eval result down by issue source (precision per detector) and by note category (recall per type).

  python -m eval.analyze eval/results/v1_dev.json [--show-missed]
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from reviewer import llm  # noqa: E402
from reviewer.config import MODEL_STRONG  # noqa: E402

NOTE_TYPES = ["story clarity / staging logic", "pacing / editing", "performance / voice delivery", "framing / composition",
              "visual defect / looks AI / VFX", "continuity", "character consistency", "audio mix / levels",
              "dialogue rewrite", "on-screen text", "hook / ending"]
SCHEMA = {"type": "object", "properties": {"type": {"type": "string", "enum": NOTE_TYPES}}, "required": ["type"]}


def note_type(text):
    res = llm.chat(MODEL_STRONG, f"Classify this note a content strategist wrote on a cut of a short drama episode:\n"
                                 f"\"{text}\"\nPick the single best type.", schema=SCHEMA, temperature=0.0, num_ctx=2048)
    return (res or {}).get("type", "story clarity / staging logic")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("--show-missed", action="store_true")
    ap.add_argument("--show-fp", action="store_true")
    args = ap.parse_args()
    data = json.loads(Path(args.result).read_text(encoding="utf-8"))
    by_src, hit_src = Counter(), Counter()
    by_type, hit_type = Counter(), Counter()
    for cut in data["cuts"]:
        for p in cut["pairs"]:
            src = (p.get("source") or "?").split(":")[0] + ":" + (p.get("source") or "?").split(":")[1] \
                if ":" in (p.get("source") or "") else p.get("source")
            hit_src[src] += 1
            by_src[src] += 1
            ty = note_type(p["note"])
            by_type[ty] += 1
            hit_type[ty] += 1
        for u in cut["unmatched_issues"]:
            s = u.get("source") or "?"
            src = s.split(":")[0] + ":" + s.split(":")[1] if s.count(":") >= 1 else s
            by_src[src] += 1
        for m in cut["missed"]:
            by_type[note_type(m["note"])] += 1
    print(f"summary: {data['summary']}\n")
    print("PRECISION BY SOURCE (matched / emitted)")
    for s, n in by_src.most_common():
        print(f"  {s:28s} {hit_src[s]:3d}/{n:3d}  {hit_src[s] / n:.0%}")
    print("\nRECALL BY NOTE TYPE (matched / notes)")
    for t, n in by_type.most_common():
        print(f"  {t:32s} {hit_type[t]:3d}/{n:3d}  {hit_type[t] / n:.0%}")
    if args.show_missed:
        print("\nMISSED NOTES")
        for cut in data["cuts"]:
            for m in cut["missed"]:
                print(f"  {cut['key']} {m['t']:6.1f}  {m['note'][:110]}")
    if args.show_fp:
        print("\nUNMATCHED ISSUES")
        for cut in data["cuts"]:
            for u in cut["unmatched_issues"]:
                print(f"  {cut['key']} {u['t']:6.1f} [{u.get('source')}] {u['issue'][:120]}")


if __name__ == "__main__":
    main()
