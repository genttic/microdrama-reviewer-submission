"""Offline: recall/precision of the merged list under precision-oriented settings, on the judged raw dev pool.

  python -m eval.precision_sim eval/results/raw4_dev.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eval.calibrate import assign  # noqa: E402
from reviewer import merge  # noqa: E402

# per-source precision re-measured on the final critic prompt (raw4 dev pool)
NEW_PRIORITY = {"rule:title": 1.0, "rule:rapid_run": 0.5, "rule:short_shot": 0.46, "rule:long_static": 0.33,
                "rule:unclear": 0.31, "critic:hook_end": 0.2, "rule:angle_flip": 0.17, "critic:clarity": 0.13,
                "rule:wide_run": 0.11, "critic:editing": 0.11, "critic:performance": 0.10, "visual:": 0.09,
                "rule:": 0.0, "critic:": 0.05}
QUIET_RULES = ("rule:fast_line", "rule:no_pauses", "rule:quiet_line", "rule:back_run", "rule:illegible_text",
               "rule:robotic_voice", "rule:vo_over_black", "rule:audio_dropout", "rule:level_jump",
               "rule:accent_change")


def run(cuts, priority, drop_rules, max_rank, caps, per_template=0):
    saved = dict(merge.PRIORITY)
    merge.PRIORITY = priority
    res = {}
    for cap in caps:
        N = P = M = 0
        for c in cuts:
            issues = [dict(it, _k=k) for k, it in enumerate(c["all_issues"])]
            pool = [it for it in issues
                    if not (drop_rules and it["source"].startswith(QUIET_RULES))
                    and not (it["source"].startswith("critic:") and it.get("rank", 0) > max_rank)]
            kept = merge.merge(pool, c["duration"], min_conf={"": 0.0}, max_per_minute=cap,
                               max_per_template=per_template)
            M += assign(c["judged"], {it["_k"] for it in kept}, issues, c["note_times"])
            N += len(c["note_times"])
            P += len(kept)
        res[cap] = (M / N, M / max(1, P), P)
    merge.PRIORITY = saved
    return res


def main():
    cuts = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))["cuts"]
    mins = sum(c["duration"] for c in cuts) / 60
    caps = (6, 8, 10, 12, 14, 16, 20)
    variants = [("shipped (old priorities)", dict(merge.PRIORITY), False, 9, 0),
                ("old priorities + template cap 2", dict(merge.PRIORITY), True, 9, 2),
                ("old priorities + template cap 1", dict(merge.PRIORITY), True, 9, 1)]
    for name, pr, drop, mr, tpl in variants:
        print(name)
        for cap, (r, p, n) in run(cuts, pr, drop, mr, caps, tpl).items():
            print(f"   cap {cap:2d}/min -> {n / mins:4.1f}/min kept, recall {r:5.1%}, precision {p:5.1%}, "
                  f"score {0.4 * r + 0.25 * p:.3f}")


if __name__ == "__main__":
    main()
