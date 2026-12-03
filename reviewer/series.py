"""Optional series memory.

An upload carries nothing but the video. If its faces match the cast reference sheets of a series in the local
library (EXAMPLES_DIR/<series>/series.json + cast/), the review also gets: character names, the series bible
(tone, non-negotiables, character notes) for the editorial critic, and each character's approved look for the
consistency check. Unknown series: nothing changes.

Off by default (enable with SERIES_MEMORY=1): on the example episodes it lowered recall on both the dev and the
held-out cuts, because the bible pulled the critic toward the show's house rules, which strategists rarely note.
"""
import json
import os
from pathlib import Path

import cv2
import numpy as np

from .config import EXAMPLES_DIR, MODELS_DIR

ENABLED = os.environ.get("SERIES_MEMORY", "0") == "1"  # measured: did not help (see WRITEUP)
INDEX = MODELS_DIR / "series_index.json"
CROPS = MODELS_DIR / "series_faces"


def build_index(force=False):
    if INDEX.exists() and not force:
        return json.loads(INDEX.read_text(encoding="utf-8"))
    from .perceive import _fa
    fa = _fa()
    entries = []
    for sj in sorted(EXAMPLES_DIR.glob("*/series.json")):
        data = json.loads(sj.read_text(encoding="utf-8"))
        for ref in data.get("reference_images", []):
            img_p = sj.parent / ref["image"]
            img = cv2.imread(str(img_p))
            if img is None:
                continue
            H = img.shape[0]
            dets, kpss = fa.detect(img, thresh=0.5)
            good = [(d, k) for d, k in zip(dets, kpss) if (d[3] - d[1]) >= 0.08 * H]
            if not good:
                continue
            embs, _ = fa.embed(img, [k for _, k in good])
            for (d, _), e in zip(good, embs):
                x1, y1, x2, y2 = [int(v) for v in d[:4]]
                side = int(max(x2 - x1, y2 - y1) * 1.6)
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                crop = img[max(0, cy - side // 2):cy + side // 2, max(0, cx - side // 2):cx + side // 2]
                cp = CROPS / data["series"] / f"{ref['character']}_{len(entries)}.jpg"
                cp.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(cp), cv2.resize(crop, (192, 192)))
                entries.append({"series": data["series"], "character": ref["character"], "emb": e.round(5).tolist(),
                                "crop": str(cp), "size": int(y2 - y1)})
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    INDEX.write_text(json.dumps(entries), encoding="utf-8")
    return entries


def _bible_text(data, max_chars=3500):
    b = data.get("bible", {})
    parts = [f"Series: {data['series']}", f"Logline: {b.get('logline', '')}", f"Tone: {b.get('tone', '')}",
             f"Visual style: {b.get('visual_style', '')}", f"Non-negotiables: {b.get('non_negotiables', '')}"]
    chars = "; ".join(f"{c['name']}: {c['description'][:300]}" for c in data.get("characters", []))
    parts.append(f"Characters: {chars}")
    txt = "\n".join(p for p in parts if p.split(': ', 1)[-1].strip())
    return txt[:max_chars]


def identify(perc, run_dir, min_sim=0.42):
    """Returns None or {series, bible, names:{ident: character}, refs:{character: crop_path}, matches:[...]}."""
    if not ENABLED or not EXAMPLES_DIR.exists():
        return None
    entries = build_index()
    emb_p = Path(run_dir) / "face_emb.npy"
    if not entries or not emb_p.exists():
        return None
    emb = np.load(emb_p)
    ref = np.array([e["emb"] for e in entries], np.float32)
    by = {}
    for f in perc["faces"]:
        if f["yaw"] < 0.7 and f["height"] >= 0.06:
            by.setdefault(f["ident"], []).append(f["id"])
    matches = []
    for ident, ids in by.items():
        if len(ids) < 2:
            continue
        sims = emb[ids] @ ref.T                      # faces x reference faces
        best_ref = sims.mean(0)                      # average over the cluster's faces
        j = int(best_ref.argmax())
        if best_ref[j] >= min_sim:
            matches.append({"ident": ident, "n": len(ids), "series": entries[j]["series"],
                            "character": entries[j]["character"], "sim": round(float(best_ref[j]), 3),
                            "crop": entries[j]["crop"]})
    if not matches:
        return None
    score = {}
    for m in matches:
        score[m["series"]] = score.get(m["series"], 0) + m["n"] * m["sim"]
    series = max(score, key=score.get)
    mine = [m for m in matches if m["series"] == series]
    if len(mine) < 2 and not any(m["sim"] >= 0.55 and m["n"] >= 4 for m in mine):
        return None
    data = json.loads((EXAMPLES_DIR / series / "series.json").read_text(encoding="utf-8"))
    names, refs = {}, {}
    for m in sorted(mine, key=lambda m: -m["sim"]):
        names.setdefault(m["ident"], m["character"])
        refs.setdefault(m["character"], m["crop"])
    return {"series": series, "bible": _bible_text(data), "names": names, "refs": refs, "matches": mine}
