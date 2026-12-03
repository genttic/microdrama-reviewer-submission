"""Comparison-based visual reviewers.

Remembering a face across two minutes is hard for any model; comparing a grid of crops is easy. So:
- consistency: every appearance of a face-recognition cluster in one labelled grid ("which of these differs?"),
  plus pairs of clusters that might be the same character rendered differently;
- continuity: last frame of a shot next to the first frame of the next shot;
- defects: each shot rated for how artificial it looks, keeping only the worst shots of the episode.
"""
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from . import llm
from .config import LLM_WORKERS, MODEL_FAST, MODEL_STRONG
from .screenplay import fmt_t


def _jpeg(img_bgr, q=90):
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
    return buf.tobytes()


def _label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(img, text, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


# ---------------------------------------------------------------- character consistency -----------------------------
GALLERY_SCHEMA = {"type": "object", "properties": {
    "same_person_throughout": {"type": "boolean"},
    "different": {"type": "array", "items": {"type": "object", "properties": {
        "label": {"type": "string"}, "difference": {"type": "string"}}, "required": ["label", "difference"]}}},
    "required": ["same_person_throughout", "different"]}

GALLERY_PROMPT = """These face crops were grouped by a face-recognition tool as ONE character, taken from different shots of an AI-generated drama episode (label = crop letter and timecode).
In AI-generated video a character's face, hair colour or style, makeup (e.g. eye bags), or apparent age sometimes changes between shots. Compare the crops carefully. Ignore differences caused only by lighting, angle, expression or image quality.
List the crops (by letter) where the character clearly looks different from the others, and say what differs. If they all look like the same person with the same look, return an empty list."""

PAIR_SCHEMA = {"type": "object", "properties": {
    "same_character": {"type": "boolean"}, "looks_different": {"type": "boolean"}, "difference": {"type": "string"}},
    "required": ["same_character", "looks_different", "difference"]}

PAIR_PROMPT = """Top row: a character as seen in some shots. Bottom row: a person from other shots of the same AI-generated episode.
Judging by clothing, hairstyle, body and context, is the bottom row meant to be the SAME character as the top row? If yes, does their face or look visibly differ (as if the AI generated a different face)? Ignore lighting and angle."""


def _faces_by_ident(perc):
    by = {}
    for f in perc["faces"]:
        by.setdefault(f.get("ident"), []).append(f)
    return by


def _pick(faces, k):
    """One good crop per shot (largest, most frontal), at most k, in time order."""
    best = {}
    for f in faces:
        score = f["height"] * (1.2 - f["yaw"])
        if f["shot"] not in best or score > best[f["shot"]][0]:
            best[f["shot"]] = (score, f)
    picks = sorted((v[1] for v in best.values()), key=lambda f: f["t"])
    if len(picks) > k:
        idx = np.linspace(0, len(picks) - 1, k).round().astype(int)
        picks = [picks[i] for i in idx]
    return picks


def _grid(run_dir, faces, labels, size=200, cols=4):
    tiles = []
    for f, lab in zip(faces, labels):
        img = cv2.resize(cv2.imread(str(Path(run_dir) / f["crop"])), (size, size))
        tiles.append(_label(img, lab))
    while len(tiles) % cols:
        tiles.append(np.zeros((size, size, 3), np.uint8))
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


REF_NOTE = ("\nThe first crop, labelled REF, is the character's approved reference look from the series cast sheet; "
            "also list episode crops that do not match it.")


def _ref_tile(path, size=200):
    img = cv2.resize(cv2.imread(str(path)), (size, size))
    return _label(img, "REF")


def consistency(perc, run_dir, shots_by_id, ser=None, max_issues=2):
    by = _faces_by_ident(perc)
    names = (ser or {}).get("names") or {}
    refs = (ser or {}).get("refs") or {}
    emb = np.load(Path(run_dir) / "face_emb.npy") if (Path(run_dir) / "face_emb.npy").exists() else None
    jobs = []
    # 1) within-cluster galleries
    for ident, fs in by.items():
        good = [f for f in fs if f["yaw"] < 0.7 and f["height"] >= 0.06]
        if len({f["shot"] for f in good}) < 3:
            continue
        picks = _pick(good, 8)
        labels = [f"{chr(65 + i)} {fmt_t(f['t'])}" for i, f in enumerate(picks)]
        name = names.get(ident)
        grid = _grid(run_dir, picks, labels)
        if name and refs.get(name):
            ref = _ref_tile(refs[name], grid.shape[0] if grid.shape[0] <= 400 else 200)
            ref = cv2.resize(ref, (int(ref.shape[1] * grid.shape[0] / ref.shape[0]), grid.shape[0]))
            grid = np.hstack([ref, np.zeros((grid.shape[0], 10, 3), np.uint8), grid])
        jobs.append(("gallery", picks, labels, _jpeg(grid), name, bool(name and refs.get(name))))
    # 2) cluster pairs that may be the same character rendered differently
    if emb is not None and len(emb):
        cents = {}
        for ident, fs in by.items():
            good = [f for f in fs if f["yaw"] < 0.7 and f["height"] >= 0.06]
            if len(good) >= 2:
                v = emb[[f["id"] for f in good]].mean(0)
                cents[ident] = (v / (np.linalg.norm(v) + 1e-9), good)
        ids = sorted(cents, key=lambda i: -len(cents[i][1]))
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                sim = float(cents[a][0] @ cents[b][0])
                ga, gb = cents[a][1], cents[b][1]
                same_name = names.get(a) is not None and names.get(a) == names.get(b)
                if same_name or (0.18 <= sim < 0.45 and ga[0]["gender"] == gb[0]["gender"]):
                    top, bot = _pick(ga, 4), _pick(gb, 4)
                    img = np.vstack([_grid(run_dir, top, [fmt_t(f["t"]) for f in top], 180, 4),
                                     _grid(run_dir, bot, [fmt_t(f["t"]) for f in bot], 180, 4)])
                    jobs.append(("pair", bot, None, _jpeg(img), names.get(a), same_name))

    def call(job):
        kind, faces, labels, img, name, strong = job
        who = name or "The character"
        if kind == "gallery":
            prompt = GALLERY_PROMPT + (REF_NOTE if strong else "")
            res = llm.chat(MODEL_STRONG, prompt, media=[img], schema=GALLERY_SCHEMA, temperature=0.0, num_predict=600)
            out = []
            for d in (res or {}).get("different", []):
                lab = (d.get("label") or "").strip()[:1].upper()
                k = ord(lab) - 65 if lab and lab != "R" else -1
                if 0 <= k < len(faces) and len(faces) >= 3:
                    f = faces[k]
                    out.append({"t": f["t"], "shot": f["shot"], "category": "Character consistency",
                                "description": f"{who} looks different here than in the rest of the episode "
                                               f"({d.get('difference', '').strip().rstrip('.')}); regenerate the shot to "
                                               "match the established look.",
                                "severity": "critical", "confidence": 0.6 if strong else 0.55,
                                "source": "visual:gallery"})
            return out
        res = llm.chat(MODEL_STRONG, PAIR_PROMPT, media=[img], schema=PAIR_SCHEMA, temperature=0.0, num_predict=300)
        if res and (res.get("same_character") or strong) and res.get("looks_different"):
            f = faces[0]
            return [{"t": f["t"], "shot": f["shot"], "category": "Character consistency",
                     "description": f"{who} looks like a different person here "
                                    f"({res.get('difference', '').strip().rstrip('.')}); keep the face consistent with "
                                    "earlier shots.", "severity": "critical", "confidence": 0.6 if strong else 0.5,
                     "source": "visual:pair"}]
        return []

    out = []
    with ThreadPoolExecutor(LLM_WORKERS) as ex:
        for r in ex.map(llm.safe(call, default=[], label="visual check"), jobs):
            out += r
    out.sort(key=lambda c: -c["confidence"])
    return out[:max_issues]


# ---------------------------------------------------------------- continuity ----------------------------------------
CONT_SCHEMA = {"type": "object", "properties": {
    "same_scene": {"type": "boolean"},
    "errors": {"type": "array", "items": {"type": "object", "properties": {
        "what": {"type": "string"}, "kind": {"type": "string", "enum": ["wardrobe_hair", "wet_dirty_injury", "prop",
                                                                           "position", "set", "lighting_time",
                                                                           "emotion"]}},
        "required": ["what", "kind"]}}}, "required": ["same_scene", "errors"]}

CONT_PROMPT = """Left: the last frame of shot A. Right: the first frame of the next shot B, from an AI-generated drama (they play back to back).
1) same_scene: are A and B in the same place and moment?
2) If so, list continuity errors a careful editor would catch: a person's clothing or hair changes, they are suddenly wet/dry/clean/dirty/injured, a prop appears/disappears/changes, the set changes, lighting or time of day jumps, or the same person's emotional state jumps without reason.
Do NOT report normal changes of camera angle, framing or who is in frame. Only clear, visible errors; otherwise an empty list."""


def continuity(shots, run_dir, max_issues=2):
    jobs = []
    for a, b in zip(shots, shots[1:]):
        if a["black"] or b["black"] or not a["keyframes"] or not b["keyframes"]:
            continue
        la = cv2.imread(str(Path(run_dir) / a["keyframes"][-1]["path"]))
        fb = cv2.imread(str(Path(run_dir) / b["keyframes"][0]["path"]))
        h = 640
        la = cv2.resize(la, (int(la.shape[1] * h / la.shape[0]), h))
        fb = cv2.resize(fb, (int(fb.shape[1] * h / fb.shape[0]), h))
        img = np.hstack([_label(la, f"A end {fmt_t(a['end'])}"), np.zeros((h, 8, 3), np.uint8), _label(fb, f"B start {fmt_t(b['start'])}")])
        jobs.append((a, b, _jpeg(img)))

    def call(job):
        a, b, img = job
        res = llm.chat(MODEL_FAST, CONT_PROMPT, media=[img], schema=CONT_SCHEMA, temperature=0.0, num_predict=500)
        out = []
        if not res or not res.get("same_scene"):
            return out
        dl = abs(a["brightness"] - b["brightness"]) + abs(a["warmth"] - b["warmth"])
        shared = set(a.get("idents") or []) & set(b.get("idents") or [])
        for e in res.get("errors", []):
            kind = e.get("kind")
            if kind == "lighting_time" and dl < 0.08:
                continue  # claimed lighting jump not supported by the measured frames
            if kind in ("wardrobe_hair", "wet_dirty_injury", "emotion") and not shared:
                continue  # no face seen on both sides of the cut: likely comparing two different people
            cat = "Continuity"
            out.append({"t": round(b["start"] + 0.3, 2), "shot": b["id"], "category": cat,
                        "description": f"Continuity break from the previous shot: {e.get('what', '').strip().rstrip('.')}; "
                                       "match it to the shot before.",
                        "severity": "critical" if kind in ("wardrobe_hair", "wet_dirty_injury", "prop") else "minor",
                        "confidence": 0.45, "source": f"visual:continuity:{kind}"})
        return out

    out = []
    with ThreadPoolExecutor(LLM_WORKERS) as ex:
        for r in ex.map(llm.safe(call, default=[], label="visual check"), jobs):
            out += r
    # Props, sets and positions were almost always misread by the small model on the dev episodes (2 hits in 172);
    # keep person- and light-related breaks, which are gated above, at most two per episode.
    keep = [c for c in out if c["source"].split(":")[-1] in ("wardrobe_hair", "wet_dirty_injury", "emotion",
                                                              "lighting_time")]
    return keep[:max_issues]


# ---------------------------------------------------------------- visual defects ------------------------------------
DEFECT_SCHEMA = {"type": "object", "properties": {
    "artificial_score": {"type": "integer", "minimum": 1, "maximum": 5},
    "worst_problem": {"type": "string"}}, "required": ["artificial_score", "worst_problem"]}

DEFECT_PROMPT = """Frames from one shot of an AI-generated drama. How obviously AI-generated / unrealistic does this shot look to a viewer?
1 = looks like real filmed footage, 5 = obviously fake. Consider: waxy or plastic skin, uncanny or distorted faces, bodies moving or falling unnaturally, objects floating, merging or defying physics, a figure or effect that looks pasted in or too sharp, warped backgrounds, garbled text.
Give the score and the single most visible problem ("none" if it looks real)."""


def defects(shots, run_dir, max_issues=None):
    jobs = []
    for s in shots:
        if s["black"] or s["dur"] < 0.4 or not s["keyframes"]:
            continue
        kfs = s["keyframes"]
        pick = [kfs[len(kfs) // 2]] if len(kfs) < 3 else [kfs[0], kfs[len(kfs) // 2]]
        imgs = []
        for kf in pick:
            im = Image.open(Path(run_dir) / kf["path"]).convert("RGB")
            sc = 896 / max(im.size)
            im = im.resize((int(im.width * sc), int(im.height * sc)), Image.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=90)
            imgs.append(buf.getvalue())
        jobs.append((s, imgs))

    def call(job):
        s, imgs = job
        res = llm.chat(MODEL_FAST, DEFECT_PROMPT, media=imgs, schema=DEFECT_SCHEMA, temperature=0.0, num_predict=200)
        return s, res or {}

    scored = []
    call_safe = llm.safe(call, default=lambda job: (job[0], {}), label="defect rating")
    with ThreadPoolExecutor(LLM_WORKERS) as ex:
        for s, res in ex.map(call_safe, jobs):
            sc = int(res.get("artificial_score", 1) or 1)
            prob = (res.get("worst_problem") or "").strip()
            if sc >= 4 and prob and prob.lower() != "none":
                scored.append((sc, s, prob))
    scored.sort(key=lambda x: (-x[0], x[1]["start"]))
    dur = shots[-1]["end"] if shots else 60
    k = max_issues or max(2, int(dur / 40))
    out = []
    for sc, s, prob in scored[:k]:
        out.append({"t": round(s["start"] + min(1.0, s["dur"] / 2), 2), "shot": s["id"], "category": "Visual defect",
                    "description": f"Looks visibly AI-generated: {prob.rstrip('.')}; regenerate or replace this shot.",
                    "severity": "critical" if sc == 5 else "minor", "confidence": 0.4 + 0.1 * (sc - 3),
                    "source": "visual:defect"})
    return out
