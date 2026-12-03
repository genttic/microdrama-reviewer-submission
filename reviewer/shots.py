"""Shot boundary detection on low-res frames, robust to flashes, plus per-shot visual statistics.

AI-generated microdramas are cut from separately generated clips, so the shot is the natural unit:
consistency errors happen across shots, generation artifacts inside them.
"""
import cv2
import numpy as np


def _features(frames):
    hists, grays = [], []
    for f in frames:
        hsv = cv2.cvtColor(f, cv2.COLOR_RGB2HSV)
        h = cv2.calcHist([hsv], [0, 1, 2], None, [12, 6, 6], [0, 180, 0, 256, 0, 256]).ravel()
        hists.append(h / (h.sum() + 1e-6))
        grays.append(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0)
    return np.array(hists), np.array(grays)


def _dist(hists, grays, a, b):
    """Combined appearance distance between frames a and b in [0, ~1]."""
    hd = 0.5 * np.abs(hists[a] - hists[b]).sum()            # histogram L1/2 in [0,1]
    ga, gb = grays[a], grays[b]
    za = (ga - ga.mean()) / (ga.std() + 1e-3)
    zb = (gb - gb.mean()) / (gb.std() + 1e-3)
    corr = float((za * zb).mean())                          # structural similarity of the layout
    return 0.5 * hd + 0.5 * (1 - max(corr, -1.0)) / 2


def detect_shots(frames, fps, min_shot=0.3):
    """Returns list of (start_frame, end_frame_exclusive)."""
    n = len(frames)
    if n < 2:
        return [(0, n)]
    hists, grays = _features(frames)
    d = np.zeros(n)
    for t in range(1, n):
        d[t] = _dist(hists, grays, t - 1, t)
    cuts = []
    w = int(round(fps * 0.5))
    for t in range(1, n):
        lo, hi = max(1, t - w), min(n, t + w + 1)
        neigh = np.concatenate([d[lo:t], d[t + 1:hi]])
        base = np.median(neigh) if len(neigh) else 0.0
        if d[t] < 0.18 or d[t] < 3.0 * base + 0.06:
            continue
        # persistence: the change must hold a few frames later (rules out single-frame glitches)
        a, b = max(0, t - 2), min(n - 1, t + 2)
        if _dist(hists, grays, a, b) < 0.15:
            continue
        # flash filter: if the picture returns to the pre-cut look within ~0.5 s it was a flash, not a cut
        pre = max(0, t - 1)
        back = [_dist(hists, grays, pre, k) for k in range(t + 2, min(n, t + int(fps * 0.5)))]
        if back and min(back) < 0.08:
            continue
        if cuts and (t - cuts[-1]) < fps * min_shot:
            if d[t] > d[cuts[-1]]:
                cuts[-1] = t
            continue
        cuts.append(t)
    bounds = [0] + cuts + [n]
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)], d


def shot_stats(frames, s, e):
    seg = frames[s:e].astype(np.float32)
    gray = seg.mean(axis=3)
    motion = float(np.abs(np.diff(gray, axis=0)).mean() / 255.0) if e - s > 1 else 0.0
    # motion over time to spot shots where nothing happens
    if e - s > 2:
        per = np.abs(np.diff(gray, axis=0)).mean(axis=(1, 2)) / 255.0
        still_frac = float((per < 0.004).mean())
    else:
        still_frac = 1.0
    hsv = np.array([cv2.cvtColor(f, cv2.COLOR_RGB2HSV) for f in frames[s:e:max(1, (e - s) // 8)]]).astype(np.float32)
    r, g, b = seg[..., 0].mean(), seg[..., 1].mean(), seg[..., 2].mean()
    return {
        "motion": round(motion, 4),
        "still_frac": round(still_frac, 3),
        "brightness": round(float(gray.mean() / 255.0), 3),
        "saturation": round(float(hsv[..., 1].mean() / 255.0), 3),
        "warmth": round(float((r - b) / 255.0), 3),
        "black": bool(gray.mean() < 12),
    }
