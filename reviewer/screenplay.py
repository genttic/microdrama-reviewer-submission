"""Merge measurements and per-shot descriptions into one time-aligned 'screenplay' of the cut.

This is the representation every reviewer reasons over: per shot, what is measured (duration, framing from face
size, who is on screen, motion, light, delivery of the lines heard) and what is seen (the vision model's summary).
"""
import statistics

SCALE_ORDER = ["extreme_close_up", "close_up", "medium_close_up", "medium", "medium_wide", "wide", "extreme_wide"]


def measured_scale(max_face_h):
    """Shot size from the largest face height / frame height (calibrated on 9:16 frames)."""
    if max_face_h is None:
        return None
    if max_face_h >= 0.45:
        return "extreme_close_up"
    if max_face_h >= 0.28:
        return "close_up"
    if max_face_h >= 0.17:
        return "medium_close_up"
    if max_face_h >= 0.10:
        return "medium"
    if max_face_h >= 0.05:
        return "medium_wide"
    return "wide"


def fmt_t(t):
    return f"{int(t // 60)}:{t % 60:04.1f}"


def build(perc, desc, heard=None, names=None):
    """Returns list of shot dicts with merged fields used by rules and critics."""
    faces = perc["faces"]
    aud = perc.get("audio") or {}
    lines = aud.get("lines", [])
    lufs = [ln["lufs"] for ln in lines if ln.get("lufs") is not None and ln["n_words"] >= 3]
    lufs_med = statistics.median(lufs) if lufs else None
    # character labels: identity clusters ordered by screen time
    ident_label = {}
    for k, ident in enumerate(perc["identities"]):
        ident_label[ident["ident"]] = (names or {}).get(ident["ident"]) or f"P{k + 1}"
    out = []
    for sh, d in zip(perc["shots"], desc):
        d = d or {}
        fs = [f for f in faces if f["shot"] == sh["id"]]
        max_h = max((f["height"] for f in fs), default=None)
        frontal = [f for f in fs if f["yaw"] < 0.6]
        scale_m = measured_scale(max_h)
        vlm_scale = d.get("shot_size")
        if scale_m is None:
            scale = vlm_scale if vlm_scale in ("insert", "wide", "extreme_wide") else (vlm_scale or "unknown")
            if vlm_scale in ("close_up", "extreme_close_up", "medium_close_up") and not fs:
                scale = "insert"  # close framing with no detectable face: a detail / body part / object
        else:
            scale = scale_m
        idents = sorted({ident_label.get(f.get("ident")) for f in fs if f.get("ident") is not None} - {None})
        sh_lines = [i for i in sh.get("line_ids", [])]
        line_objs = []
        for i in sh_lines:
            ln = lines[i]
            rel = round(ln["lufs"] - lufs_med, 1) if (ln.get("lufs") is not None and lufs_med is not None) else None
            h = (heard or {}).get(i) or (heard or {}).get(str(i)) or {}
            line_objs.append({**ln, "idx": i, "rel_lufs": rel, "heard": h})
        out.append({
            "id": sh["id"], "start": sh["start"], "end": sh["end"], "dur": sh["dur"],
            # faces visible together in one frame (distinct clusters can be the same person seen from two angles)
            "scale": scale, "vlm_scale": vlm_scale, "max_face_h": max_h,
            "n_faces": max((sum(1 for f in fs if f["t"] == t) for t in {f["t"] for f in fs}), default=0),
            "frontal_faces": len(frontal), "idents": idents,
            "named": sorted({(names or {}).get(f.get("ident")) for f in fs} - {None}),
            "face_cx": [f["cx"] for f in fs], "angle": d.get("angle"), "camera_source": d.get("camera_source"),
            "people": d.get("people", []), "summary": d.get("summary", ""), "action": d.get("action", ""),
            "location": d.get("location", ""), "lighting": d.get("lighting", ""), "objects": d.get("objects", []),
            "text": (d.get("on_screen_text") or "").strip(), "text_readable": d.get("text_readable"),
            "clarity": d.get("clarity"), "clarity_reason": d.get("clarity_reason", ""),
            "anomalies": d.get("anomalies", []), "subject_centered": d.get("subject_centered"),
            "motion": sh["stats"]["motion"], "still_frac": sh["stats"]["still_frac"],
            "brightness": sh["stats"]["brightness"], "warmth": sh["stats"]["warmth"], "black": sh["stats"]["black"],
            "lines": line_objs, "keyframes": sh["keyframes"],
        })
    return out


def shot_text(s, with_measures=True):
    """One compact block per shot for language-model prompts."""
    ppl = "; ".join(f"{p.get('who', '?')} ({p.get('facing', '?')}, {p.get('expression', '?')})" for p in s["people"][:4])
    parts = [f"SHOT {s['id']} [{fmt_t(s['start'])}-{fmt_t(s['end'])}, {s['dur']:.1f}s] {s['scale']}, {s['angle']}, "
             f"{s['camera_source']}"]
    parts.append(f"  Seen: {s['summary']}")
    if s["action"] and s["action"].lower() not in ("nothing", "none", ""):
        parts.append(f"  Action: {s['action']}")
    if ppl:
        parts.append(f"  People: {ppl}")
    if s.get("named"):
        parts.append(f"  Recognised characters: {', '.join(s['named'])}")
    if s["text"]:
        parts.append(f"  On-screen text: \"{s['text']}\"")
    if s["black"]:
        parts.append("  (black frame)")
    for ln in s["lines"]:
        meas = ""
        if with_measures:
            bits = [f"{ln['words_per_s']:.1f} words/s"]
            if ln.get("rel_lufs") is not None:
                bits.append(f"level {ln['rel_lufs']:+.0f} dB vs median")
            if ln.get("f0_st_sd") is not None:
                bits.append(f"pitch variation {ln['f0_st_sd']:.1f} st")
            h = ln.get("heard") or {}
            if h.get("emotion"):
                bits.append(f"sounds {h['emotion']} {h.get('intensity', '?')}/5, {h.get('naturalness', '?')}")
            meas = f" ({', '.join(bits)})"
        parts.append(f"  Line [{fmt_t(ln['start'])}]: \"{ln['text']}\"{meas}")
    if with_measures and s["motion"] < 0.004 and s["dur"] > 2:
        parts.append("  (almost no movement in the frame)")
    return "\n".join(parts)
