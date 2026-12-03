"""Perception layer: turn a video into measured, time-aligned facts (no language model involved).

Output (run_dir/perception.json):
  info      - duration, fps, size
  shots     - [{id, start, end, dur, stats, keyframes:[{t, path}], faces:[...], lines:[...]}]
  faces     - every detected face with box, size, facing, identity cluster, similarity to its cluster
  identities- clusters of faces = characters (count, shots, mean age/gender)
  audio     - word-timed transcript, per-line delivery measurements, level curve
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np

from . import audio as audio_mod
from . import media
from .config import KEYFRAME_LONG_SIDE, LOWRES, WHISPER_MODEL
from .faces import FaceAnalyzer, cluster_identities, facing
from .shots import detect_shots, shot_stats

VERSION = 4
_face_analyzer = None


def _fa():
    global _face_analyzer
    if _face_analyzer is None:
        _face_analyzer = FaceAnalyzer()
    return _face_analyzer


def _keyframe_positions(s, e, fps):
    dur = (e - s) / fps
    first, last = min(e - 1, s + 2), max(s, e - 3)
    mid = (s + e) // 2
    if dur < 1.0:
        idx = {"mid": mid}
        return idx
    idx = {"first": first, "mid": mid, "last": last}
    if dur > 4.0:
        n_extra = min(5, int(dur / 2.5))
        for k in range(1, n_extra + 1):
            idx[f"x{k}"] = s + int((e - s) * k / (n_extra + 1))
    return idx


def perceive(video_path, run_dir, progress=lambda stage, frac: None, force=False):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / "perception.json"
    if out_path.exists() and not force:
        from .llm import read_json
        data = read_json(out_path)
        if data and data.get("version") == VERSION:
            return data
    timings = {}
    t0 = time.time()
    info = media.probe(video_path)
    fps = info["fps"]

    # ---- shots -------------------------------------------------------------------------------------------------
    progress("Finding shots", 0.02)
    frames = media.decode_lowres(video_path, fps, LOWRES)
    bounds, _ = detect_shots(frames, fps)
    shots = []
    for i, (s, e) in enumerate(bounds):
        shots.append({"id": i + 1, "f0": s, "f1": e, "start": round(s / fps, 2), "end": round(e / fps, 2),
                      "dur": round((e - s) / fps, 2), "stats": shot_stats(frames, s, e)})
    timings["shots"] = round(time.time() - t0, 1)

    # ---- keyframes -------------------------------------------------------------------------------------------
    progress("Extracting keyframes", 0.08)
    t1 = time.time()
    wanted = {}
    for sh in shots:
        sh["kf_idx"] = _keyframe_positions(sh["f0"], sh["f1"], fps)
        for k, fi in sh["kf_idx"].items():
            wanted[fi] = True
    paths = media.extract_frames(video_path, list(wanted), fps, run_dir / "frames", KEYFRAME_LONG_SIDE)
    for sh in shots:
        sh["keyframes"] = [{"role": k, "frame": fi, "t": round(fi / fps, 2), "path": str(paths[fi].relative_to(run_dir))}
                           for k, fi in sorted(sh["kf_idx"].items(), key=lambda kv: kv[1])]
        del sh["kf_idx"]
    timings["keyframes"] = round(time.time() - t1, 1)

    # ---- faces -------------------------------------------------------------------------------------------------
    progress("Analysing faces", 0.15)
    t2 = time.time()
    fa = _fa()
    faces, embs = [], []
    (run_dir / "faces").mkdir(exist_ok=True)
    for sh in shots:
        for kf in sh["keyframes"]:
            img = cv2.imread(str(run_dir / kf["path"]))
            H, W = img.shape[:2]
            dets, kpss = fa.detect(img, thresh=0.55)
            good = [(d, k) for d, k in zip(dets, kpss) if (d[3] - d[1]) >= 0.035 * H]
            if not good:
                continue
            emb, _ = fa.embed(img, [k for _, k in good])
            for (d, k), e in zip(good, emb):
                x1, y1, x2, y2, sc = [float(v) for v in d]
                g, age = fa.age_gender(img, d)
                fid = len(faces)
                bw, bh = x2 - x1, y2 - y1
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                side = max(bw, bh) * 1.6
                cx1, cy1 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
                crop = img[cy1:int(min(H, cy + side / 2)), cx1:int(min(W, cx + side / 2))]
                cpath = run_dir / "faces" / f"face{fid:05d}.jpg"
                cv2.imwrite(str(cpath), cv2.resize(crop, (192, 192)), [cv2.IMWRITE_JPEG_QUALITY, 90])
                faces.append({"id": fid, "shot": sh["id"], "t": kf["t"], "role": kf["role"], "score": round(sc, 3),
                              "box": [round(x1 / W, 4), round(y1 / H, 4), round(x2 / W, 4), round(y2 / H, 4)],
                              "height": round(bh / H, 4), "cx": round(cx / W, 3), "cy": round(cy / H, 3),
                              "yaw": round(facing(k), 2), "gender": g, "age": round(age, 1),
                              "crop": str(cpath.relative_to(run_dir))})
                embs.append(e)
    embs = np.array(embs, np.float32) if embs else np.zeros((0, 512), np.float32)
    np.save(run_dir / "face_emb.npy", embs)
    labels = cluster_identities(embs)
    identities = []
    for lab in sorted(set(labels.tolist())):
        members = [i for i, l in enumerate(labels) if l == lab]
        cen = embs[members].mean(0)
        cen /= np.linalg.norm(cen) + 1e-9
        for i in members:
            faces[i]["ident"] = int(lab)
            faces[i]["sim"] = round(float(embs[i] @ cen), 3)
        identities.append({"ident": int(lab), "n": len(members), "shots": sorted({faces[i]["shot"] for i in members}),
                           "gender": max(("F", "M"), key=lambda g: sum(faces[i]["gender"] == g for i in members)),
                           "age": round(float(np.median([faces[i]["age"] for i in members])), 1),
                           "mean_height": round(float(np.mean([faces[i]["height"] for i in members])), 3)})
    identities.sort(key=lambda x: -x["n"])
    for sh in shots:
        sh["face_ids"] = [f["id"] for f in faces if f["shot"] == sh["id"]]
    timings["faces"] = round(time.time() - t2, 1)

    # ---- audio -------------------------------------------------------------------------------------------------
    progress("Transcribing and measuring audio", 0.25)
    t3 = time.time()
    wav = run_dir / "audio16k.wav"
    aud = None
    if info["has_audio"] and media.extract_audio(video_path, wav):
        from . import llm
        for m in llm.loaded_models():  # free VRAM for Whisper; Ollama reloads models when needed
            llm.unload(m)
        aud = audio_mod.analyze(wav, WHISPER_MODEL)
        audio_mod.unload()
        for sh in shots:
            sh["line_ids"] = [i for i, ln in enumerate(aud["lines"]) if ln["start"] < sh["end"] and ln["end"] > sh["start"]]
    timings["audio"] = round(time.time() - t3, 1)

    data = {"version": VERSION, "video": str(video_path), "info": info, "shots": shots, "faces": faces,
            "identities": identities, "audio": aud, "timings": timings}
    from .llm import write_json
    write_json(out_path, data, indent=1)
    return data


def perceive_isolated(video_path, run_dir, progress=lambda stage, frac: None):
    """Run perception in a child process so the GPU memory held by ONNX Runtime and Whisper is released before
    the language models load (on Windows a long-lived process keeps its CUDA allocations)."""
    import subprocess
    import sys
    out_path = Path(run_dir) / "perception.json"
    if out_path.exists():
        from .llm import read_json
        data = read_json(out_path)
        if data and data.get("version") == VERSION:
            return data
    progress("Measuring shots, faces and audio", 0.05)
    root = Path(__file__).resolve().parent.parent
    r = subprocess.run([sys.executable, "-m", "reviewer.perceive", str(video_path), str(run_dir)], cwd=root,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0 or not out_path.exists():
        raise RuntimeError(f"perception failed: {r.stderr[-800:]}")
    return json.loads(out_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import sys
    perceive(sys.argv[1], sys.argv[2])
