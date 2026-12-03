"""Video/audio I/O with the ffmpeg binary bundled by imageio-ffmpeg (no system install needed)."""
import hashlib
import subprocess
from pathlib import Path

import av
import cv2
import imageio_ffmpeg
import numpy as np

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def file_hash(path, chunk=1 << 20):
    """Stable id for caching: sha1 of size + first/last 4 MB (fast on big files)."""
    p = Path(path)
    h = hashlib.sha1(str(p.stat().st_size).encode())
    with open(p, "rb") as f:
        h.update(f.read(4 * chunk))
        if p.stat().st_size > 8 * chunk:
            f.seek(-4 * chunk, 2)
            h.update(f.read(4 * chunk))
    return h.hexdigest()[:16]


def probe(path):
    with av.open(str(path)) as c:
        v = next((s for s in c.streams if s.type == "video"), None)
        a = next((s for s in c.streams if s.type == "audio"), None)
        if v is None:
            raise ValueError("no video stream")
        dur = float(c.duration / av.time_base) if c.duration else float(v.duration * v.time_base)
        fps = float(v.average_rate) if v.average_rate else 30.0
        return {
            "duration": round(dur, 3),
            "fps": round(fps, 3),
            "width": v.codec_context.width,
            "height": v.codec_context.height,
            "vcodec": v.codec_context.name,
            "has_audio": a is not None,
        }


def decode_lowres(path, fps, size):
    """All frames at the source rate, downscaled to size=(w, h). Returns uint8 array (N, h, w, 3) RGB."""
    w, h = size
    cmd = [FFMPEG, "-v", "error", "-i", str(path), "-vf", f"fps={fps},scale={w}:{h}:flags=area",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    n = len(raw) // (w * h * 3)
    return np.frombuffer(raw[: n * w * h * 3], np.uint8).reshape(n, h, w, 3)


def extract_audio(path, wav_path, sr=16000):
    cmd = [FFMPEG, "-v", "error", "-y", "-i", str(path), "-vn", "-ac", "1", "-ar", str(sr), "-f", "wav", str(wav_path)]
    r = subprocess.run(cmd, capture_output=True)
    return r.returncode == 0 and Path(wav_path).exists() and Path(wav_path).stat().st_size > 1000


def extract_frames(path, frame_indices, fps, out_dir, long_side):
    """Save the given frame indices (index = round(time * fps)) as JPEGs in one decode pass. Returns {index: path}."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    want = sorted(set(int(i) for i in frame_indices))
    result = {i: out_dir / f"f{i:06d}.jpg" for i in want if (out_dir / f"f{i:06d}.jpg").exists()}
    todo = [i for i in want if i not in result]
    if not todo:
        return result
    todo_set, last = set(todo), max(todo)
    with av.open(str(path)) as c:
        v = c.streams.video[0]
        v.thread_type = "AUTO"
        t0 = None
        prev_i = -1
        for frame in c.decode(v):
            if frame.time is None:
                continue
            if t0 is None:
                t0 = frame.time
            i = int(round((frame.time - t0) * fps))
            # fill indices skipped by variable frame timing with the nearest decoded frame
            hits = [k for k in range(prev_i + 1, i + 1) if k in todo_set]
            prev_i = max(prev_i, i)
            if hits:
                w, h = frame.width, frame.height
                s = long_side / max(w, h)
                img = frame.reformat(width=int(w * s) // 2 * 2, height=int(h * s) // 2 * 2, format="bgr24").to_ndarray()
                for k in hits:
                    dst = out_dir / f"f{k:06d}.jpg"
                    cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                    result[k] = dst
            if i >= last:
                break
    return result


def transcode_for_web(src, dst):
    """H.264/AAC MP4 with faststart so any browser can play and seek it. Uses NVENC when available."""
    for venc in (["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23"], ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"]):
        cmd = [FFMPEG, "-v", "error", "-y", "-i", str(src), *venc, "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
               "-movflags", "+faststart", str(dst)]
        if subprocess.run(cmd, capture_output=True).returncode == 0:
            return True
    return False


def read_image(path):
    return cv2.imread(str(path))
