"""Web app: upload an episode, watch the review progress, inspect the notes next to the player.

Run:  .venv\\Scripts\\python -m uvicorn app.server:app --host 0.0.0.0 --port 8000
"""
import json
import queue
import shutil
import subprocess
import sys
import threading
import time
import traceback
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reviewer import media, pipeline  # noqa: E402
from reviewer.config import RUNS_DIR  # noqa: E402

UPLOADS = RUNS_DIR / "uploads"
JOBS = RUNS_DIR / "jobs"
for d in (UPLOADS, JOBS):
    d.mkdir(parents=True, exist_ok=True)
MAX_BYTES = 2 * 1024 ** 3
CHUNK_MAX = 16 * 1024 ** 2
ALLOWED = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}

_q: "queue.Queue[str]" = queue.Queue()
_lock = threading.Lock()
_running = {"job": None}


# ---------------------------------------------------------------------------------------------- job store ----------
def _job_path(job_id):
    return JOBS / f"{job_id}.json"


def load_job(job_id):
    p = _job_path(job_id)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def save_job(job):
    tmp = _job_path(job["id"]).with_suffix(".tmp")
    tmp.write_text(json.dumps(job, indent=1), encoding="utf-8")
    tmp.replace(_job_path(job["id"]))


def update_job(job_id, **kw):
    with _lock:
        job = load_job(job_id)
        job.update(kw)
        save_job(job)
        return job


# ---------------------------------------------------------------------------------------------- worker -------------
def _prepare_playback(src, dst):
    """Browser-playable MP4: remux H.264 sources (fast), transcode anything else."""
    info = media.probe(src)
    if info["vcodec"] == "h264" and src.suffix.lower() in (".mp4", ".m4v", ".mov"):
        cmd = [media.FFMPEG, "-v", "error", "-y", "-i", str(src), "-c", "copy", "-movflags", "+faststart", str(dst)]
        if subprocess.run(cmd, capture_output=True).returncode == 0:
            return
    if not media.transcode_for_web(src, dst):
        shutil.copy(src, dst)


def worker():
    while True:
        job_id = _q.get()
        _running["job"] = job_id
        job = load_job(job_id)
        try:
            src = Path(job["upload_path"])
            play = UPLOADS / f"{job_id}_play.mp4"
            update_job(job_id, status="running", stage="Preparing video", progress=0.01, started=time.time())
            _prepare_playback(src, play)
            update_job(job_id, video_url=f"/media/{job_id}")

            def progress(stage, frac):
                update_job(job_id, stage=stage, progress=round(frac, 3))

            res = pipeline.review(src, mode="full", progress=progress)
            update_job(job_id, status="done", stage="Done", progress=1.0, issues=res["issues"], info=res["info"],
                       seconds=round(time.time() - job["created"], 1), review_seconds=res["seconds"],
                       series=res.get("series"))
        except Exception as e:  # keep the worker alive; surface the error to the page
            traceback.print_exc()
            update_job(job_id, status="error", error=f"{type(e).__name__}: {e}")
        finally:
            _running["job"] = None
            _q.task_done()


@asynccontextmanager
async def lifespan(_app):
    # re-queue anything that was queued or running when the server stopped
    pending = []
    for p in JOBS.glob("*.json"):
        j = json.loads(p.read_text(encoding="utf-8"))
        if j.get("status") in ("queued", "running"):
            pending.append(j)
    for j in sorted(pending, key=lambda j: j["created"]):
        update_job(j["id"], status="queued", stage="Waiting in queue", progress=0.0)
        _q.put(j["id"])
    threading.Thread(target=worker, daemon=True).start()
    yield


app = FastAPI(title="Microdrama Reviewer", lifespan=lifespan)


# ---------------------------------------------------------------------------------------------- upload API ---------
@app.post("/api/upload/init")
async def upload_init(req: Request):
    body = await req.json()
    name = Path(body.get("filename", "episode.mp4")).name
    size = int(body.get("size", 0))
    if Path(name).suffix.lower() not in ALLOWED:
        raise HTTPException(400, "Please upload a video file (mp4, mov, m4v, mkv, webm, avi).")
    if size <= 0 or size > MAX_BYTES:
        raise HTTPException(400, "File is empty or larger than 2 GB.")
    uid = uuid.uuid4().hex[:12]
    (UPLOADS / f"{uid}.part").write_bytes(b"")
    (UPLOADS / f"{uid}.meta").write_text(json.dumps({"filename": name, "size": size, "received": 0}))
    return {"upload_id": uid, "chunk_size": 8 * 1024 ** 2}


@app.put("/api/upload/{uid}/chunk")
async def upload_chunk(uid: str, req: Request, offset: int = 0):
    meta_p, part = UPLOADS / f"{uid}.meta", UPLOADS / f"{uid}.part"
    if not meta_p.exists() or not uid.isalnum():
        raise HTTPException(404, "Unknown upload.")
    meta = json.loads(meta_p.read_text())
    data = await req.body()
    if len(data) > CHUNK_MAX:
        raise HTTPException(413, "Chunk too large.")
    if offset != part.stat().st_size:
        return JSONResponse({"received": part.stat().st_size}, status_code=409)  # client resumes from here
    with open(part, "ab") as f:
        f.write(data)
    meta["received"] = part.stat().st_size
    meta_p.write_text(json.dumps(meta))
    return {"received": meta["received"]}


@app.post("/api/upload/{uid}/complete")
def upload_complete(uid: str):
    meta_p, part = UPLOADS / f"{uid}.meta", UPLOADS / f"{uid}.part"
    if not meta_p.exists() or not uid.isalnum():
        raise HTTPException(404, "Unknown upload.")
    meta = json.loads(meta_p.read_text())
    if part.stat().st_size != meta["size"]:
        raise HTTPException(400, f"Upload incomplete ({part.stat().st_size} of {meta['size']} bytes).")
    dst = UPLOADS / f"{uid}{Path(meta['filename']).suffix.lower()}"
    part.replace(dst)
    meta_p.unlink()
    try:
        info = media.probe(dst)
    except Exception:
        dst.unlink(missing_ok=True)
        raise HTTPException(400, "That file could not be read as a video.")
    if not info.get("duration") or info["duration"] > 15 * 60:
        raise HTTPException(400, "Episodes up to 15 minutes are supported.")
    job = {"id": uid, "filename": meta["filename"], "upload_path": str(dst), "status": "queued",
           "stage": "Waiting in queue", "progress": 0.0, "created": time.time(), "info": info, "issues": None}
    save_job(job)
    _q.put(uid)
    return {"job_id": uid}


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    if not job_id.isalnum():
        raise HTTPException(404)
    job = load_job(job_id)
    if job is None:
        raise HTTPException(404, "Review not found.")
    if job["status"] == "queued":
        ahead = list(_q.queue)
        job["queue_position"] = (ahead.index(job_id) if job_id in ahead else 0) + (1 if _running["job"] else 0)
    job.pop("upload_path", None)
    return job


@app.get("/media/{job_id}")
def media_file(job_id: str):
    if not job_id.isalnum():
        raise HTTPException(404)
    p = UPLOADS / f"{job_id}_play.mp4"
    if not p.exists():
        raise HTTPException(404)
    return FileResponse(p, media_type="video/mp4")


@app.get("/api/health")
def health():
    return {"ok": True, "queue": _q.qsize(), "running": _running["job"]}


app.mount("/", StaticFiles(directory=ROOT / "app" / "static", html=True), name="static")
