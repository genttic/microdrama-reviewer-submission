"""The 'standard approach' baseline, reproduced locally for comparison: evenly sampled frames (one every 2 s,
with their timestamps) plus the transcript, sent to one vision model with one prompt."""
from pathlib import Path

from . import llm, media
from .config import MODEL_STRONG
from .describe import img_bytes

SCHEMA = {"type": "object", "properties": {"issues": {"type": "array", "items": {"type": "object", "properties": {
    "timecode_seconds": {"type": "number"}, "category": {"type": "string"}, "description": {"type": "string"},
    "severity": {"type": "string", "enum": ["critical", "minor"]}},
    "required": ["timecode_seconds", "category", "description", "severity"]}}}, "required": ["issues"]}

PROMPT = """You are an experienced content strategist reviewing a cut of a vertical AI-generated microdrama episode before release.
The attached images are frames sampled every {step:.0f} seconds, in order; frame k is at {times}.
Transcript of the audio (seconds):
{transcript}

Write the timecoded notes a strategist would give the editor: character consistency (face, hair, outfit, age changing between shots), continuity (props, location, lighting, time of day), visual defects (distorted hands/faces, glitches, illegible text, lip-sync), audio (wrong/missing voice, abrupt cuts, volume jumps), story (weak hook, slow stretches, unclear moments, weak cliffhanger), pacing and performance.
Each issue: timecode_seconds, category, a one-sentence description, severity (critical or minor)."""


def run(video_path, perc, run_dir, step=2.0, max_frames=60, model=MODEL_STRONG):
    info = perc["info"]
    dur, fps = info["duration"], info["fps"]
    step = max(step, dur / max_frames)
    times = [round(i * step + step / 2, 2) for i in range(int(dur / step))]
    paths = media.extract_frames(video_path, [int(t * fps) for t in times], fps, Path(run_dir) / "frames", 1280)
    imgs = [img_bytes(paths[int(t * fps)], 512) for t in times]
    lines = (perc.get("audio") or {}).get("lines", [])
    transcript = "\n".join(f"[{ln['start']:.1f}-{ln['end']:.1f}] {ln['text']}" for ln in lines) or "(no speech)"
    prompt = PROMPT.format(step=step, times=", ".join(f"{k + 1}:{t:.0f}s" for k, t in enumerate(times)),
                           transcript=transcript)
    res = llm.chat(model, prompt, media=imgs, schema=SCHEMA, temperature=0.2, num_ctx=24576, num_predict=3500)
    issues = []
    for it in (res or {}).get("issues", []):
        issues.append({"t": float(it.get("timecode_seconds", 0)), "category": it.get("category", ""),
                       "description": it.get("description", ""), "severity": it.get("severity", "minor"),
                       "source": "baseline"})
    return issues
