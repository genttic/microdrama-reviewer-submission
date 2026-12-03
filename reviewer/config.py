"""Paths, model names and tunables. Everything runs locally; override with environment variables."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(os.environ.get("REVIEWER_MODELS", ROOT / "models"))
RUNS_DIR = Path(os.environ.get("REVIEWER_RUNS", ROOT / "runs"))
EXAMPLES_DIR = Path(os.environ.get("EXAMPLES_DIR", ROOT.parent / "microdrama-review-examples"))

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
# Fast multimodal model (vision + audio) for per-shot description and per-line listening.
MODEL_FAST = os.environ.get("MODEL_FAST", "gemma4:12b")
# Stronger model for the editorial critic and the verifier.
MODEL_STRONG = os.environ.get("MODEL_STRONG", "gemma4:26b-a4b-it-qat")
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "large-v3")
LLM_WORKERS = int(os.environ.get("LLM_WORKERS", "3"))

LOWRES = (72, 128)          # analysis frames (w, h), used for cuts and motion
KEYFRAME_LONG_SIDE = 1280   # keyframes sent to the vision model / face detector
