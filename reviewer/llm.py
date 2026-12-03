"""Minimal Ollama client: text / image / audio prompts, JSON-schema constrained output, disk cache."""
import base64
import hashlib
import json
import re
import threading
import time
from pathlib import Path

import httpx

from .config import MODEL_FAST, MODEL_STRONG, OLLAMA_URL, ROOT

CACHE_DIR = ROOT / "runs" / "_llm_cache"
FIXED_CTX = {MODEL_FAST: 8192, MODEL_STRONG: 16384}
_client = httpx.Client(timeout=httpx.Timeout(420.0, connect=10.0))
_lock = threading.Lock()
STATS = {"calls": 0, "cached": 0, "seconds": 0.0, "prompt_tokens": 0, "output_tokens": 0}


def _media_b64(m):
    if isinstance(m, (bytes, bytearray)):
        data = bytes(m)
    else:
        data = Path(m).read_bytes()
    return base64.b64encode(data).decode(), hashlib.sha1(data).hexdigest()


def read_json(path):
    """JSON from disk, or None if the file is missing or damaged (e.g. truncated by a power cut)."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_json(path, data, indent=None):
    """Atomic write: a crash mid-write leaves the previous file (or none), never a truncated one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(data, indent=indent), encoding="utf-8")
    tmp.replace(path)


def parse_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"(\{.*\}|\[.*\])", text, re.S)
        if m:
            try:
                return json.loads(m.group(1))
            except json.JSONDecodeError:
                pass
    return None


def chat(model, prompt, media=None, system=None, schema=None, think=False, temperature=0.2, num_ctx=8192,
         num_predict=None, cache=True, keep_alive="15m", retries=4, seed=None):
    """Returns parsed JSON when `schema` is given (dict/list or None on failure), else the text.
    `seed` makes a sampled call reproducible (and gives it its own cache entry)."""
    media = media or []
    enc = [_media_b64(m) for m in media]
    key_parts = [model, system, prompt, schema, think, temperature, num_ctx, num_predict, [h for _, h in enc]]
    if seed is not None:
        key_parts.append({"seed": seed})
    key_src = json.dumps(key_parts, sort_keys=True)
    key = hashlib.sha1(key_src.encode()).hexdigest()
    cpath = CACHE_DIR / key[:2] / f"{key}.json"
    if cache and cpath.exists():
        res = read_json(cpath)
        if res is not None and "content" in res:
            with _lock:
                STATS["cached"] += 1
            return parse_json(res["content"]) if schema is not None else res["content"]

    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msg = {"role": "user", "content": prompt}
    if enc:
        msg["images"] = [b for b, _ in enc]
    msgs.append(msg)
    # One context size per model: Ollama reloads a model whenever num_ctx changes, which costs 10-30 s per switch.
    # (The cache key above keeps the caller's value, so cached results stay valid.)
    opts = {"temperature": temperature, "num_ctx": max(num_ctx, FIXED_CTX.get(model, 0))}
    if seed is not None:
        opts["seed"] = seed
    if num_predict:
        opts["num_predict"] = num_predict
    body = {"model": model, "messages": msgs, "stream": False, "think": think, "options": opts, "keep_alive": keep_alive}
    if schema is not None:
        body["format"] = schema
    last_err = None
    for attempt in range(retries + 1):
        t = time.time()
        try:
            r = _client.post(f"{OLLAMA_URL}/api/chat", json=body)
            r.raise_for_status()
            res = r.json()
            content = res["message"]["content"]
            out = parse_json(content) if schema is not None else content
            if schema is not None and out is None:
                last_err = f"unparseable JSON: {content[:200]}"
                body["options"]["temperature"] = min(0.7, temperature + 0.2)
                continue
            with _lock:
                STATS["calls"] += 1
                STATS["seconds"] += time.time() - t
                STATS["prompt_tokens"] += res.get("prompt_eval_count", 0) or 0
                STATS["output_tokens"] += res.get("eval_count", 0) or 0
            write_json(cpath, {"content": content, "model": model, "prompt_tokens": res.get("prompt_eval_count"),
                               "output_tokens": res.get("eval_count")})
            return out
        except (httpx.HTTPError, KeyError) as e:
            # llama-server occasionally drops a request or restarts under memory pressure; give it time
            last_err = repr(e)
            time.sleep((3, 8, 15, 30, 30)[min(attempt, 4)])
    raise RuntimeError(f"LLM call failed ({model}): {last_err}")


def safe(fn, default=None, label="call"):
    """Wrap a per-item model call so one failure skips that item instead of failing the whole review."""
    def run(*a, **kw):
        try:
            return fn(*a, **kw)
        except Exception as e:  # noqa: BLE001 - logged and skipped by design
            import sys
            print(f"[warn] {label} skipped: {e}", file=sys.stderr, flush=True)
            return default(*a, **kw) if callable(default) else default
    return run


def unload(model):
    """Free VRAM held by an Ollama model (before running Whisper / another big model)."""
    try:
        _client.post(f"{OLLAMA_URL}/api/generate", json={"model": model, "keep_alive": 0}, timeout=60)
    except httpx.HTTPError:
        pass


def loaded_models():
    try:
        return [m["name"] for m in _client.get(f"{OLLAMA_URL}/api/ps", timeout=10).json().get("models", [])]
    except httpx.HTTPError:
        return []


def embed(texts, model="nomic-embed-text"):
    """Sentence embeddings (unit-normalised lists), cached per text. Used to drop duplicate notes."""
    import numpy as np
    out, todo = [None] * len(texts), []
    for i, t in enumerate(texts):
        key = hashlib.sha1(f"{model}|{t}".encode()).hexdigest()
        p = CACHE_DIR / "emb" / f"{key}.json"
        v = read_json(p) if p.exists() else None
        if v is not None:
            out[i] = v
        else:
            todo.append((i, t, p))
    for k in range(0, len(todo), 64):
        batch = todo[k:k + 64]
        r = _client.post(f"{OLLAMA_URL}/api/embed", json={"model": model, "input": [f"clustering: {t}" for _, t, _ in batch]})
        r.raise_for_status()
        for (i, _, p), v in zip(batch, r.json()["embeddings"]):
            v = np.asarray(v, dtype=float)
            v = (v / (np.linalg.norm(v) + 1e-9)).round(5).tolist()
            write_json(p, v)
            out[i] = v
    return out
