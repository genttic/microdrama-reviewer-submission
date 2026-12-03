"""Speech and sound measurements: word-timed transcript, per-line loudness / rate / pauses / pitch, level jumps.

Strategists flag delivery ("too fast", "no pauses, sounds AI", "VO must be louder", "robotic"); these are
measurable, so we measure them instead of asking a model to guess.
"""
import numpy as np
import soundfile as sf

from .gpu import setup_cuda_dlls

_whisper = None


def _model(name):
    global _whisper
    if _whisper is None:
        setup_cuda_dlls()
        from faster_whisper import WhisperModel
        _whisper = WhisperModel(name, device="cuda", compute_type="float16")
    return _whisper


def unload():
    global _whisper
    _whisper = None
    import gc
    gc.collect()


def transcribe(samples, model_name):
    """samples: float32 mono 16 kHz array (passed directly; avoids faster-whisper's own file decoder)."""
    model = _model(model_name)
    segments, info = model.transcribe(samples, beam_size=5, word_timestamps=True, vad_filter=True,
                                      vad_parameters={"min_silence_duration_ms": 400}, condition_on_previous_text=False,
                                      language="en")
    words = []
    for seg in segments:
        for w in seg.words or []:
            words.append({"w": w.word.strip(), "s": round(w.start, 3), "e": round(w.end, 3), "p": round(w.probability, 3)})
    # Whisper often pins the first word of a phrase that follows a long silence seconds too early ("He ... [19 s]
    # can see her"). Re-attach such orphan words to the phrase they belong to.
    for i in range(len(words) - 1):
        w, nxt = words[i], words[i + 1]
        gap_after = nxt["s"] - w["e"]
        gap_before = w["s"] - words[i - 1]["e"] if i > 0 else 99
        if gap_after > 1.2 and gap_before > 0.4 and w["w"][-1:] not in ".?!,":
            d = min(0.35, w["e"] - w["s"])
            w["e"] = round(nxt["s"] - 0.03, 3)
            w["s"] = round(w["e"] - d, 3)
    return words, {"language": info.language, "lang_prob": round(info.language_probability, 3)}


def group_lines(words, gap=0.6, max_len=9.0):
    """Split the word stream into sentence-sized lines (sentence ends, long pauses), so that one line is
    usually one speaker and delivery measurements are not mixed across voices."""
    lines, cur = [], []
    for w in words:
        if cur:
            pause = w["s"] - cur[-1]["e"]
            ends_sentence = cur[-1]["w"][-1:] in ".?!"
            if pause > gap or ends_sentence or (w["e"] - cur[0]["s"]) > max_len:
                lines.append(cur)
                cur = []
        cur.append(w)
    if cur:
        lines.append(cur)
    return lines


def _syllables(word):
    word = "".join(c for c in word.lower() if c.isalpha())
    if not word:
        return 0
    v = "aeiouy"
    n, prev = 0, False
    for c in word:
        isv = c in v
        if isv and not prev:
            n += 1
        prev = isv
    if word.endswith("e") and n > 1 and not word.endswith("le"):
        n -= 1
    return max(1, n)


def line_features(samples, sr, line):
    s, e = line[0]["s"], line[-1]["e"]
    seg = samples[int(s * sr): int(e * sr)]
    text = " ".join(w["w"] for w in line)
    dur = max(1e-3, e - s)
    gaps = [line[i + 1]["s"] - line[i]["e"] for i in range(len(line) - 1)]
    pauses = [g for g in gaps if g > 0.2]
    syl = sum(_syllables(w["w"]) for w in line)
    speak_time = max(1e-3, dur - sum(pauses))
    feat = {
        "start": round(s, 2), "end": round(e, 2), "text": text, "n_words": len(line),
        "words_per_s": round(len(line) / dur, 2), "syll_per_s": round(syl / speak_time, 2),
        "n_pauses": len(pauses), "pause_total": round(sum(pauses), 2),
        "min_word_prob": round(min(w["p"] for w in line), 2),
    }
    if len(seg) > sr * 0.1:
        rms = np.sqrt(np.mean(seg ** 2) + 1e-12)
        feat["rms_db"] = round(float(20 * np.log10(rms)), 1)
        if len(seg) > sr * 0.45:
            import pyloudnorm as pyln
            try:
                lufs = pyln.Meter(sr).integrated_loudness(seg)
                feat["lufs"] = round(float(lufs), 1) if np.isfinite(lufs) else None
            except Exception:
                feat["lufs"] = None
        feat.update(_pitch(seg, sr))
    return feat


def _pitch(seg, sr):
    try:
        import parselmouth
        snd = parselmouth.Sound(seg.astype(np.float64), sampling_frequency=sr)
        pitch = snd.to_pitch(time_step=0.01, pitch_floor=70, pitch_ceiling=450)
        f0 = pitch.selected_array["frequency"]
        f0 = f0[f0 > 0]
        if len(f0) < 10:
            return {"f0_med": None, "f0_st_sd": None, "voiced": round(len(f0) * 0.01 / (len(seg) / sr), 2)}
        st = 12 * np.log2(f0 / np.median(f0))
        return {"f0_med": round(float(np.median(f0)), 1), "f0_st_sd": round(float(np.std(st)), 2),
                "f0_st_range": round(float(np.percentile(st, 95) - np.percentile(st, 5)), 2),
                "voiced": round(len(f0) * 0.01 / (len(seg) / sr), 2)}
    except Exception:
        return {}


def loudness_curve(samples, sr, hop=0.1, win=0.4):
    """Short-term level in dBFS every `hop` seconds (for level jumps and dropouts)."""
    hop_n, win_n = int(hop * sr), int(win * sr)
    out = []
    for i in range(0, max(1, len(samples) - win_n), hop_n):
        x = samples[i:i + win_n]
        out.append(float(20 * np.log10(np.sqrt(np.mean(x ** 2) + 1e-12))))
    return np.array(out)


def analyze(wav_path, model_name):
    samples, sr = sf.read(str(wav_path), dtype="float32")
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    words, meta = transcribe(samples, model_name)
    lines = [line_features(samples, sr, ln) for ln in group_lines(words)]
    curve = loudness_curve(samples, sr)
    return {"meta": meta, "words": words, "lines": lines, "level_db": [round(x, 1) for x in curve], "level_hop": 0.1,
            "duration": round(len(samples) / sr, 2)}
