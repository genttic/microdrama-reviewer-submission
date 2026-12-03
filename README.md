# Microdrama Reviewer

An AI reviewer that writes the first pass of a content strategist's timecoded notes on a microdrama episode cut:
upload a video, get a list of issues (timecode, category, one-sentence note, critical/minor), click a note to jump
the player to that moment.

Everything runs **locally on one consumer GPU** (RTX 4080 SUPER, 16 GB) with open models served by Ollama:
no cloud APIs, **$0 per review**. A fresh 2:50 episode takes about 6 minutes.

**Accuracy on the example episodes** (local LLM judge, a note within 5 s naming the same problem):

| | Strategist notes | Notes shown / min | Found | Precision | Timecode error (median) |
|---|---|---|---|---|---|
| Standard approach (one prompt, same local models) | 143 | 5 | 5 (3.5%) | 3% | 2.0 s |
| Dev episodes, **All notes** (default view) | 96 | 20 | 38 (40%) | 15% | 0.9 s |
| Dev episodes, Top notes | 96 | 7.7 | 21 (22%) | 21% | 0.7 s |
| Held-out episodes, **All notes** (default view) | 47 | 20 | 16 (34%) | 4% | 1.1 s |
| Held-out episodes, Top notes | 47 | 7.9 | 9 (19%) | 6% | 1.1 s |

See [WRITEUP.md](WRITEUP.md) for how the system examines the video, why, what did not work, and what it still misses.

## All notes and Top notes

Every review produces one ranked list of notes; the two buttons above the list only change how much of it you see.

- **All notes** (the page opens here) is the full first pass, up to 20 notes per minute. It finds the most
  strategist notes: 40% on the dev episodes and 34% on the held-out ones.
- **Top notes** shows the first ~8 notes per minute of the ranking. The ranking orders notes by how often their
  source (a rule, a side-by-side comparison, a critic pass) matched a strategist note on the dev episodes, so more of
  what Top notes shows is right (precision 21% vs 15% on dev, 6% vs 4% held-out), but it finds only about half as
  many of the strategist's notes (22% dev, 19% held-out).

All notes is the default because finding the strategist's notes weighs most in the brief (40%, against 25% for false
positives). The split is `FOCUS_PER_MINUTE` in `reviewer/merge.py`; `--tier 1` in the evaluation below scores Top
notes alone.

## How it works (short)

1. **Measure** (no language model): shot cuts (flash-robust), keyframes, faces (SCRFD + ArcFace) clustered into
   characters, framing from face size, motion/light per shot, word-timed transcript (Whisper large-v3), per-line
   loudness, speaking rate, pauses and pitch.
2. **Describe**: a vision model (Gemma 4 12B) describes each shot from its own keyframes plus the dialogue heard
   over it, into a fixed schema. The episode becomes a time-aligned *screenplay*.
3. **Review** with specialists that each get only the evidence they need:
   - rules over the measurements (shots too short / too long / wide after wide / back-of-head runs / title cards /
     quiet, rushed or breathless lines);
   - side-by-side comparisons for the vision model: a grid of every appearance of a character (consistency), the
     last frame of a shot next to the first frame of the next (continuity), per-shot "how AI does this look" ranking;
   - an editorial critic (Gemma 4 26B) that reads the screenplay in ~24 s windows with focused passes (clarity,
     editing/pacing, performance, hook/ending), at most three ranked notes per pass, plus an audio model that tags
     how every line is delivered (emotion, intensity, naturalness).
4. **Merge**: de-duplication of notes that say the same thing about the same shot (sentence embeddings), then notes
   kept in order of their source's measured precision, up to 20 per minute (*All notes*); the first ~8 per minute
   form the *Top notes* view. Rules that never matched a strategist note are not shown.

**Series memory (optional, off by default).** The upload is only a video, but if its faces match the cast
reference sheets of a series in the local library (`EXAMPLES_DIR/<series>/series.json` + `cast/`), the review can
also use the character names, the series bible (tone and non-negotiables for the critic) and each character's
approved look (first tile of the consistency grid). Recognition works on every example cut, but feeding the bible
to the critic lowered recall on both dev and held-out episodes, so it is off; `SERIES_MEMORY=1` turns it on.

Other switches: `REVIEW_VERIFY=1` re-checks every critic note against its frames (tried; did not help on the dev
episodes, so off), `MODEL_FAST` / `MODEL_STRONG` / `WHISPER_MODEL` / `LLM_WORKERS` pick models and parallelism.

## Run it

Requirements: Windows (tested) or Linux, an NVIDIA GPU with 16 GB, Python 3.12+, [Ollama](https://ollama.com).

```powershell
.\setup.ps1        # venv + packages, face models (~280 MB), ollama pull gemma4:12b / gemma4:26b-a4b-it-qat / nomic-embed-text
.\run_server.ps1   # http://localhost:8000
```

Whisper large-v3 downloads on the first review. No ffmpeg install is needed (it comes with `imageio-ffmpeg`).
The app reviews one upload at a time (others wait in a visible queue); a review survives a server restart, and a
failed model call skips that item instead of failing the review.
Command line, without the web app: `.venv\Scripts\python -m reviewer episode.mp4 --json notes.json`.

### Evaluate against the strategist notes

The example episodes are not in this repository (internal material). Point `EXAMPLES_DIR` at them, then:

```powershell
.venv\Scripts\python -m eval.run_eval --split dev --mode full --tag final       # or --split holdout / all
.venv\Scripts\python -m eval.run_eval --split dev --mode full --tag final_top --tier 1   # the Top notes view
.venv\Scripts\python -m eval.run_eval --split all --mode baseline              # the "standard approach"
.venv\Scripts\python -m eval.run_eval --split dev --mode raw --tag raw         # every candidate, for calibration
.venv\Scripts\python -m eval.calibrate eval\results\raw_dev.json             # tune the merge step offline
.venv\Scripts\python -m eval.report baseline_all final_dev final_holdout       # summary table
```

Dev episodes (used to build and calibrate): Demon King 04, Haunted Crew 01, Villain's Therapist 01. Held out:
Everyone But Her 12, Demon King 06.

Precision experiments (all on the judged dev pool, tested leave-one-episode-out): `eval.rerank` (learned reranker),
`eval.signals` (similarity to real strategist notes, template reuse, per-source precision), `eval.stability`
(self-consistency across critic re-runs), `eval.claims` (claims contradicted by measurements), `eval.precision_sim`
(merge settings and note budgets). Only ordering by source precision and showing fewer notes (Top notes) raised
precision.

Matching uses a local LLM judge: a note counts as found when an AI note within 5 s identifies the same underlying
problem (one-to-one). Precision is a lower bound, because strategists do not write down every problem.

## Layout

```
reviewer/   perceive (media, shots, faces, audio), describe, listen, screenplay, rules, visual_checks, critic,
            merge, series (optional memory), pipeline (entry point), baseline (the standard approach)
eval/       ground truth, LLM judge, eval runner, calibration, analysis, report
app/        FastAPI server + static front end (upload, live progress, player + notes)
tools/      debug sheets (shots, face clusters) and a per-cut inspector
```
