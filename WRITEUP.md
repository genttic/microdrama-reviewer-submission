# Approach and accuracy

**Start from what the notes are.** I labelled all 143 example notes first. Only ~16% concern the brief's core visual
categories; ~31% are story clarity ("what box?", "whose camera?"), ~21% pacing and editing ("frame too long",
"unnecessary"), ~17% performance and delivery. A defect hunter is capped near the 20% baseline, so editing, clarity
and delivery are first-class targets; for creative-direction notes ("insert a reaction shot") the system aims at the
problem behind them, not the fix.

**Why one prompt fails.** Watching 2-3 minutes at ~1 fps while remembering every face, hearing delivery and judging
editing yields generic notes bunched at a few timecodes. Reproduced locally (60 frames + transcript to Gemma 4 26B),
it finds 5 of the 143 notes.

**How this system examines the video: measure first, then ask small questions with the right evidence.**
1. *Measure, no language model.* Flash-robust shot cuts (each shot of an AI cut is a separate generation). Faces
   (SCRFD + ArcFace) clustered into characters; framing from face size; motion and light per shot. Word-timed
   transcript (Whisper) and, per line, loudness vs. the episode, words/s, pauses, pitch.
2. *Describe and listen.* A vision model describes each shot from its own keyframes plus the words heard over it,
   in a fixed schema (framing, angle, camera source, who faces where, on-screen text); an audio model tags each
   line's emotion, intensity and naturalness. Together: a time-aligned screenplay of the cut.
3. *Specialists, each with only the evidence it needs.* Rules over measurements for recurring editorial notes (wide
   after wide, shots too short to register, a title over a face we can't see). Comparisons made spatial: one grid of
   every appearance of a character ("which crop differs?"), last frame of a shot beside the first of the next. An
   editorial critic (Gemma 4 26B) reads the screenplay in ~24 s windows with focused passes (clarity, editing,
   performance, hook and ending), at most three ranked notes each. Hearing delivery pays off: on the held-out
   episode it caught "voice too positive, should be concerned", "voice very robotic", "mother's VO needs to be
   stronger".
4. *Merge.* Duplicates removed by sentence-embedding similarity per shot; notes ordered by their source's measured
   precision and placed ~1 s into the shot, where strategists mark them. The page opens on **All notes** (up to 20
   per minute); **Top notes** keeps the first ~8 per minute in that order.

**Results.** Built and calibrated on Demon King 04, Haunted Crew 01, Villain's Therapist 01; Everyone But Her 12 and
Demon King 06 were held out. A local LLM judge counts a note as found when an AI note within 5 s names the same
problem, one to one; a hand check of its matches found ~80% clearly right, so treat recall as slightly generous.

| | Notes shown / min | Found (recall) | Precision* | Median timecode error |
|---|---|---|---|---|
| Standard approach, same local models (12 cuts, 143 notes) | 5 | 5 (3.5%) | 3% | 2.0 s |
| Dev, All notes (default) / Top notes (96 notes) | 20 / 7.7 | 38 (40%) / 21 (22%) | 15% / 21% | 0.9 s / 0.7 s |
| Held-out, All notes / Top notes (47 notes) | 20 / 7.9 | 16 (34%) / 9 (19%) | 4% / 6% | 1.1 s / 1.1 s |
| … held-out cuts with a full review (37 notes) | | 13 (35%) / 8 (22%) | 8% / 13% | |

\*Lower bound: strategists don't note every problem, and four held-out cuts are late revisions with 1-5 notes each.

**What did not work.** Per-shot defect questions to the vision model ("extra fingers" everywhere), so defects are an
episode-relative ranking. Shot-to-shot continuity with a 12B model (272 claimed breaks, 4 real), so only person and
light changes backed by a measurement survive. Series memory: recognising the show from its cast sheets works, but
giving the critic the series bible lowered recall (26% vs 34% held-out), so it is off. To raise precision I tested,
leave-one-episode-out, a learned reranker, similarity to real strategist notes, the critic's confidence and rank,
self-consistency across re-runs, a verifier, a holistic single-pass critic and a cap on repeated templates: none beat
ordering by source precision (AUC 0.41-0.54). The critic's notes are factually consistent with the measurements
(1% contradict them); which plausible problems a strategist chooses to write down is not predictable from the
video, so precision comes only from showing fewer notes (Top notes). The page opens on All notes, which finds almost
twice as many of the strategist's notes.

**What it still misses.** Knowledge outside the video: earlier episodes ("the smirk he usually has"), the writer's
intent (line rewrites), story logic ("they are not dancing, it breaks the logic"). Fine comparisons beyond a 12B
vision model ("dark bags under his eyes", "she looks like a different character here", a light jump between two
shots). Word stress ("MY girls" vs "my GIRLS"), accents, scene transitions.

**Cost and speed.** $0 per review: everything runs locally on one RTX 4080 SUPER (16 GB) with Ollama (Gemma 4 12B
and 26B), Whisper and ONNX Runtime. A fresh 2:50 episode takes 5 min 55 s end to end; re-opening a review is instant.
