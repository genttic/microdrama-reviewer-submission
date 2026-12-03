"""Ground truth: the strategist notes shipped with the example episodes."""
import json
from pathlib import Path

from reviewer.config import EXAMPLES_DIR

# Episodes used to develop the reviewer vs. held out to check it generalises (by episode, not by cut).
DEV = ["Bound to the Demon King/Episode 04", "The Haunted Crew/Episode 01", "The Villain's Therapist/Episode 01"]
HOLDOUT = ["Everyone But Her/Episode 12", "Bound to the Demon King/Episode 06"]
SHORT = {"Bound to the Demon King/Episode 04": "dk04", "Bound to the Demon King/Episode 06": "dk06",
         "Everyone But Her/Episode 12": "ebh12", "The Haunted Crew/Episode 01": "hc01",
         "The Villain's Therapist/Episode 01": "vt01"}


def annotated_cuts(episodes=None, min_notes=1):
    """[{key, episode, version, video, notes:[{time, timecode, text, replies}]}] for cuts that have notes."""
    out = []
    for ep in episodes or (DEV + HOLDOUT):
        data = json.loads((EXAMPLES_DIR / ep / "notes.json").read_text(encoding="utf-8"))
        for v in data["versions"]:
            notes = v.get("notes", [])
            if len(notes) >= min_notes:
                out.append({"key": f"{SHORT[ep]}_v{v['version']}", "episode": ep, "version": v["version"],
                            "video": EXAMPLES_DIR / ep / v["video"], "notes": notes})
    return out


def split(name):
    return {"dev": DEV, "holdout": HOLDOUT, "all": DEV + HOLDOUT}[name]
