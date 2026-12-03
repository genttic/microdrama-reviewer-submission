"""Developer tool: contact sheets of detected shots and of face clusters, to check perception by eye."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

run = Path(sys.argv[1])
d = json.loads((run / "perception.json").read_text(encoding="utf-8"))
out = run / "debug"
out.mkdir(exist_ok=True)

# shots: first + last keyframe of every shot
tiles = []
for sh in d["shots"]:
    kfs = sh["keyframes"]
    for kf in ([kfs[0], kfs[-1]] if len(kfs) > 1 else [kfs[0], kfs[0]]):
        img = cv2.imread(str(run / kf["path"]))
        img = cv2.resize(img, (108, 192), interpolation=cv2.INTER_AREA)
        cv2.rectangle(img, (0, 0), (108, 16), (0, 0, 0), -1)
        cv2.putText(img, f"S{sh['id']} {kf['t']:.1f}", (2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        tiles.append(img)
cols = 16
while len(tiles) % cols:
    tiles.append(np.zeros_like(tiles[0]))
sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
cv2.imwrite(str(out / "shots.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])

# face clusters: one row per identity
rows = []
by = {}
for f in d["faces"]:
    by.setdefault(f["ident"], []).append(f)
for ident, fs in sorted(by.items(), key=lambda kv: -len(kv[1])):
    row = []
    for f in fs[:14]:
        img = cv2.resize(cv2.imread(str(run / f["crop"])), (96, 96))
        cv2.putText(img, f"{ident}:{f['sim']:.2f}", (2, 10), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 255, 255), 1)
        cv2.putText(img, f"S{f['shot']} y{f['yaw']:.1f}", (2, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 255, 255), 1)
        row.append(img)
    while len(row) < 14:
        row.append(np.zeros((96, 96, 3), np.uint8))
    rows.append(np.hstack(row))
cv2.imwrite(str(out / "faces.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
print(out / "shots.jpg", out / "faces.jpg")
