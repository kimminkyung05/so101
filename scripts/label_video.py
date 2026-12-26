"""Side-by-side video of one recorded episode with the current instruction, the segment and its outcome written on it. For people, never for training.

python scripts/label_video.py data/demos/pilot L4_s4000_red_bear out.mp4
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

folder, name, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
r = next(r for r in json.loads((folder / "results.json").read_text(encoding="utf-8"))["results"] if f"{r['scene_id']}_{r['target']}" == name)
caps = [cv2.VideoCapture(str(folder / f"{name}_{c}.mp4")) for c in ("external", "wrist")]
writer, k = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), 20, (1280, 580)), 0
while all((frame := [c.read() for c in caps]) and [ok for ok, _ in frame]):
    seg = next((s for s in r["segments"] if s["start"] <= k < s["end"]), None)
    bar = np.zeros((100, 1280, 3), np.uint8)
    lines = [f"{name}  t={k / 20:.2f}s  {r['policy']}: scripted oracle with ground truth, NOT a VLA", "Task: " + r["instruction"]["en"],
             f"Segment: {seg['instruction']['en']}  [{seg['decision']['conclusion']}]  -> {seg['outcome']}" if seg else ""]
    for i, t in enumerate(lines):
        cv2.putText(bar, t, (8, 26 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    writer.write(np.vstack([bar, np.hstack([f for _, f in frame])]))
    k += 1
writer.release()
if k != r["segments"][-1]["end"]:
    raise SystemExit(f"{k} frames, but the segments end at step {r['segments'][-1]['end']}")
print(f"{out}: {k} frames")
