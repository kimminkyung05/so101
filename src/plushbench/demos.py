"""Common demonstrations (results.json + npz + mp4) for the convert.py of every model. Needs numpy and cv2, Python >= 3.10."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

CAMERAS = ("external", "wrist")
FPS = 20


def read_demos(folder: Path):
    """Yields every successful episode: {id, instruction, state (T, 6) rad, action (T, 6) rad, frames()}.
    frames() yields {camera: RGB uint8 480x640} for each of the T steps."""
    rec = json.loads((folder / "results.json").read_text(encoding="utf-8"))
    if not rec["complete"]:
        raise SystemExit(f"{folder} is an incomplete recording: {rec['error']}")
    if rec["config"]["control_hz"] != FPS:
        raise SystemExit(f"demonstrations at {rec['config']['control_hz']} Hz, the converters expect {FPS}")
    for r in rec["results"]:
        if not r["success"]:
            continue
        stem = f"{r['scene_id']}_{r['target']}"
        with np.load(folder / f"{stem}.npz") as d:
            state, action = d["state"].astype(np.float32), d["action"].astype(np.float32)

        def frames(stem=stem, n=len(action)):
            caps = {c: cv2.VideoCapture(str(folder / f"{stem}_{c}.mp4")) for c in CAMERAS}
            for _ in range(n):
                out = {}
                for c, cap in caps.items():
                    ok, img = cap.read()
                    if not ok:
                        raise RuntimeError(f"{stem}_{c}.mp4 is missing or shorter than its action list")
                    out[c] = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                yield out

        yield {"id": stem, "instruction": r["instruction"]["en"], "state": state, "action": action, "frames": frames}
